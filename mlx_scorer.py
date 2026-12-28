"""Apple Silicon prefill and attention readout for the two pinned dense backbones."""

from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models import llama, qwen3
from mlx_lm.models.cache import KVCache
from mlx_lm.utils import load_model

from ranking import Ranking


def _probe_weights(layer: llama.TransformerBlock | qwen3.TransformerBlock, x: mx.array, cache: KVCache) -> mx.array:
    """Read only probe-to-prefix attention, using the layer's already rotated keys."""
    attn = layer.self_attn
    length = x.shape[1]
    offset = cache.offset - length
    q = attn.q_proj(layer.input_layernorm(x)).reshape(1, length, attn.n_heads, -1)
    if isinstance(attn, qwen3.Attention):
        q = attn.q_norm(q)
    q = attn.rope(q.transpose(0, 2, 1, 3), offset=offset)
    keys, _ = cache.keys_and_values()
    # Share keys across the group rather than duplicating them for every query head.
    grouped = q.reshape(attn.n_kv_heads, -1, length, q.shape[-1])
    logits = (grouped @ keys[0, :, None, :, :].swapaxes(-1, -2)).astype(mx.float32) * attn.scale
    causal = mx.arange(cache.offset) <= offset + mx.arange(length)[:, None]
    weights = mx.softmax(mx.where(causal, logits, -mx.inf), axis=-1)
    return weights.reshape(attn.n_heads, length, cache.offset)[:, :, :offset]


def _pool(weights: mx.array, line_ids: mx.array, count: int) -> mx.array:
    """Match ranking.KINDS: last/mean probe token, then sum/max within each line."""
    doc = weights[..., -line_ids.size :]
    empty = mx.zeros((doc.shape[0], count))
    result = []
    for tokens in (doc[:, -1], doc.mean(axis=1)):
        result.extend((empty.at[:, line_ids].add(tokens), empty.at[:, line_ids].maximum(tokens)))
    return mx.stack(result)


def _shares(attention: mx.array) -> mx.array:
    return attention / mx.maximum(attention.sum(axis=-1, keepdims=True), 1e-9)


def combine(asked: mx.array, blank: mx.array, mode: str) -> mx.array:
    """[heads, lines] attention to one score per line, scaled so the top line is 1."""
    asked, blank = _shares(asked).mean(axis=0), _shares(blank).mean(axis=0)
    floor = 0.1 / asked.shape[-1]
    lift = (asked + floor) / (blank + floor)
    scores = {"raw": asked, "lift": lift, "both": asked * lift}[mode]
    return scores / mx.maximum(scores.max(), 1e-9)


class MLXScorer(Ranking):
    _concatenate = staticmethod(mx.concatenate)
    _combine = staticmethod(combine)

    def __init__(self, folder: Path, heads_file: Path | None = None) -> None:
        """Load the backbone only. Calibration reads every layer; serving stops at the last selected layer."""
        super().__init__(folder, heads_file)
        model, config = load_model(folder, lazy=True)
        self.model = model.model
        self.depth = len(self.model.layers)
        if heads_file is None:
            self.read_layers = set(range(self.depth))
        else:
            self.read_layers = set(self.layers)
            self.model.layers = self.model.layers[: max(self.layers) + 1]
            # features() materializes only these layers, in forward-pass order.
            positions = {layer: pos for pos, layer in enumerate(sorted(self.read_layers))}
            self.layers = [positions[layer] for layer in self.layers]
        if config["model_type"] == "llama":  # MiniCPM5-1B-Base
            nn.quantize(self.model, group_size=64, bits=8)
        mx.eval(self.model.parameters())

    def features(self, items: list[str], probes: list[str], context: str = "") -> tuple[list[mx.array], int]:
        """Keep the prefix KV cache local to one window and rewind after each question."""
        prefix, _, lines = self._prefix(items, context)
        line_ids = mx.array(lines)
        cache = [KVCache() for _ in self.model.layers]
        self.model(mx.array([prefix]), cache=cache)
        mx.eval([entry.state for entry in cache])
        read = len(prefix)
        found = []
        for tail in self.encode(["\n" + probe for probe in probes]):
            x = self.model.embed_tokens(mx.array([tail]))
            layers = []
            for i, (layer, entry) in enumerate(zip(self.model.layers, cache, strict=True)):
                before = x
                x = layer(x, mask="causal", cache=entry)
                if i in self.read_layers:
                    layers.append(_pool(_probe_weights(layer, before, entry), line_ids, len(items)))
                entry.trim(len(tail))
            found.append(mx.stack(layers))
            mx.eval(found[-1])
            read += len(tail)
        return found, read

    def _synchronize(self) -> None:
        mx.synchronize()

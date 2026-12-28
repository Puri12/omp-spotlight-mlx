"""PyTorch adaptation of Alexander Nicholson's Sunbeam 1 Tiny for Intel Arc (CC BY-NC-SA 4.0).

Source: https://huggingface.co/alexandernicholson/sunbeam-1-tiny/blob/a6d6fd088b6dd351fcf74deec42318e86d4e2c72/inference.py
Modified: padded to a few fixed shapes, document reused across questions, token tables left on disk.
Licensed under CC BY-NC-SA 4.0: https://creativecommons.org/licenses/by-nc-sa/4.0/
"""

import json
import math
import re
import time
from dataclasses import dataclass

import arc_runtime

arc_runtime.activate()

import torch
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer

from ranking import FASTER_PACE, WINDOW_TOKENS
from sunbeam_tokenizer import document_key, token_windows

PREFIX = "\n\n---\nFind all lines relevant to the following query:\n"
SUFFIX = "\nRelevant lines:"
# With the prefix, the longest question the model reads. Its end, which holds the goal, is kept.
QUERY_TOKENS = 2048
# oneDNN compiles a kernel for every new tensor shape, which takes longer than the ranking itself.
DOCUMENT_STEP = 512
SMALLEST_QUERY = 64
# About as much as the medium level reads in half of omp's 5 seconds. Longer output is read by the lowest level's layers.
LONG_TOKENS = 12_000
# Every digit is a token, so times can be more than half of a log.
TIMESTAMP = re.compile(r"\d{4}-\d\d-\d\d[T ]\d\d:\d\d:\d\d(?:[.,]\d+)?(?:Z|[+-]\d\d:?\d\d)? ?|^[A-Z][a-z]{2} [ \d]\d \d\d:\d\d:\d\d ")
CLOCK = re.compile(r"\d\d:\d\d")


def document_size(length):
    return -(-length // DOCUMENT_STEP) * DOCUMENT_STEP


def query_size(length):
    return max(SMALLEST_QUERY, 1 << (length - 1).bit_length())


def rms_norm(x, eps, weight=None):
    return F.rms_norm(x.float(), x.shape[-1:], weight, eps).to(x.dtype)


@dataclass
class Document:
    digest: bytes
    length: int
    line_ids: torch.Tensor
    counts: torch.Tensor
    depth: int
    # Per layer that owns them, the keys and values a question can attend to.
    states: dict


class ReadoutHead:
    """Runs on the CPU: it is small, and its shape follows the number of lines."""

    def __init__(self, weights):
        self.weights = {name: value.long() if name.startswith("idx_") else value.float() for name, value in weights.items()}

    def linear(self, name, x):
        return F.linear(x, self.weights[name + ".weight"], self.weights[name + ".bias"])

    def conv(self, name, h, dilation):
        out = F.conv1d(h.T[None], self.weights[name + ".weight"], self.weights[name + ".bias"],
                       padding=2 * dilation, dilation=dilation, groups=h.shape[1])
        return out[0].T

    def __call__(self, x, counts, doc_tokens):
        w = self.weights
        sm = x[:, w["idx_sm"]].clamp(-15.0, 0.0)
        groups = {"sm": sm, **{name: x[:, w["idx_" + name]] for name in ("clmax", "clmean", "rlmax")}}
        xn = torch.cat([F.layer_norm(values, values.shape[-1:], w[f"norm_{name}.weight"], w[f"norm_{name}.bias"])
                        for name, values in groups.items()], -1)
        context = torch.cat([xn.mean(0), xn.amax(0)])
        line = torch.cat([xn, xn - xn.mean(0), counts[:, None].log1p()], -1)
        h = F.silu(self.linear("proj_in", line))
        h = (h + self.linear("conv_gate", context).sigmoid() * F.silu(self.linear("pw", self.conv("conv", h, 1)))
             + self.linear("conv_dil_gate", context).sigmoid() * F.silu(self.linear("pw_dil", self.conv("conv_dil", h, 4))))
        nonempty = counts > 0.5
        included = sm[nonempty] if nonempty.any() else sm
        size = torch.tensor([math.log1p(len(counts)), math.log1p(doc_tokens)])
        bias = self.linear("sm_doc_gate", torch.cat([included.mean(0), included.amax(0), size]))
        raw = self.linear("sm_line_skip", sm) * nonempty[:, None]
        logits = torch.cat([self.linear("out_" + name, h) + self.linear("skip_" + name, line) for name in ("ev", "dep")], -1)
        weights = F.log_softmax(self.linear("rubric_gate", context), -1) + math.log(2.0)
        return torch.logsumexp(logits + raw + bias + weights, -1).sigmoid()


class SunbeamScorer:
    def __init__(self, folder, level):
        self.device = torch.accelerator.current_accelerator(check_available=True)
        if self.device is None:
            raise SystemExit("no supported GPU: needs an Intel Arc or NVIDIA GPU")
        self.cfg = cfg = json.loads((folder / "sunbeam_config.json").read_text())
        self.depth = dict(zip(("low", "medium", "high"), cfg["exit_depths"], strict=True))[level]
        self.eps, self.heads, self.sliding = cfg["rms_norm_eps"], cfg["num_attention_heads"], cfg["sliding_window"]
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        self.prefix = self.encode([PREFIX])[0]
        self.document = None
        # The CPU only looks up tokens and runs the small head, where threads waiting for each other cost 100 ms.
        torch.set_num_threads(2)
        self.load(folder)
        owners, latest = cfg["num_hidden_layers"] - cfg["num_kv_shared_layers"], {}
        self.sources = []
        for i, kind in enumerate(cfg["layer_types"][: self.depth]):
            if i < owners:
                latest[kind] = i
            self.sources.append(latest[kind])
        positions = torch.arange(document_size(WINDOW_TOKENS + 1) + QUERY_TOKENS)
        self.rotations = {
            "sliding_attention": self.rotation(positions, cfg["head_dim"], cfg["rope_theta"], 1),
            "full_attention": self.rotation(positions, cfg["global_head_dim"], cfg["rope_theta_global"], cfg["global_partial_rotary_factor"]),
        }

    def load(self, folder):
        self.weights, width = {}, self.depth * self.cfg["hidden_size_per_layer_input"]
        for path in sorted(folder.glob("model-*.safetensors")):
            with safe_open(path, framework="pt") as file:
                for key in file.keys():
                    name = key.removeprefix("model.")
                    if name.startswith("layers.") and int(name.split(".")[1]) >= self.depth:
                        continue
                    value = file.get_tensor(key)
                    if name.startswith("embed_tokens"):
                        # Memory-mapped, so only the rows of tokens that occur are ever read.
                        self.weights[name] = value
                    else:
                        if name == "per_layer_model_projection.weight":
                            value = value[:width]
                        self.weights[name] = value.to(self.device, torch.float32 if "norm" in name else torch.bfloat16)
        with safe_open(folder / "sunbeam_heads.safetensors", framework="pt") as file:
            self.exits = {
                depth: ReadoutHead({key.removeprefix(f"L{depth}."): file.get_tensor(key) for key in file.keys() if key.startswith(f"L{depth}.")})
                for depth in {self.cfg["exit_depths"][0], self.depth}
            }

    def rotation(self, positions, width, theta, share):
        rotated = int(width * share)
        frequencies = torch.zeros(width // 2)
        frequencies[: rotated // 2] = theta ** (-torch.arange(0, rotated, 2) / width)
        angles = torch.outer(positions.float(), frequencies)
        return angles.cos().to(self.device), angles.sin().to(self.device)

    def rotate(self, x, kind, start):
        """x is [tokens, heads, width], first token at position start."""
        cos, sin = (table[start : start + len(x), None] for table in self.rotations[kind])
        a, b = x.float().chunk(2, -1)
        return torch.cat([a * cos - b * sin, a * sin + b * cos], -1).to(x.dtype)

    def encode(self, texts):
        return [row.ids for row in self.tokenizer.encode_batch(texts, add_special_tokens=False)]

    def encode_lines(self, items):
        return self.encode([item + "\n" for item in items[:-1]] + items[-1:])

    def linear(self, name, x):
        return F.linear(x, self.weights[name + ".weight"])

    def norm(self, name, x):
        return rms_norm(x, self.eps, self.weights[name + ".weight"])

    def embed(self, ids):
        width = self.cfg["hidden_size_per_layer_input"]
        scale = math.sqrt(self.cfg["hidden_size"])
        h = self.weights["embed_tokens.weight"][ids].to(self.device, torch.bfloat16) * scale
        extra = self.weights["embed_tokens_per_layer.weight"][ids, : self.depth * width].to(self.device, torch.bfloat16)
        projected = (self.linear("per_layer_model_projection", h) / scale).unflatten(-1, (-1, width))
        return h, (self.norm("per_layer_projection_norm", projected) + extra.unflatten(-1, (-1, width)) * math.sqrt(width)) / math.sqrt(2)

    def queries(self, i, x, start):
        name = f"layers.{i}.self_attn"
        q = self.linear(name + ".q_proj", x).unflatten(-1, (self.heads, -1))
        return self.rotate(self.norm(name + ".q_norm", q), self.cfg["layer_types"][i], start)

    def keys(self, i, x, start):
        name = f"layers.{i}.self_attn"
        k = self.linear(name + ".k_proj", x)[:, None]
        return self.rotate(self.norm(name + ".k_norm", k), self.cfg["layer_types"][i], start)[:, 0]

    def values(self, i, x):
        return rms_norm(self.linear(f"layers.{i}.self_attn.v_proj", x), self.eps)

    def attend(self, q, k, v, mask):
        """q is [batch, tokens, heads, width]; k and v are [batch, tokens, width], shared by all heads."""
        k, v = (x[:, None].expand(-1, self.heads, -1, -1) for x in (k, v))
        return F.scaled_dot_product_attention(q.transpose(1, 2), k, v, attn_mask=mask, scale=1.0).transpose(1, 2).flatten(2)

    def finish(self, i, h, attended, extra):
        name = f"layers.{i}"
        h = h + self.norm(name + ".post_attention_layernorm", self.linear(name + ".self_attn.o_proj", attended))
        x = self.norm(name + ".pre_feedforward_layernorm", h)
        x = F.gelu(self.linear(name + ".mlp.gate_proj", x), approximate="tanh") * self.linear(name + ".mlp.up_proj", x)
        h = h + self.norm(name + ".post_feedforward_layernorm", self.linear(name + ".mlp.down_proj", x))
        gated = F.gelu(self.linear(name + ".per_layer_input_gate", h), approximate="tanh") * extra[:, i]
        h = h + self.norm(name + ".post_per_layer_input_norm", self.linear(name + ".per_layer_projection", gated))
        return h * self.weights[name + ".layer_scalar"]

    def slide(self, q, k, v):
        """Causal attention over the sliding window, in blocks that all have the same shape."""
        step = self.sliding
        k, v = (F.pad(x, (0, 0, step, 0)).unfold(0, 2 * step, step).transpose(1, 2).contiguous() for x in (k, v))
        row = torch.arange(step, device=self.device)[:, None]
        column = torch.arange(2 * step, device=self.device)
        mask = ((column > row) & (column <= row + step)).repeat(len(k), 1, 1, 1)
        mask[0, :, :, :step] = False
        return self.attend(q.unflatten(0, (-1, step)), k, v, mask).flatten(0, 1)

    def read(self, rows, digest, depth):
        """The document's states, which no question can change."""
        ids = [self.cfg["bos_token_id"], *(token for row in rows for token in row)]
        length, size = len(ids), document_size(len(ids))
        h, extra = self.embed(torch.tensor(ids + [0] * (size - length)))
        real = torch.arange(size, device=self.device) < length
        kept, shared = {}, {}
        for i in range(depth):
            x = self.norm(f"layers.{i}.input_layernorm", h)
            source, sliding = self.sources[i], self.cfg["layer_types"][i] == "sliding_attention"
            last = i == depth - 1
            if source == i:
                k, v = self.keys(i, x, 0), None if last else self.values(i, x)
                shared[i] = k, v
                # A question sees one sliding window back, or the whole document.
                kept[i] = tuple(F.pad(s, (0, 0, self.sliding, 0))[length : length + self.sliding].clone() for s in (k, v)) if sliding else (k, v)
            if last:
                break
            k, v = shared[source]
            q = self.queries(i, x, 0)
            attended = self.slide(q, k, v) if sliding else self.attend(q[None], k[None], v[None], real[None, None, None])[0]
            h = self.finish(i, h, attended, extra)
        counts = [len(row) for row in rows]
        line_ids = torch.repeat_interleave(torch.arange(len(rows)), torch.tensor(counts))
        return Document(digest, length, line_ids.to(self.device), torch.tensor(counts, dtype=torch.float32), depth, kept)

    def ask(self, document, query):
        """One 0-1 score per line of the document."""
        ids, length = self.prefix + query, document.length
        size = query_size(len(ids))
        h, extra = self.embed(torch.tensor(ids + [0] * (size - len(ids))))
        row = torch.arange(size, device=self.device)[:, None]
        behind = row - row.T
        asked = (row >= len(self.prefix)) & (row < len(ids))
        features, shared = [], {}
        for i in range(document.depth):
            x = self.norm(f"layers.{i}.input_layernorm", h)
            source, sliding = self.sources[i], self.cfg["layer_types"][i] == "sliding_attention"
            last = i == document.depth - 1
            if source == i:
                shared[i] = self.keys(i, x, length), None if last else self.values(i, x)
            q = self.queries(i, x, length)
            before, own = document.states[source], shared[source]
            column = torch.arange(len(before[0]), device=self.device)
            if sliding:
                visible = (column > row) & (column >= self.sliding - length)
            else:
                visible = (column < length).expand(size, -1)
                features.append(self.line_features(q, before[0], own[0], document, visible[:1], behind >= 0, asked))
            if last:
                break
            mask = torch.cat([visible, (behind >= 0) & (behind < self.sliding) if sliding else behind >= 0], -1)
            k, v = (torch.cat(pair)[None] for pair in zip(before, own))
            h = self.finish(i, h, self.attend(q[None], k, v, mask[None, None])[0], extra)
        return self.exits[document.depth](torch.cat(features, -1).cpu(), document.counts, length)

    def line_features(self, q, keys, own, document, real, causal, asked):
        """Four statistics per head of how the question's tokens attend to each line."""
        q = q.transpose(0, 1).float()
        logits = q @ keys.float().T
        # logsumexp and masked_fill would do, but each loads kernels that hold 0.4 to 0.9 GB of memory.
        seen = torch.cat([torch.where(real, logits, -torch.inf), torch.where(causal, q @ own.float().T, -torch.inf)], -1)
        centered = logits - (logits * real).sum(-1, True) / document.length
        tokens = torch.cat([
            torch.where(asked, seen.log_softmax(-1)[..., : len(keys)], -torch.inf).amax(1),
            torch.where(asked, centered, -torch.inf).amax(1),
            (logits * asked).sum(1) / asked.sum(),
        ])[:, 1 : document.length]
        lines, index = len(document.counts), document.line_ids.expand(len(tokens), -1)
        most = torch.zeros(len(tokens), lines, device=self.device).scatter_reduce(1, index, tokens, "amax", include_self=False)
        counts = document.counts.to(self.device)
        softmax, peak, raw = most.chunk(3)
        mean = torch.zeros_like(peak).scatter_add(1, index[: self.heads], tokens[self.heads : 2 * self.heads]) / counts.clamp_min(1)
        return torch.cat([torch.where(counts == 0, -15.0, softmax), peak, mean, raw]).T

    @torch.inference_mode()
    def score(self, items, probes, context="", deadline=None):
        """Per probe, one 0-1 score per item; and the tokens read.

        Raises TimeoutError once the items left clearly cannot be read by the deadline (time.monotonic)."""
        began = time.monotonic()
        queries = [ids[len(self.prefix) - QUERY_TOKENS :] for ids in self.encode([f"{context}\n{probe}{SUFFIX}" if context else probe + SUFFIX for probe in probes])]
        digest, scores, tokens = document_key(items), [[] for _ in probes], 0
        if self.document and self.document.digest == digest:
            for answer, query in zip(scores, queries):
                answer += self.ask(self.document, query).tolist()
            return scores, sum(map(len, queries))
        self.document = None
        rows = self.encode_lines(items)
        if sum(map(len, rows)) > LONG_TOKENS and not any(map(CLOCK.search, [*probes, context])):
            rows = self.encode_lines([TIMESTAMP.sub("", item) for item in items])
        depth = min(self.exits) if sum(map(len, rows)) > LONG_TOKENS else self.depth
        for end, size, window in token_windows(rows, WINDOW_TOKENS):
            document = self.read(window, digest, depth)
            for answer, query in zip(scores, queries):
                answer += self.ask(document, query).tolist()
            tokens += size + sum(map(len, queries))
            now = time.monotonic()
            if deadline is not None and end < len(items) and now + FASTER_PACE * (now - began) * (len(items) - end) / end > deadline:
                raise TimeoutError(f"read {end}")
        if len(window) == len(items):
            self.document = document
        # Buffers of one document size rarely fit the next, and this GPU shares its memory with everything else.
        torch.accelerator.empty_cache()
        return scores, tokens

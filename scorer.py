import copy

import arc_runtime

arc_runtime.activate()

import torch
import torch.nn.functional as F
from transformers import AttentionInterface, AutoModelForCausalLM, DynamicCache

from ranking import Ranking


class Probe:
    active = False
    doc_start = 0
    line_of_token: torch.Tensor
    lines = 0
    layers: list[torch.Tensor] = []


def reading_attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    groups = module.num_key_value_groups
    key = key.repeat_interleave(groups, dim=1)
    value = value.repeat_interleave(groups, dim=1)
    asked, total = query.shape[2], key.shape[2]
    mask = None
    if asked != total:
        mask = torch.ones(asked, total, dtype=torch.bool, device=query.device).tril(total - asked)
    if Probe.active:
        Probe.layers.append(line_attention(query[0], key[0], scaling, mask))
    out = F.scaled_dot_product_attention(query, key, value, attn_mask=mask, is_causal=mask is None, scale=scaling)
    return out.transpose(1, 2).contiguous(), None


def line_attention(query, key, scaling, mask):
    logits = (query @ key.transpose(1, 2)).float() * scaling
    weights = logits.masked_fill_(~mask, float("-inf")).softmax(-1)
    doc = weights[:, :, Probe.doc_start : Probe.doc_start + len(Probe.line_of_token)]
    index = Probe.line_of_token.expand(doc.shape[0], -1)
    out = []
    for tokens in (doc[:, -1], doc.mean(1)):
        empty = torch.zeros(doc.shape[0], Probe.lines, device=doc.device)
        out.append(empty.scatter_add(1, index, tokens))
        out.append(empty.scatter_reduce(1, index, tokens, "amax"))
    return torch.stack(out)


AttentionInterface.register("reading", reading_attention)


def shares(attention):
    return attention / attention.sum(-1, keepdim=True).clamp_min(1e-9)


def combine(asked, blank, mode):
    """[heads, lines] attention to one score per line, scaled so the top line is 1."""
    asked, blank = shares(asked).mean(0), shares(blank).mean(0)
    floor = 0.1 / asked.shape[-1]
    lift = (asked + floor) / (blank + floor)
    scores = {"raw": asked, "lift": lift, "both": asked * lift}[mode]
    return scores / scores.max().clamp_min(1e-9)


class Scorer(Ranking):
    _concatenate = staticmethod(torch.cat)
    _combine = staticmethod(combine)

    def __init__(self, folder, heads_file=None):
        """Without a heads file every layer runs, which calibration needs."""
        self.device = torch.accelerator.current_accelerator(check_available=True)
        if self.device is None:
            raise SystemExit("no supported GPU: needs an Intel Arc GPU, an NVIDIA GPU or an Apple Silicon Mac")
        super().__init__(folder, heads_file)
        model = AutoModelForCausalLM.from_pretrained(folder, dtype=torch.bfloat16, attn_implementation="reading")
        self.model = model.model
        kinds = getattr(self.model.config, "layer_types", None) or ["full_attention"] * len(self.model.layers)
        # Heads are numbered by attention layer. Qwen3.5 has other layers in between, which attend to nothing.
        attending = [i for i, kind in enumerate(kinds) if kind != "linear_attention"]
        self.recurrent = len(attending) < len(kinds)
        self.depth = len(attending)
        if heads_file:
            self.model.layers = self.model.layers[: attending[max(self.layers)] + 1]
            self.model.config.num_hidden_layers = len(self.model.layers)
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def features(self, items, probes, context=""):
        """Per probe, attention per [layer, kind, head, item]; and the tokens read."""
        prefix, Probe.doc_start, line_ids = self._prefix(items, context)
        Probe.line_of_token = torch.tensor(line_ids, device=self.device)
        Probe.lines = len(items)
        cache = DynamicCache(config=self.model.config) if self.recurrent else DynamicCache()
        self.model(input_ids=torch.tensor([prefix], device=self.device), cache=cache, use_cache=True)
        read, found = len(prefix), []
        for tail in self.encode(["\n" + probe for probe in probes]):
            Probe.layers = []
            Probe.active = True
            # A recurrent layer's state cannot be rewound, so each probe reads from its own copy.
            branch = copy.deepcopy(cache) if self.recurrent else cache
            try:
                self.model(input_ids=torch.tensor([tail], device=self.device), cache=branch, use_cache=True)
            finally:
                Probe.active = False
            if not self.recurrent:
                cache.crop(-len(tail))
            read += len(tail)
            found.append(torch.stack(Probe.layers))
        return found, read

    def _synchronize(self) -> None:
        torch.accelerator.synchronize()

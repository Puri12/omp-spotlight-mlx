"""Vulkan prefill through llama.cpp, with the attention readout done on the host."""

import ctypes
import json
import re
import time
from pathlib import Path

import numpy as np

import vulkan_build
from ranking import FASTER_PACE, KINDS, Ranking

# Attention time grows with the square of the window. On an M1 Max 4,000 ranks as well as 8,000 did; 2,000 loses 2 points of recall.
WINDOW_TOKENS = 4000
# The server passes up to 8,000 characters of context and 2,000 of probe, at worst about a token each.
CONTEXT_TOKENS = WINDOW_TOKENS + 10240
UBATCH_TOKENS = 2048
PRECISION = "f16"


def _library(path: Path) -> ctypes.CDLL:
    library = ctypes.CDLL(str(path))
    ints = ctypes.POINTER(ctypes.c_int32)
    library.reader_open.argtypes = [ctypes.c_char_p, ints, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
    library.reader_open.restype = ctypes.c_void_p
    library.reader_device.argtypes = [ctypes.c_void_p]
    library.reader_device.restype = ctypes.c_char_p
    library.reader_read.argtypes = [ctypes.c_void_p, ints, ctypes.c_int32, ctypes.c_int32]
    library.reader_read.restype = ctypes.c_int32
    library.reader_values.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.POINTER(ctypes.c_int64)]
    library.reader_values.restype = ctypes.POINTER(ctypes.c_float)
    return library


def _attention(query: np.ndarray, key: np.ndarray) -> np.ndarray:
    """[probe token, dim] queries and [token, dim] keys, both ending at the last probe token, to [probe token, token]."""
    length, total = len(query), len(key)
    logits = query @ key.T / np.sqrt(query.shape[-1])
    logits[np.arange(total) > total - length + np.arange(length)[:, None]] = -np.inf
    logits -= logits.max(axis=-1, keepdims=True)
    weights = np.exp(logits)
    return weights / weights.sum(axis=-1, keepdims=True)


def _shares(attention: np.ndarray) -> np.ndarray:
    return attention / np.maximum(attention.sum(axis=-1, keepdims=True), 1e-9)


def combine(asked: np.ndarray, blank: np.ndarray, mode: str) -> np.ndarray:
    """[heads, lines] attention to one score per line, scaled so the top line is 1."""
    asked, blank = _shares(asked).mean(axis=0), _shares(blank).mean(axis=0)
    floor = 0.1 / asked.shape[-1]
    lift = (asked + floor) / (blank + floor)
    scores = {"raw": asked, "lift": lift, "both": asked * lift}[mode]
    return scores / np.maximum(scores.max(), 1e-9)


class VulkanScorer(Ranking):
    window_tokens = WINDOW_TOKENS
    _concatenate = staticmethod(np.concatenate)
    _combine = staticmethod(combine)

    def __init__(self, folder: Path, heads_file: Path, revision: str, report=lambda text: None) -> None:
        super().__init__(folder, heads_file)
        read_layers = sorted(set(self.layers))
        self.chosen = [(read_layers.index(layer), head) for layer, head in zip(self.layers, self.heads)]
        kind = KINDS[self.kind]
        self.last_only = kind.startswith("last")
        self.pool = np.add if kind.endswith("sum") else np.maximum
        # features() returns only the chosen heads, already pooled the chosen way.
        self.layers, self.kind, self.heads = list(range(len(self.chosen))), 0, [0] * len(self.chosen)
        self.read_layers = read_layers
        self.head_size = json.loads((Path(folder) / "config.json").read_text())["head_dim"]
        library, weights = vulkan_build.prepare(Path(folder), revision, read_layers[-1] + 1, PRECISION, report)
        self.library = _library(library)
        report("loading")
        chosen = (ctypes.c_int32 * len(read_layers))(*read_layers)
        self.reader = self.library.reader_open(str(weights).encode(), chosen, len(read_layers), CONTEXT_TOKENS, UBATCH_TOKENS)
        if not self.reader:
            raise SystemExit("no usable Vulkan GPU, or the model could not be loaded on it")
        self.device = self.library.reader_device(self.reader).decode()
        self.cached: list[int] = []
        self.cached_keys: list[np.ndarray] = [np.empty((0, 0, self.head_size), np.float32)] * len(read_layers)
        self.deadline: float | None = None
        self.began = 0.0
        self.total = self.done = 0

    def gpu_memory(self) -> int:
        """Bytes the driver reports for this process."""
        clients = {}
        for entry in Path("/proc/self/fdinfo").iterdir():
            try:
                text = entry.read_text()
            except FileNotFoundError:
                continue
            if client := re.search(r"^drm-client-id:\s*(\d+)", text, re.M):
                sizes = re.findall(r"^drm-total-\S+:\s*(\d+)(?: (KiB|MiB))?$", text, re.M)
                clients[client[1]] = sum(int(size) * {"": 1, "KiB": 1 << 10, "MiB": 1 << 20}[unit] for size, unit in sizes)
        return sum(clients.values())

    def _read(self, tokens: list[int], keep: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
        status = self.library.reader_read(self.reader, (ctypes.c_int32 * len(tokens))(*tokens), len(tokens), keep)
        if status:
            raise RuntimeError(f"Vulkan forward pass failed ({status})")
        length = ctypes.c_int64()
        both = []
        for is_key in (0, 1):
            layers = []
            for layer in range(len(self.read_layers)):
                values = self.library.reader_values(self.reader, layer, is_key, ctypes.byref(length))
                layers.append(np.ctypeslib.as_array(values, (length.value,)).reshape(len(tokens), -1, self.head_size).copy())
            both.append(layers)
        return both[0], both[1]

    def score(
        self, items: list[str], probes: list[str], context: str = "", deadline: float | None = None
    ) -> tuple[list[list[float]], int]:
        self.deadline, self.began, self.total, self.done = deadline, time.monotonic(), len(items), 0
        return super().score(items, probes, context, deadline)

    def _give_up_if_late(self, read: float) -> None:
        """The check Ranking makes between windows, for within one: a window can take longer than the deadline."""
        now = time.monotonic()
        if self.deadline is not None and now + FASTER_PACE * (now - self.began) * (self.total - read) / read > self.deadline:
            raise TimeoutError(f"read {read:.0f}")

    def _prefill(self, prefix: list[int], items: int) -> list[np.ndarray]:
        """Read only what differs from the last prefix, which stays in the KV cache."""
        pairs = zip(prefix, self.cached)
        same = next((i for i, (new, old) in enumerate(pairs) if new != old), min(len(prefix), len(self.cached)))
        parts, self.cached = [[keys[:same]] if same else [] for keys in self.cached_keys], []
        for start in range(same, len(prefix), UBATCH_TOKENS):
            chunk = prefix[start : start + UBATCH_TOKENS]
            _, added = self._read(chunk, start)
            for part, keys in zip(parts, added, strict=True):
                part.append(keys)
            if start + len(chunk) < len(prefix):
                self._give_up_if_late(self.done + items * (start + len(chunk)) / len(prefix))
        self.cached_keys = [np.concatenate(part) for part in parts]
        self.cached = prefix
        return self.cached_keys

    def features(self, items: list[str], probes: list[str], context: str = "") -> tuple[list[np.ndarray], int]:
        """Each question rewinds the KV cache to the end of the prefix."""
        prefix, doc_start, lines = self._prefix(items, context)
        line_starts = np.flatnonzero(np.diff(lines, prepend=-1))
        prefix_keys = self._prefill(prefix, len(items))
        self.done += len(items)
        read, found = len(prefix), []
        for tail in self.encode(["\n" + probe for probe in probes]):
            queries, keys = self._read(tail, len(prefix))
            pooled = []
            for layer, head in self.chosen:
                group = head * keys[layer].shape[1] // queries[layer].shape[1]
                key = np.concatenate((prefix_keys[layer][:, group], keys[layer][:, group]))
                weights = _attention(queries[layer][-1:, head] if self.last_only else queries[layer][:, head], key)
                pooled.append(self.pool.reduceat(weights.mean(axis=0)[doc_start : len(prefix)], line_starts))
            found.append(np.stack(pooled)[:, None, None])
            read += len(tail)
        return found, read

    def _synchronize(self) -> None:
        """Every read already waited for the GPU."""

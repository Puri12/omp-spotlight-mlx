"""Backend-independent line encoding, head selection and windowed ranking."""

import json
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Final

# Window times vary by about a third, so give up only if even a faster pace would miss the deadline.
FASTER_PACE: Final = 0.7
KINDS: Final = ("last_sum", "last_max", "mean_sum", "mean_max")
MAX_ITEM_TOKENS: Final = 256
WINDOW_TOKENS: Final = 8000
PROBE: Final = "To get {intent}, the key line is: `"
BLANK_PROBE: Final = PROBE.replace("{intent}", "anything")
MODES: Final = ("raw", "lift", "both")


class Ranking:
    """Backends supply features, concatenation, normalization and synchronization."""

    window_tokens = WINDOW_TOKENS

    def __init__(self, folder: Path, heads_file: Path | None) -> None:
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(Path(folder) / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        if heads_file is not None:
            chosen = json.loads(heads_file.read_text())
            self.kind = KINDS.index(chosen["kind"])
            self.mode = chosen["mode"]
            self.layers, self.heads = map(list, zip(*chosen["heads"]))

    def encode(self, texts: list[str]) -> list[list[int]]:
        return [row.ids for row in self.tokenizer.encode_batch(texts, add_special_tokens=False)]

    def _prefix(self, items: list[str], context: str) -> tuple[list[int], int, list[int]]:
        head = self.encode([f"{context}\n"])[0]
        rows = [ids[:MAX_ITEM_TOKENS] for ids in self.encode([item + "\n" for item in items])]
        prefix = head + [token for row in rows for token in row]
        return prefix, len(head), [i for i, row in enumerate(rows) for _ in row]

    def windows(self, items: list[str]) -> Iterator[list[str]]:
        window, used = [], 0
        for item, ids in zip(items, self.encode([item + "\n" for item in items]), strict=True):
            size = min(len(ids), MAX_ITEM_TOKENS)
            if window and used + size > self.window_tokens:
                yield window
                window, used = [], 0
            window.append(item)
            used += size
        yield window

    def score(
        self, items: list[str], probes: list[str], context: str = "", deadline: float | None = None
    ) -> tuple[list[list[float]], int]:
        """Per probe, one 0-1 score per item; and the tokens read.

        Raises TimeoutError once the items left clearly cannot be read by the deadline (time.monotonic)."""
        asked = list(probes) if self.mode == "raw" else [*probes, BLANK_PROBE]
        parts, tokens, read = [[] for _ in asked], 0, 0
        windows = list(self.windows(items))
        began = time.monotonic()
        for window in windows:
            found, count = self.features(window, asked, context)
            for part, attention in zip(parts, found, strict=True):
                part.append(attention[self.layers, self.kind, self.heads])
            tokens += count
            read += len(window)
            if deadline is not None and read < len(items):
                # The GPU runs behind Python, so without waiting for it every window would look instant.
                self._synchronize()
                now = time.monotonic()
                if now + FASTER_PACE * (now - began) * (len(items) - read) / read > deadline:
                    raise TimeoutError(f"read {read}")
        found = [self._concatenate(part, -1) for part in parts]
        return [self._combine(answer, found[-1], self.mode).tolist() for answer in found[: len(probes)]], tokens

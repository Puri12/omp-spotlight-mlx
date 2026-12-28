"""Select retrieval heads with the same calibration objective on MLX and Torch."""

import json
import statistics
from pathlib import Path
from typing import TYPE_CHECKING

from ranking import BLANK_PROBE, KINDS, MODES, PROBE

if TYPE_CHECKING:
    from mlx_scorer import MLXScorer
    from scorer import Scorer


def calibrate(calibration: list[tuple[str, list[str], str, set[int]]], scorer: "MLXScorer | Scorer", heads_file: Path, *, mlx: bool = False) -> None:
    """Optimize mean category AUC, preferring shallower exits within 0.005 of a deeper one."""
    if mlx:
        import mlx.core as ops
        from mlx_scorer import combine
    else:
        import torch as ops
        from scorer import combine

    def auc_per_head(attention, gold):
        # Ranks are one-based. As in the CUDA calibration, ties get plain ranks.
        if mlx:
            ranks = ops.argsort(ops.argsort(attention, axis=-1), axis=-1).astype(ops.float32) + 1
            index = ops.array(sorted(gold))
        else:
            ranks = attention.argsort(-1).argsort(-1).float() + 1
            index = sorted(gold)
        positives, total = len(gold), attention.shape[-1]
        return (ranks[..., index].sum(-1) - positives * (positives + 1) / 2) / (positives * (total - positives))

    per_head = {}
    cached = []
    for group, lines, question, gold in calibration:
        (asked, blank), _ = scorer.features(lines, [PROBE.replace("{intent}", question), BLANK_PROBE])
        if mlx:
            shared = [x / ops.maximum(x.sum(axis=-1, keepdims=True), 1e-9) for x in (asked, blank)]
        else:
            shared = [x / x.sum(-1, keepdim=True).clamp_min(1e-9) for x in (asked, blank)]
        lift = (shared[0] + 0.1 / len(lines)) / (shared[1] + 0.1 / len(lines))
        for mode, values in {"raw": asked, "lift": lift, "both": shared[0] * lift}.items():
            auc = auc_per_head(values, gold)
            if mlx:
                ops.eval(auc)
            per_head.setdefault((mode, group), []).append(auc if mlx else auc.cpu())
        cached.append((group, asked, blank, gold) if mlx else (group, asked.cpu(), blank.cpu(), gold))
    groups = sorted({group for _, group in per_head})
    quality = {mode: sum(ops.stack(per_head[mode, group]).mean(0) for group in groups) for mode in MODES}
    best = None
    for depth in [round(scorer.depth * share) for share in (0.36, 0.5, 0.64, 0.78, 1)]:
        depth_best = None
        for mode in MODES:
            for k, kind in enumerate(KINDS):
                flat = quality[mode][:depth, k].flatten()
                order = ops.argsort(-flat).tolist() if mlx else flat.argsort(descending=True).tolist()
                for count in (1, 4, 8, 16):
                    chosen = [divmod(i, quality[mode].shape[2]) for i in order[:count]]
                    layers, heads = map(list, zip(*chosen))
                    if mlx:
                        layers, heads = ops.array(layers), ops.array(heads)
                    by_group = {}
                    for group, asked, blank, gold in cached:
                        values = combine(asked[layers, k, heads], blank[layers, k, heads], mode)
                        by_group.setdefault(group, []).append(auc_per_head(values, gold))
                    if mlx:
                        ops.eval(list(by_group.values()))
                    value = statistics.mean(statistics.mean(score.item() for score in v) for v in by_group.values())
                    if depth_best is None or value > depth_best["calibration_auc"]:
                        depth_best = {"kind": kind, "mode": mode, "heads": chosen, "calibration_auc": value}
        print(f"layers<={depth}: {depth_best['mode']} {depth_best['kind']} x{len(depth_best['heads'])} calibration AUC {depth_best['calibration_auc']:.3f}")
        if best is None or depth_best["calibration_auc"] > best["calibration_auc"] + 0.005:
            best = depth_best
    heads_file.write_text(json.dumps(best, indent=1))
    print("chosen", best)

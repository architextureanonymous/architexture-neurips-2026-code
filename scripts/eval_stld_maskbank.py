#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from proposal_space_route.io_utils import ensure_binary, ensure_binary_gt, read_mask_raw
from proposal_space_route.metrics import ari_score_binary, iou_score


MASKBANK_RE = re.compile(r"^mask_(\d+)_(\d+)\.png$")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Evaluate STLD direct-foreground recovery for both mask banks "
            "(TextureSAM-style mask_<proposal>_<image>.png) and single-mask outputs."
        )
    )
    p.add_argument("--benchmark-root", type=Path, required=True)
    p.add_argument("--method", action="append", nargs=2, metavar=("NAME", "DIR"), required=True)
    p.add_argument("--out-json", type=Path, required=True)
    p.add_argument("--out-csv", type=Path, required=True)
    return p.parse_args()


def load_binary(path: Path, *, gt: bool) -> np.ndarray:
    raw = read_mask_raw(path)
    return ensure_binary_gt(raw, strict=False, source_name=str(path)) if gt else ensure_binary(raw, source_name=str(path))


def _mean(vals: list[float]) -> float:
    return float(np.mean(vals)) if vals else 0.0


def _load_predictions(root: Path) -> tuple[dict[int, list[np.ndarray]], str]:
    single_files = sorted(p for p in root.glob("*.png") if p.is_file() and p.stem.isdigit())
    if single_files:
        out: dict[int, list[np.ndarray]] = {}
        for p in single_files:
            out[int(p.stem)] = [load_binary(p, gt=False)]
        return out, "single_mask"

    out = {}
    for p in sorted(root.glob("mask_*_*.png")):
        m = MASKBANK_RE.match(p.name)
        if m is None:
            continue
        image_id = int(m.group(2))
        out.setdefault(image_id, []).append(load_binary(p, gt=False))
    return out, "mask_bank"


def _score_image(gt: np.ndarray, preds: list[np.ndarray]) -> tuple[float, float, bool]:
    if not preds:
        return 0.0, 0.0, False
    overlapping = [p for p in preds if np.logical_and(p > 0, gt > 0).sum() > 0]
    chosen = overlapping if overlapping else preds
    ious = [float(iou_score(p, gt)) for p in chosen]
    aris = [float(ari_score_binary(p, gt)) for p in chosen]
    return _mean(ious), _mean(aris), True


def main() -> int:
    args = parse_args()
    image_ids = sorted(int(p.stem) for p in (args.benchmark_root / "images").glob("*.png"))

    methods = [(name, Path(path)) for name, path in args.method]
    loaded = {name: _load_predictions(root) for name, root in methods}

    rows: list[dict[str, object]] = []
    summary: dict[str, object] = {
        "benchmark_root": str(args.benchmark_root),
        "num_images": int(len(image_ids)),
        "methods": {},
    }

    per_method_scores: dict[str, list[tuple[float, float, bool]]] = {name: [] for name, _ in methods}
    for image_id in image_ids:
        gt = load_binary(args.benchmark_root / "labels" / f"{image_id}.png", gt=True)
        row: dict[str, object] = {"image_id": int(image_id)}
        for name, _ in methods:
            pred_map, mode = loaded[name]
            preds = pred_map.get(image_id, [])
            miou, ari, present = _score_image(gt, preds)
            row[f"{name}_mode"] = mode
            row[f"{name}_present"] = bool(present)
            row[f"{name}_mask_count"] = int(len(preds))
            row[f"{name}_miou"] = float(miou)
            row[f"{name}_ari"] = float(ari)
            per_method_scores[name].append((miou, ari, present))
        rows.append(row)

    for name, _ in methods:
        scores = per_method_scores[name]
        covered = [(miou, ari) for miou, ari, present in scores if present]
        all_scores = [(miou, ari) for miou, ari, _ in scores]
        pred_map, mode = loaded[name]
        summary["methods"][name] = {
            "mode": mode,
            "coverage": int(sum(1 for _, _, present in scores if present)),
            "all": {
                "miou": _mean([miou for miou, _ in all_scores]),
                "ari": _mean([ari for _, ari in all_scores]),
            },
            "covered": {
                "miou": _mean([miou for miou, _ in covered]),
                "ari": _mean([ari for _, ari in covered]),
            },
            "mean_mask_count_on_present": _mean([len(pred_map.get(image_id, [])) for image_id in image_ids if image_id in pred_map]),
        }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")

    fieldnames = ["image_id"]
    for name, _ in methods:
        fieldnames.extend([f"{name}_mode", f"{name}_present", f"{name}_mask_count", f"{name}_miou", f"{name}_ari"])
    with args.out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

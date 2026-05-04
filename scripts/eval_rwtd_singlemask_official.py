#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


MASKBANK_RE = re.compile(r"^mask_\d+_(\d+)\.png$")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Export a single-mask RWTD prediction directory into the official mask-bank "
            "layout, then evaluate both full-256 and the common-253 subset defined by a "
            "baseline official export."
        )
    )
    p.add_argument("--src-masks-dir", type=Path, required=True)
    p.add_argument("--baseline-official-root", type=Path, required=True)
    p.add_argument("--gt-folder", type=Path, required=True)
    p.add_argument("--upstream-root", type=Path, required=True)
    p.add_argument("--out-root", type=Path, required=True)
    return p.parse_args()


def _parse_common_ids(mask_root: Path) -> set[int]:
    out: set[int] = set()
    for p in mask_root.glob("mask_*_*.png"):
        m = MASKBANK_RE.match(p.name)
        if m is not None:
            out.add(int(m.group(1)))
    return out


def _clean_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def _copy_singlemask_exports(src_dir: Path, full_dir: Path, common_dir: Path, common_ids: set[int]) -> dict[str, int]:
    copied_full = 0
    copied_common = 0
    for src in sorted(src_dir.glob("*.png")):
        if not src.stem.isdigit():
            continue
        image_id = int(src.stem)
        dst_name = f"mask_0_{image_id}.png"
        shutil.copy2(src, full_dir / dst_name)
        copied_full += 1
        if image_id in common_ids:
            shutil.copy2(src, common_dir / dst_name)
            copied_common += 1
    return {"copied_full": copied_full, "copied_common253": copied_common}


def _run_eval(pred_folder: Path, gt_folder: Path, upstream_root: Path, out_json: Path) -> dict:
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "eval_upstream_texture_metrics.py"),
        "--pred-folder",
        str(pred_folder),
        "--gt-folder",
        str(gt_folder),
        "--upstream-root",
        str(upstream_root),
        "--out-json",
        str(out_json),
    ]
    subprocess.run(cmd, check=True)
    return json.loads(out_json.read_text(encoding="utf-8"))


def main() -> int:
    args = parse_args()
    common_ids = _parse_common_ids(args.baseline_official_root)
    if not common_ids:
        raise RuntimeError(f"No common-253 ids found in {args.baseline_official_root}")

    full_dir = args.out_root / "official_export"
    common_dir = args.out_root / "official_export_common253"
    _clean_dir(full_dir)
    _clean_dir(common_dir)

    copy_stats = _copy_singlemask_exports(args.src_masks_dir, full_dir, common_dir, common_ids)
    full_eval = _run_eval(full_dir, args.gt_folder, args.upstream_root, args.out_root / "official_eval_full256.json")
    common_eval = _run_eval(
        common_dir, args.gt_folder, args.upstream_root, args.out_root / "official_eval_common253.json"
    )

    summary = {
        "src_masks_dir": str(args.src_masks_dir.resolve()),
        "baseline_official_root": str(args.baseline_official_root.resolve()),
        "gt_folder": str(args.gt_folder.resolve()),
        "upstream_root": str(args.upstream_root.resolve()),
        "copy_stats": copy_stats,
        "full256": {
            "miou": float(full_eval["noagg_official"]["overall_average_iou"]),
            "ari": float(full_eval["noagg_official"]["overall_average_rand_index"]),
            "num_pred_image_ids": int(full_eval["noagg_official"]["num_pred_image_ids"]),
        },
        "common253": {
            "miou": float(common_eval["noagg_official"]["overall_average_iou"]),
            "ari": float(common_eval["noagg_official"]["overall_average_rand_index"]),
            "num_pred_image_ids": int(common_eval["noagg_official"]["num_pred_image_ids"]),
        },
    }
    (args.out_root / "official_eval_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

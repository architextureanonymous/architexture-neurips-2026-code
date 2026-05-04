#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compute reviewer-facing bootstrap confidence intervals for retained headline rows.")
    p.add_argument("--rwtd-final-root", type=Path, required=True)
    p.add_argument("--rwtd-texturesam-root", type=Path, required=True)
    p.add_argument("--rwtd-gt-root", type=Path, required=True)
    p.add_argument("--rwtd-upstream-root", type=Path, required=True)
    p.add_argument("--stld-per-image-csv", type=Path, required=True)
    p.add_argument("--out-json", type=Path, required=True)
    p.add_argument("--num-bootstrap", type=int, default=5000)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def _bootstrap_mean(values: np.ndarray, rng: np.random.Generator, n_boot: int) -> dict[str, float]:
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    samples = values[idx].mean(axis=1)
    return {
        "mean": float(values.mean()),
        "ci95_low": float(np.quantile(samples, 0.025)),
        "ci95_high": float(np.quantile(samples, 0.975)),
    }


def _bootstrap_delta(a: np.ndarray, b: np.ndarray, rng: np.random.Generator, n_boot: int) -> dict[str, float]:
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    samples = (a[idx] - b[idx]).mean(axis=1)
    delta = a - b
    return {
        "mean_delta": float(delta.mean()),
        "ci95_low": float(np.quantile(samples, 0.025)),
        "ci95_high": float(np.quantile(samples, 0.975)),
    }


def _load_rwtd_image_metrics(pred_folder: Path, gt_folder: Path, upstream_root: Path) -> dict[int, dict[str, float]]:
    sys.path.insert(0, str(upstream_root.resolve()))
    import eval_no_agg_masks as noagg  # type: ignore

    gt_masks_by_image = noagg.load_gt_masks_as_instances(str(gt_folder))
    pred_masks_by_image = noagg.load_masks_from_folder(str(pred_folder))
    metrics_results, _, _ = noagg.calculate_metrics_per_gt(pred_masks_by_image, gt_masks_by_image)

    rows: dict[int, dict[str, list[float]]] = {}
    for (image_id, _gt_id), item in metrics_results.items():
        iid = int(image_id)
        rows.setdefault(iid, {"iou": [], "ari": []})
        rows[iid]["iou"].append(float(item["average_iou"]))
        rows[iid]["ari"].append(float(item["average_rand_index"]))

    out: dict[int, dict[str, float]] = {}
    for iid, item in rows.items():
        out[iid] = {
            "iou": float(np.mean(item["iou"])),
            "ari": float(np.mean(item["ari"])),
        }
    return out


def _load_stld_rows(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open() as f:
        return list(csv.DictReader(f))


def main() -> None:
    args = parse_args()
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    rwtd_final = _load_rwtd_image_metrics(args.rwtd_final_root, args.rwtd_gt_root, args.rwtd_upstream_root)
    rwtd_tex = _load_rwtd_image_metrics(args.rwtd_texturesam_root, args.rwtd_gt_root, args.rwtd_upstream_root)
    rwtd_common_ids = sorted(set(rwtd_final) & set(rwtd_tex))

    rwtd_final_iou = np.asarray([rwtd_final[i]["iou"] for i in rwtd_common_ids], dtype=np.float64)
    rwtd_final_ari = np.asarray([rwtd_final[i]["ari"] for i in rwtd_common_ids], dtype=np.float64)
    rwtd_tex_iou = np.asarray([rwtd_tex[i]["iou"] for i in rwtd_common_ids], dtype=np.float64)
    rwtd_tex_ari = np.asarray([rwtd_tex[i]["ari"] for i in rwtd_common_ids], dtype=np.float64)

    stld_rows = _load_stld_rows(args.stld_per_image_csv)
    stld_all_arch_iou = np.asarray([float(r["ArchiTexture_miou"]) for r in stld_rows], dtype=np.float64)
    stld_all_arch_ari = np.asarray([float(r["ArchiTexture_ari"]) for r in stld_rows], dtype=np.float64)
    stld_all_tex_iou = np.asarray([float(r["TextureSAM0p3_miou"]) for r in stld_rows], dtype=np.float64)
    stld_all_tex_ari = np.asarray([float(r["TextureSAM0p3_ari"]) for r in stld_rows], dtype=np.float64)
    stld_common = [r for r in stld_rows if r["TextureSAM0p3_present"] == "True"]
    stld_common_arch_iou = np.asarray([float(r["ArchiTexture_miou"]) for r in stld_common], dtype=np.float64)
    stld_common_arch_ari = np.asarray([float(r["ArchiTexture_ari"]) for r in stld_common], dtype=np.float64)
    stld_common_tex_iou = np.asarray([float(r["TextureSAM0p3_miou"]) for r in stld_common], dtype=np.float64)
    stld_common_tex_ari = np.asarray([float(r["TextureSAM0p3_ari"]) for r in stld_common], dtype=np.float64)

    payload = {
        "config": {
            "num_bootstrap": args.num_bootstrap,
            "seed": args.seed,
            "rwtd_common253_count": len(rwtd_common_ids),
            "stld_all_count": len(stld_rows),
            "stld_common182_count": len(stld_common),
        },
        "rwtd_common253": {
            "architexture": {
                "miou": _bootstrap_mean(rwtd_final_iou, rng, args.num_bootstrap),
                "ari": _bootstrap_mean(rwtd_final_ari, rng, args.num_bootstrap),
            },
            "texturesam_0p3": {
                "miou": _bootstrap_mean(rwtd_tex_iou, rng, args.num_bootstrap),
                "ari": _bootstrap_mean(rwtd_tex_ari, rng, args.num_bootstrap),
            },
            "delta_arch_minus_texturesam": {
                "miou": _bootstrap_delta(rwtd_final_iou, rwtd_tex_iou, rng, args.num_bootstrap),
                "ari": _bootstrap_delta(rwtd_final_ari, rwtd_tex_ari, rng, args.num_bootstrap),
            },
        },
        "stld_all200": {
            "architexture": {
                "miou": _bootstrap_mean(stld_all_arch_iou, rng, args.num_bootstrap),
                "ari": _bootstrap_mean(stld_all_arch_ari, rng, args.num_bootstrap),
            },
            "texturesam_0p3": {
                "miou": _bootstrap_mean(stld_all_tex_iou, rng, args.num_bootstrap),
                "ari": _bootstrap_mean(stld_all_tex_ari, rng, args.num_bootstrap),
            },
            "delta_arch_minus_texturesam": {
                "miou": _bootstrap_delta(stld_all_arch_iou, stld_all_tex_iou, rng, args.num_bootstrap),
                "ari": _bootstrap_delta(stld_all_arch_ari, stld_all_tex_ari, rng, args.num_bootstrap),
            },
        },
        "stld_common182": {
            "architexture": {
                "miou": _bootstrap_mean(stld_common_arch_iou, rng, args.num_bootstrap),
                "ari": _bootstrap_mean(stld_common_arch_ari, rng, args.num_bootstrap),
            },
            "texturesam_0p3": {
                "miou": _bootstrap_mean(stld_common_tex_iou, rng, args.num_bootstrap),
                "ari": _bootstrap_mean(stld_common_tex_ari, rng, args.num_bootstrap),
            },
            "delta_arch_minus_texturesam": {
                "miou": _bootstrap_delta(stld_common_arch_iou, stld_common_tex_iou, rng, args.num_bootstrap),
                "ari": _bootstrap_delta(stld_common_arch_ari, stld_common_tex_ari, rng, args.num_bootstrap),
            },
        },
    }

    args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()

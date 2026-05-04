#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from proposal_space_route.consolidator import ConsolidationConfig
from proposal_space_route.merge import MergeConfig
from proposal_space_route.pipeline import EvalConfig, TextureSAMV2Pipeline


FIXED_MERGE = MergeConfig(
    adjacency_dilation=3,
    merge_threshold=0.50,
    w_texture=0.65,
    w_boundary=0.30,
    w_hetero=0.20,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run only the learned Stage-A ArchiTexture pipeline on a binary texture benchmark."
    )
    p.add_argument("--rwtd-root", type=Path, required=True)
    p.add_argument("--prompt-masks-root", type=Path, required=True)
    p.add_argument("--baseline-masks-root", type=Path, required=True)
    p.add_argument("--out-root", type=Path, required=True)
    p.add_argument("--max-images", type=int, default=None)

    p.add_argument("--ptd-encoder-ckpt", type=Path, required=True)
    p.add_argument("--ptd-learned-bundle", type=Path, required=True)
    p.add_argument("--variant-name", type=str, default="stageA_learned")
    p.add_argument(
        "--descriptor-mode",
        type=str,
        default="hybrid_ptd",
        choices=["handcrafted", "ptd_convnext", "hybrid_ptd"],
    )

    p.add_argument("--ptd-use-ring-context", dest="ptd_use_ring_context", action="store_true")
    p.add_argument("--no-ptd-use-ring-context", dest="ptd_use_ring_context", action="store_false")
    p.set_defaults(ptd_use_ring_context=True)
    p.add_argument("--ptd-ring-dilation", type=int, default=9)
    p.add_argument("--ptd-ring-min-pixels", type=int, default=24)
    p.add_argument("--ptd-device", type=str, default="cuda")
    return p.parse_args()


def _cfg_ptd_learned(args: argparse.Namespace) -> ConsolidationConfig:
    return ConsolidationConfig(
        min_area=32,
        close_kernel=5,
        keep_largest_component=True,
        hole_area_threshold=64,
        descriptor_mode=str(args.descriptor_mode),
        ptd_checkpoint=args.ptd_encoder_ckpt,
        ptd_device=args.ptd_device,
        ptd_use_ring_context=args.ptd_use_ring_context,
        ptd_ring_dilation=args.ptd_ring_dilation,
        ptd_ring_min_pixels=args.ptd_ring_min_pixels,
        learned_bundle=args.ptd_learned_bundle,
        merge=FIXED_MERGE,
        objective_lambda=0.45,
        objective_mu=0.30,
    )


def main() -> None:
    args = parse_args()
    args.out_root.mkdir(parents=True, exist_ok=True)

    out_dir = args.out_root / "strict_ptd_learned"
    pipe = TextureSAMV2Pipeline(_cfg_ptd_learned(args))
    summary = pipe.run(
        EvalConfig(
            rwtd_root=args.rwtd_root,
            prompt_masks_root=args.prompt_masks_root,
            baseline_masks_root=args.baseline_masks_root,
            out_dir=out_dir,
            max_images=args.max_images,
        )
    )

    payload = {
        "variant_name": args.variant_name,
        "dataset_root": str(args.rwtd_root),
        "prompt_masks_root": str(args.prompt_masks_root),
        "baseline_masks_root": str(args.baseline_masks_root),
        "ptd_encoder_ckpt": str(args.ptd_encoder_ckpt),
        "ptd_learned_bundle": str(args.ptd_learned_bundle),
        "descriptor_mode": str(args.descriptor_mode),
        "metrics": {
            "miou": float(summary.get("v2_miou", 0.0)),
            "ari": float(summary.get("v2_ari", 0.0)),
            "baseline_miou": float(summary.get("baseline_miou", 0.0)),
            "baseline_ari": float(summary.get("baseline_ari", 0.0)),
            "delta_miou_vs_baseline": float(summary.get("delta_miou_vs_baseline", 0.0)),
            "delta_ari_vs_baseline": float(summary.get("delta_ari_vs_baseline", 0.0)),
        },
        "artifacts": {
            "summary_json": str(out_dir / "summary.json"),
            "per_image_csv": str(out_dir / "per_image.csv"),
            "masks_dir": str(out_dir / "masks"),
        },
    }
    (args.out_root / "stageA_learned_only_summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

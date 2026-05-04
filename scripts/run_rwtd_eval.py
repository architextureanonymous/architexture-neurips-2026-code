from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from proposal_space_route.consolidator import ConsolidationConfig
from proposal_space_route.dtd_encoder import DTDTrainConfig, train_dtd_encoder
from proposal_space_route.merge import MergeConfig
from proposal_space_route.pipeline import EvalConfig, TextureSAMV2Pipeline


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run proposal-space-route on RWTD-style data")
    p.add_argument("--rwtd-root", type=Path, required=True)
    p.add_argument("--prompt-masks-root", type=Path, required=True)
    p.add_argument("--baseline-masks-root", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--max-images", type=int, default=None)

    p.add_argument("--descriptor-mode", type=str, default="handcrafted", choices=["handcrafted", "dtd_cnn", "hybrid"])
    p.add_argument("--dtd-checkpoint", type=Path, default=Path("/home/user/proposal-space-route/artifacts/dtd_small_cnn.pt"))
    p.add_argument("--dtd-data-root", type=Path, default=Path("/home/user/proposal-space-route/data/dtd"))
    p.add_argument("--train-dtd-if-missing", action="store_true")
    p.add_argument("--dtd-epochs", type=int, default=5)
    p.add_argument("--dtd-batch-size", type=int, default=64)

    p.add_argument("--min-area", type=int, default=32)
    p.add_argument("--close-kernel", type=int, default=5)
    p.add_argument("--hole-area-threshold", type=int, default=64)

    p.add_argument("--merge-threshold", type=float, default=0.50)
    p.add_argument("--merge-dilation", type=int, default=3)
    p.add_argument("--w-texture", type=float, default=0.65)
    p.add_argument("--w-boundary", type=float, default=0.30)
    p.add_argument("--w-hetero", type=float, default=0.20)

    p.add_argument("--objective-lambda", type=float, default=0.45)
    p.add_argument("--objective-mu", type=float, default=0.30)

    return p.parse_args()


def maybe_train_dtd(args: argparse.Namespace) -> None:
    if args.descriptor_mode not in {"dtd_cnn", "hybrid"}:
        return
    if args.dtd_checkpoint.exists():
        return
    if not args.train_dtd_if_missing:
        raise FileNotFoundError(
            f"DTD checkpoint missing: {args.dtd_checkpoint}. Use --train-dtd-if-missing or provide --dtd-checkpoint."
        )

    train_cfg = DTDTrainConfig(
        data_root=args.dtd_data_root,
        out_ckpt=args.dtd_checkpoint,
        epochs=args.dtd_epochs,
        batch_size=args.dtd_batch_size,
    )
    print(f"Training DTD encoder -> {args.dtd_checkpoint}")
    metrics = train_dtd_encoder(train_cfg)
    print("DTD training metrics:", json.dumps(metrics, indent=2))


def main() -> None:
    args = parse_args()
    maybe_train_dtd(args)

    cons_cfg = ConsolidationConfig(
        min_area=args.min_area,
        close_kernel=args.close_kernel,
        hole_area_threshold=args.hole_area_threshold,
        descriptor_mode=args.descriptor_mode,
        dtd_checkpoint=args.dtd_checkpoint if args.descriptor_mode in {"dtd_cnn", "hybrid"} else None,
        merge=MergeConfig(
            adjacency_dilation=args.merge_dilation,
            merge_threshold=args.merge_threshold,
            w_texture=args.w_texture,
            w_boundary=args.w_boundary,
            w_hetero=args.w_hetero,
        ),
        objective_lambda=args.objective_lambda,
        objective_mu=args.objective_mu,
    )

    pipe = TextureSAMV2Pipeline(cons_cfg)
    summary = pipe.run(
        EvalConfig(
            rwtd_root=args.rwtd_root,
            prompt_masks_root=args.prompt_masks_root,
            baseline_masks_root=args.baseline_masks_root,
            out_dir=args.out_dir,
            max_images=args.max_images,
        )
    )

    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

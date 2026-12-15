from __future__ import annotations

import argparse
import json

from tooth_yolo.multiview_ablation import prepare_multiview_ablation


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Create deterministic list-based Stage I multiview ablation datasets."
    )
    parser.add_argument(
        "--master",
        default="tooth_yolo/data/occlusal_multiview_18.08.2026_master",
    )
    parser.add_argument(
        "--out",
        default="tooth_yolo/data/occlusal_multiview_ablation_v1",
    )
    parser.add_argument(
        "--reference-reference",
        default="tooth_yolo/data/Reference_occlusal_27.07.2026",
    )
    parser.add_argument(
        "--secondary-reference",
        default="tooth_yolo/data/Secondary_occlusal_31.07.2026_patient_clean",
    )
    parser.add_argument("--train-fraction", type=float, default=0.10)
    parser.add_argument("--val-fraction", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch", type=int, default=14)
    parser.add_argument("--max-train-batches", type=int, default=15_000)
    parser.add_argument(
        "--max-epochs",
        type=int,
        default=100,
        help="Cap per-arm epochs after converting the common batch target.",
    )
    parser.add_argument("--warmup-batches", type=int, default=1_000)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    summary = prepare_multiview_ablation(
        master_dataset=args.master,
        out_dir=args.out,
        reference_reference=args.reference_reference,
        secondary_reference=args.secondary_reference,
        train_fraction=args.train_fraction,
        val_fraction=args.val_fraction,
        seed=args.seed,
        batch=args.batch,
        max_train_batches=args.max_train_batches,
        max_epochs=args.max_epochs,
        warmup_batches=args.warmup_batches,
        overwrite=args.overwrite,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

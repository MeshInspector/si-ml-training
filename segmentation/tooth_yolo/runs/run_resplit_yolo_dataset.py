from __future__ import annotations

import argparse
from pathlib import Path

from tooth_yolo.resplit_dataset import resplit_yolo_dataset


"""
Fast resplit for an already prepared YOLO-seg dataset.

This script does not extract polygons from GT masks. It only reuses existing
images/*.png and labels/*.txt from SOURCE_DATASETS and creates a new YOLO
dataset with a different train/val case split and/or angle policy.

Default use case:
    train = all rendered views
    val   = only base phi=0, theta=0 views

CLI examples:
    python -m tooth_yolo.runs.run_resplit_yolo_dataset

    python -m tooth_yolo.runs.run_resplit_yolo_dataset \
      --source tooth_yolo/yolo_dataset_output_07.07.2026 \
      --out tooth_yolo/yolo_dataset_val_base_only \
      --val-view-policy base_only \
      --reuse-source-split

    python -m tooth_yolo.runs.run_resplit_yolo_dataset \
      --val-view-policy selected_angles \
      --val-angle 0,0 \
      --val-angle 5,0

    python -m tooth_yolo.runs.run_resplit_yolo_dataset \
      --source tooth_yolo/yolo_dataset_output_07.07.2026 \
      --source tooth_yolo/yolo_dataset_new_cases \
      --out tooth_yolo/yolo_dataset_merged
"""


SOURCE_DATASET = "tooth_yolo/yolo_dataset_output_08.07.2026_6cls"
SOURCE_DATASETS = [SOURCE_DATASET]
OUT_DATASET = "tooth_yolo/yolo_dataset_output_08.07.2026_6cls_base_only_views"

VAL_FRACTION = 0.15
FIXED_VAL_CASES: str | list[str] | None = None

TRAIN_VIEW_POLICY = "base_only"  # all_views | base_only | selected_angles
TRAIN_ANGLES: list[dict[str, float]] | None = None

VAL_VIEW_POLICY = "base_only"  # all_views | base_only | selected_angles
VAL_ANGLES: list[dict[str, float]] | None = None

LINK_MODE = "hardlink"  # hardlink | copy
SEED = 42
OVERWRITE = True
REUSE_SOURCE_SPLIT = False  # False
SPLIT_GROUP_MODE = "preserve"  # preserve | secondary_patient_id
SPLIT_CONFLICT_POLICY = "error"  # error | train_wins


def main() -> int:
    parser = argparse.ArgumentParser(description="Fast resplit of an already prepared YOLO tooth dataset.")
    parser.add_argument(
        "--source",
        action="append",
        default=None,
        help=f"Prepared source dataset. Can be repeated. Default: {SOURCE_DATASET}",
    )
    parser.add_argument("--out", default=OUT_DATASET, help=f"Output dataset folder. Default: {OUT_DATASET}")
    parser.add_argument("--val-fraction", type=float, default=VAL_FRACTION, help=f"Validation case fraction. Default: {VAL_FRACTION}")
    parser.add_argument("--fixed-val-cases", default=FIXED_VAL_CASES, help="Optional text file with fixed validation case names.")
    parser.add_argument(
        "--train-view-policy",
        choices=["all_views", "base_only", "selected_angles"],
        default=TRAIN_VIEW_POLICY,
        help=f"Train view policy. Default: {TRAIN_VIEW_POLICY}",
    )
    parser.add_argument(
        "--val-view-policy",
        choices=["all_views", "base_only", "selected_angles"],
        default=VAL_VIEW_POLICY,
        help=f"Val view policy. Default: {VAL_VIEW_POLICY}",
    )
    parser.add_argument(
        "--train-angle",
        action="append",
        default=None,
        metavar="PHI,THETA",
        help="Allowed train angle for selected_angles. Can be repeated.",
    )
    parser.add_argument(
        "--val-angle",
        action="append",
        default=None,
        metavar="PHI,THETA",
        help="Allowed val angle for selected_angles. Can be repeated.",
    )
    parser.add_argument("--link-mode", choices=["hardlink", "copy"], default=LINK_MODE, help=f"File materialization mode. Default: {LINK_MODE}")
    parser.add_argument("--seed", type=int, default=SEED, help=f"Split seed. Default: {SEED}")
    parser.add_argument("--no-overwrite", action="store_true", help="Fail if output dataset already exists.")
    parser.add_argument(
        "--reuse-source-split",
        action="store_true",
        default=REUSE_SOURCE_SPLIT,
        help="Reuse train/val groups from every source train_val_test_split.json.",
    )
    parser.add_argument(
        "--split-group-mode",
        choices=["preserve", "secondary_patient_id"],
        default=SPLIT_GROUP_MODE,
        help=f"Preserve metadata groups or recompute Secondary patient IDs. Default: {SPLIT_GROUP_MODE}",
    )
    parser.add_argument(
        "--split-conflict-policy",
        choices=["error", "train_wins"],
        default=SPLIT_CONFLICT_POLICY,
        help=f"How reused source splits resolve a group present in train and val. Default: {SPLIT_CONFLICT_POLICY}",
    )
    args = parser.parse_args()

    train_angles = parse_cli_angles(args.train_angle) if args.train_angle is not None else TRAIN_ANGLES
    val_angles = parse_cli_angles(args.val_angle) if args.val_angle is not None else VAL_ANGLES
    sources = args.source if args.source is not None else SOURCE_DATASETS

    summary = resplit_yolo_dataset(
        source_dataset=sources,
        out_dataset=args.out,
        val_fraction=args.val_fraction,
        fixed_val_cases=args.fixed_val_cases,
        train_view_policy=args.train_view_policy,
        train_angles=train_angles,
        val_view_policy=args.val_view_policy,
        val_angles=val_angles,
        link_mode=args.link_mode,
        seed=args.seed,
        overwrite=not args.no_overwrite,
        reuse_source_split=args.reuse_source_split,
        split_group_mode=args.split_group_mode,
        split_conflict_policy=args.split_conflict_policy,
    )

    print(
        "Resplit complete: "
        f"train_images={summary['train_images']}, "
        f"val_images={summary['val_images']}, "
        f"train_cases={summary['train_cases']}, "
        f"val_cases={summary['val_cases']}"
    )
    print(f"Dataset: {summary['out_dataset']}")
    print(f"Summary: {Path(summary['out_dataset']) / 'resplit_summary.json'}")
    print(f"Split: {summary['split_path']}")
    return 0


def parse_cli_angles(values: list[str]) -> list[dict[str, float]]:
    out: list[dict[str, float]] = []
    for value in values:
        parts = [part.strip() for part in value.split(",")]
        if len(parts) != 2:
            raise ValueError(f"Angle must be PHI,THETA: {value}")
        out.append({"phi": float(parts[0]), "theta": float(parts[1])})
    return out


if __name__ == "__main__":
    raise SystemExit(main())

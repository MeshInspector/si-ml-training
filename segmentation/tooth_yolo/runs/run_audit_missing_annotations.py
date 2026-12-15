from __future__ import annotations

import argparse

from tooth_yolo.audit_annotations import audit_missing_annotations


DEFAULT_DATASET = "tooth_yolo/yolo_dataset_output_Secondary_2000_10.07.2026_base_only_patient_clean"
DEFAULT_WEIGHTS = "runs/segment/train_output_08.07.2026_6cls_base_only_views_100ep/weights/best.pt"
DEFAULT_OUT = "runs/tooth_yolo_secondary_annotation_audit"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Flag likely visible-but-unlabeled teeth using an independent YOLO checkpoint."
    )
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--splits", nargs="+", default=["train", "val"])
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", default="0")
    parser.add_argument("--conf", type=float, default=0.5)
    parser.add_argument("--min-uncovered-fraction", type=float, default=0.7)
    parser.add_argument("--min-mask-area-px", type=int, default=500)
    parser.add_argument(
        "--overlay-limit",
        default="200",
        help="Number of highest-scoring review overlays, or 'all'. Default: 200",
    )
    args = parser.parse_args()
    overlay_limit = None if args.overlay_limit.lower() == "all" else int(args.overlay_limit)
    summary = audit_missing_annotations(
        args.dataset,
        args.weights,
        args.out,
        splits=args.splits,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        conf=args.conf,
        min_uncovered_fraction=args.min_uncovered_fraction,
        min_mask_area_px=args.min_mask_area_px,
        overlay_limit=overlay_limit,
    )
    print("Annotation audit complete")
    print(f"Images: {summary['images']}")
    print(f"Flagged images: {summary['flagged_images']}")
    print(f"Flagged cases: {summary['flagged_cases']}")
    print(f"Images without molar GT: {summary['images_without_molar_gt']}")
    print(f"Output: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

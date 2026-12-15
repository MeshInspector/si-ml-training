from __future__ import annotations

import argparse

from tooth_yolo.rotated_validation import DEFAULT_ANGLES, create_rotated_validation_dataset


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Create deterministic 2D-rotated YOLO segmentation validation datasets."
    )
    parser.add_argument("--source-data", required=True, help="Source YOLO data.yaml.")
    parser.add_argument("--out", required=True, help="Output dataset directory.")
    parser.add_argument("--split", default="val", help="Source split to rotate. Default: val.")
    parser.add_argument(
        "--angles",
        nargs="+",
        type=float,
        default=list(DEFAULT_ANGLES),
        help="Rotation angles in degrees. Defaults to the full -150..180 diagnostic grid.",
    )
    parser.add_argument(
        "--border-value",
        type=int,
        default=114,
        help="Affine padding value. Ultralytics RandomPerspective uses 114.",
    )
    parser.add_argument("--epsilon-px", type=float, default=1.0, help="Output polygon simplification tolerance.")
    parser.add_argument(
        "--min-visible-area-px",
        type=int,
        default=4,
        help="Drop a clipped instance if fewer pixels remain.",
    )
    parser.add_argument(
        "--min-visible-fraction",
        type=float,
        default=0.01,
        help="Drop a clipped instance if less than this source-mask fraction remains.",
    )
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker processes.")
    parser.add_argument("--max-images", type=int, default=None, help="Optional deterministic smoke-test limit.")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing output directory.")
    args = parser.parse_args()

    summary = create_rotated_validation_dataset(
        source_data_yaml=args.source_data,
        out_dir=args.out,
        split=args.split,
        angles=args.angles,
        border_value=args.border_value,
        epsilon_px=args.epsilon_px,
        min_visible_area_px=args.min_visible_area_px,
        min_visible_fraction=args.min_visible_fraction,
        workers=args.workers,
        overwrite=args.overwrite,
        max_images=args.max_images,
    )
    print(f"Rotated validation created: {summary['out_dir']}")
    print(f"Images per angle: {summary['image_count_per_angle']}")
    print(f"Total generated images: {summary['total_generated_images']}")
    print(f"Summary: {summary['out_dir']}/rotation_summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


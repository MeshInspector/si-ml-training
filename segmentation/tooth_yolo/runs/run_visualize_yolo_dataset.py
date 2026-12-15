from __future__ import annotations

"""
Visualize prepared YOLO-seg dataset labels.

Default values are defined below and can be overridden by CLI flags:

--dataset PATH
    Prepared YOLO dataset folder. It must contain images/<split>,
    labels/<split>, and usually data.yaml.

--split NAME
    Dataset split to visualize, usually train or val.

--out-dir PATH
    Output folder for overlay PNG files. If omitted, the script writes to
    <dataset>/visualized/<split>.

--limit N|all
    Number of images to visualize. Use an integer such as 50, 0 to save none,
    or all to process the whole split.

--alpha FLOAT
    Polygon fill opacity from 0.0 to 1.0.

--line-width N
    Polygon contour line width in pixels.

--show-labels / --no-show-labels
    Draw class names from data.yaml near polygons, or hide text labels.
"""

import argparse
from typing import Any


DEFAULT_DATASET = "tooth_yolo/yolo_dataset"
DEFAULT_SPLIT = "train"
DEFAULT_OUT_DIR: str | None = None
DEFAULT_LIMIT: int | None = 50
DEFAULT_ALPHA = 0.35
DEFAULT_LINE_WIDTH = 2
DEFAULT_SHOW_LABELS = True


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Draw YOLO-seg GT polygon overlays for a prepared tooth dataset.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--dataset", default=DEFAULT_DATASET, help=f"YOLO dataset folder. Default: {DEFAULT_DATASET}")
    parser.add_argument("--split", default=DEFAULT_SPLIT, help=f"Split name, usually train or val. Default: {DEFAULT_SPLIT}")
    parser.add_argument(
        "--out-dir",
        default=DEFAULT_OUT_DIR,
        help="Output folder. Default: <dataset>/visualized/<split>",
    )
    parser.add_argument(
        "--limit",
        default=str(DEFAULT_LIMIT) if DEFAULT_LIMIT is not None else "all",
        help="Number of images to visualize, 0 for none, or all. Default: 50",
    )
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA, help=f"Mask opacity 0..1. Default: {DEFAULT_ALPHA}")
    parser.add_argument(
        "--line-width",
        type=int,
        default=DEFAULT_LINE_WIDTH,
        help=f"Contour line width in pixels. Default: {DEFAULT_LINE_WIDTH}",
    )
    parser.add_argument(
        "--show-labels",
        dest="show_labels",
        action="store_true",
        default=DEFAULT_SHOW_LABELS,
        help="Draw class labels. Enabled by default.",
    )
    parser.add_argument(
        "--no-show-labels",
        dest="show_labels",
        action="store_false",
        help="Do not draw class labels.",
    )
    args = parser.parse_args()

    from tooth_yolo.visualize_dataset import visualize_yolo_dataset

    summary = visualize_yolo_dataset(
        dataset=args.dataset,
        split=args.split,
        out_dir=args.out_dir,
        limit=parse_limit(args.limit),
        alpha=args.alpha,
        line_width=args.line_width,
        show_labels=args.show_labels,
    )
    print(
        "Visualization complete: "
        f"saved={summary['saved']}, "
        f"images_found={summary['images_found']}, "
        f"split={summary['split']}"
    )
    print(f"Output: {summary['out_dir']}")
    if summary["missing_labels"]:
        print(f"Images without label files: {len(summary['missing_labels'])}")
    return 0


def parse_limit(value: Any) -> int | None:
    if value is None:
        return DEFAULT_LIMIT
    text = str(value).strip().lower()
    if text in {"all", "none", "null"}:
        return None
    limit = int(text)
    if limit < 0:
        raise ValueError("--limit must be 0, a positive integer, or all")
    return limit


if __name__ == "__main__":
    raise SystemExit(main())

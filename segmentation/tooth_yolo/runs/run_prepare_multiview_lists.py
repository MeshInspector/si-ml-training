from __future__ import annotations

import argparse
import json

from tooth_yolo.multiview_lists import prepare_multiview_lists


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build patient-stable Stage I multiview train/validation lists."
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    result = prepare_multiview_lists(args.config, overwrite=args.overwrite)
    print(
        json.dumps(
            {
                "output_dir": result["output_dir"],
                "manifest_path": result["manifest_path"],
                "counts": result["counts"],
                "lists": result["lists"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

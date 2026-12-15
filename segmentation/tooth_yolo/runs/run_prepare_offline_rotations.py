from __future__ import annotations

import argparse
import json

from tooth_yolo.offline_rotations import (
    prepare_offline_rotation_dataset,
    verify_offline_rotation_dataset,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Create or verify deterministic Stage I offline-rotation datasets."
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--verify-mode", choices=("fast", "full"), default="full")
    args = parser.parse_args()
    if args.verify_only:
        result = verify_offline_rotation_dataset(args.config, mode=args.verify_mode)
    else:
        result = prepare_offline_rotation_dataset(args.config, overwrite=args.overwrite)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

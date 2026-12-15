from __future__ import annotations

import argparse
import json

from tooth_yolo.corrected_secondary import prepare_corrected_secondary_master


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Preflight or prepare the corrected Secondary neutral YOLO master."
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--preflight-only", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--overwrite", action="store_true")
    mode.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    result = prepare_corrected_secondary_master(
        args.config,
        overwrite=args.overwrite,
        resume=args.resume,
        preflight_only=args.preflight_only,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

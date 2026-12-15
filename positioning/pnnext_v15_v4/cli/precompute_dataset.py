from __future__ import annotations

import argparse
import json
import random
from datetime import datetime
from pathlib import Path

import torch

if __package__ is None or __package__ == "":
    import sys

    # Allow direct execution:
    # `python pnnext_v15_v4/cli/precompute_dataset.py`
    workspace_root = Path(__file__).resolve().parents[2]
    if str(workspace_root) not in sys.path:
        sys.path.insert(0, str(workspace_root))

    from pnnext_v15_v4.engine.config import ModuleConfig
    from pnnext_v15_v4.data.datasets import (
        ParsedRevisionDataset,
        DIRECTION_SAMPLE_SCHEMA_VERSION,
        build_direction_hash_payload,
        compute_preprocess_hash,
        discover_case_records,
    )
    from pnnext_v15_v4.data.preprocessing import PreprocessConfig
else:
    from ..engine.config import ModuleConfig
    from ..data.datasets import (
        ParsedRevisionDataset,
        DIRECTION_SAMPLE_SCHEMA_VERSION,
        build_direction_hash_payload,
        compute_preprocess_hash,
        discover_case_records,
    )
    from ..data.preprocessing import PreprocessConfig


def _default_config_path() -> Path:
    """Resolve default YAML path: `config/default_precompute.yaml`."""
    return Path(__file__).resolve().parent.parent / "config" / "default_precompute.yaml"


def _now_str() -> str:
    """Local timestamp string for metadata."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _resolve_preprocess_cfg(cfg: ModuleConfig) -> PreprocessConfig:
    """
    Build preprocessing config with explicit `tooth_ids_order`.

    Why this helper exists:
    - offline precompute must freeze exact preprocessing semantics into saved
      artifacts and hash metadata;
    - `tooth_ids_order=None` is ambiguous because raw preprocessing and dataset
      loading resolve defaults differently.

    Args:
        cfg: Parsed top-level module configuration.

    Returns:
        `PreprocessConfig` with a concrete `tooth_ids_order` list.
    """
    if cfg.preprocessing.tooth_ids_order is None:
        tooth_ids_order = list(range(1, cfg.preprocessing.num_teeth + 1))
    else:
        tooth_ids_order = list(cfg.preprocessing.tooth_ids_order)
    preprocess_kwargs = dict(cfg.preprocessing_kwargs())
    preprocess_kwargs["tooth_ids_order"] = tooth_ids_order
    return PreprocessConfig(**preprocess_kwargs)


def main() -> None:
    """
    Offline precompute entrypoint.

    Converts raw Reference inputs (`xyz_obs` + selected `revision*.json`) into
    cached `.pt` samples to speed up train/inference data loading.

    Output structure per sample:
    - `sample`: model-ready tensor dictionary
    - `meta`: source paths, timestamp, preprocess hash and preprocess config
    """
    parser = argparse.ArgumentParser(description="PNPP offline precompute")
    parser.add_argument(
        "--config",
        type=str,
        default=str(_default_config_path()),
        help="Path to YAML config",
    )
    args = parser.parse_args()

    cfg = ModuleConfig.from_yaml(args.config)
    torch.manual_seed(cfg.runtime.seed)
    random.seed(cfg.runtime.seed)

    module_dir = Path(__file__).resolve().parent.parent
    data_root = Path(cfg.dataset.data_root)
    if not data_root.is_absolute():
        data_root = (module_dir / data_root).resolve()

    output_root = Path(cfg.precompute.output_root)
    if not output_root.is_absolute():
        output_root = (module_dir / output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    if cfg.precompute.file_ext != "pt":
        raise ValueError("Only precompute.file_ext='pt' is currently supported")

    records = discover_case_records(
        data_root=data_root,
        xyz_dir_name=cfg.dataset.xyz_dir_name,
        xyz_location_mode=cfg.dataset.xyz_location_mode,
        revisions_dir_name=cfg.dataset.revisions_dir_name,
        revision_location_mode=cfg.dataset.revision_location_mode,
        revision_filename=cfg.dataset.revision_filename,
        use_tooth_directions=cfg.dataset.use_tooth_directions,
        tooth_directions_dir_name=cfg.dataset.tooth_directions_dir_name,
        tooth_directions_location_mode=cfg.dataset.tooth_directions_location_mode,
        tooth_directions_filename=cfg.dataset.tooth_directions_filename,
        tooth_directions_required=cfg.dataset.tooth_directions_required,
        recursive_case_search=cfg.dataset.recursive_case_search,
        case_ids=cfg.dataset.case_ids,
        max_cases=cfg.dataset.max_cases,
    )
    if len(records) == 0:
        raise RuntimeError(
            "No valid raw cases found for precompute. "
            f"data_root={data_root}, revision={cfg.dataset.revision_filename}"
        )

    preprocess_cfg = _resolve_preprocess_cfg(cfg)
    if not preprocess_cfg.center_each_tooth:
        raise ValueError(
            "Delta-center translation mode in v3 requires preprocessing.center_each_tooth=true. "
            "Set center_each_tooth=true in config."
        )
    direction_hash_payload = build_direction_hash_payload(cfg)
    preprocess_hash = compute_preprocess_hash(
        preprocess_cfg,
        direction_hash_payload=direction_hash_payload,
    )
    ds = ParsedRevisionDataset(
        records=records,
        preprocess_cfg=preprocess_cfg,
        use_tooth_directions=cfg.dataset.use_tooth_directions,
        direction_log_mode=cfg.dataset.direction_log_mode,
        tooth_directions_required=cfg.dataset.tooth_directions_required,
        tooth_key_aliases=cfg.dataset.tooth_direction_tooth_key_aliases,
        occlusal_key_aliases=cfg.dataset.tooth_direction_occlusal_key_aliases,
        buccal_key_aliases=cfg.dataset.tooth_direction_buccal_key_aliases,
    )

    print("[precompute] mode=raw_to_precomputed")
    print(f"[precompute] data_root={data_root}")
    print(f"[precompute] output_root={output_root}")
    print(f"[precompute] revision={cfg.dataset.revision_filename}")
    print(f"[precompute] cases={len(records)}")
    print(f"[precompute] preprocess_hash={preprocess_hash}")

    written = 0
    skipped = 0
    failed = 0

    for idx, rec in enumerate(records, start=1):
        out_case_dir = output_root / rec.case_id
        out_case_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_case_dir / f"{Path(rec.revision_path.name).stem}.pt"

        if out_path.exists() and not cfg.precompute.overwrite:
            skipped += 1
            if idx % 50 == 0 or idx == len(records):
                print(
                    f"[precompute] progress {idx}/{len(records)} written={written} skipped={skipped} failed={failed}"
                )
            continue

        try:
            sample = dict(ds[idx - 1])
            if not cfg.precompute.save_targets:
                sample.pop("target_q", None)
                sample.pop("target_t", None)
                sample.pop("target_tooth_mask", None)

            payload = {
                "sample": sample,
                "meta": {
                    "created_at": _now_str(),
                    "case_id": rec.case_id,
                    "revision_name": rec.revision_path.name,
                    "source_xyz_dir": str(rec.xyz_dir),
                    "source_revision_path": str(rec.revision_path),
                    "preprocess_hash": preprocess_hash,
                    "preprocess_config": dict(preprocess_cfg.__dict__),
                    "sample_schema_version": (
                        DIRECTION_SAMPLE_SCHEMA_VERSION
                        if cfg.dataset.use_tooth_directions
                        else ""
                    ),
                    "direction_meta": direction_hash_payload,
                    "missing_revision_target_policy": str(
                        cfg.dataset.missing_revision_target_policy
                    ),
                },
            }
            torch.save(payload, out_path)
            written += 1
        except Exception as exc:
            failed += 1
            print(f"[precompute][error] case={rec.case_id} error={exc!r}")

        if idx % 50 == 0 or idx == len(records):
            print(
                f"[precompute] progress {idx}/{len(records)} written={written} skipped={skipped} failed={failed}"
            )

    if cfg.precompute.write_index:
        index_records = []
        for rec in records:
            sample_path = (
                output_root / rec.case_id / f"{Path(rec.revision_path.name).stem}.pt"
            )
            if not sample_path.exists():
                continue
            index_records.append(
                {
                    "case_id": rec.case_id,
                    "revision_name": rec.revision_path.name,
                    "sample_relpath": sample_path.relative_to(output_root).as_posix(),
                }
            )
        index_payload = {
            "created_at": _now_str(),
            "data_root": str(data_root),
            "output_root": str(output_root),
            "revision_filename": cfg.dataset.revision_filename,
            "preprocess_hash": preprocess_hash,
            "preprocess_config": dict(preprocess_cfg.__dict__),
            "sample_schema_version": (
                DIRECTION_SAMPLE_SCHEMA_VERSION
                if cfg.dataset.use_tooth_directions
                else ""
            ),
            "direction_meta": direction_hash_payload,
            "missing_revision_target_policy": str(
                cfg.dataset.missing_revision_target_policy
            ),
            "records": index_records,
        }
        index_path = output_root / "index.json"
        index_path.write_text(json.dumps(index_payload, indent=2), encoding="utf-8")
        print(f"[precompute] index={index_path}")

    print(f"[precompute] done written={written} skipped={skipped} failed={failed}")


if __name__ == "__main__":
    main()


from __future__ import annotations

import argparse
import json
import math
import random
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

if __package__ is None or __package__ == "":
    import sys

    workspace_root = Path(__file__).resolve().parents[2]
    if str(workspace_root) not in sys.path:
        sys.path.insert(0, str(workspace_root))

    from pnnext_v15_v4.data.datasets import (
        ParsedRevisionDataset,
        _extract_int_token,
        _resolve_preprocess_cfg,
        discover_case_records,
    )
    from pnnext_v15_v4.data.revision_export import (
        build_revision_payload_from_quaternions,
        save_revision_payload,
    )
    from pnnext_v15_v4.engine.config import ModuleConfig
else:
    from ..data.datasets import (
        ParsedRevisionDataset,
        _extract_int_token,
        _resolve_preprocess_cfg,
        discover_case_records,
    )
    from ..data.revision_export import (
        build_revision_payload_from_quaternions,
        save_revision_payload,
    )
    from ..engine.config import ModuleConfig


def _read_split(path: Path) -> dict[str, list[str]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"Split must be a JSON object: {path}")
    out: dict[str, list[str]] = {}
    for key in ("train", "val", "test"):
        values = payload.get(key, payload.get(f"{key}_case_ids", []))
        if values is None:
            values = []
        if not isinstance(values, list):
            raise ValueError(f"Split field {key} must be a list in {path}")
        out[key] = [str(v) for v in values]
    if not out["train"]:
        values = payload.get("train_case_ids", [])
        out["train"] = [str(v) for v in values]
    if not out["val"]:
        values = payload.get("val_case_ids", [])
        out["val"] = [str(v) for v in values]
    if not out["test"]:
        values = payload.get("test_case_ids", [])
        out["test"] = [str(v) for v in values]
    return out


def _write_split(path: Path, split: Mapping[str, Sequence[str]]) -> None:
    payload = {
        "train_case_ids": list(split.get("train", [])),
        "val_case_ids": list(split.get("val", [])),
        "test_case_ids": list(split.get("test", [])),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _limit_split_cases(
    split: Mapping[str, Sequence[str]], max_cases: int | None
) -> dict[str, list[str]]:
    """Limit split ids before discovery/copy; useful for safe materializer smoke runs."""
    out = {
        "train": list(split.get("train", [])),
        "val": list(split.get("val", [])),
        "test": list(split.get("test", [])),
    }
    if max_cases is None:
        return out
    remaining = max(0, int(max_cases))
    limited: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for key in ("train", "val", "test"):
        if remaining <= 0:
            break
        vals = out[key]
        take = min(remaining, len(vals))
        limited[key] = vals[:take]
        remaining -= take
    return limited


def _copy_original_cases(
    *,
    src_root: Path,
    dst_root: Path,
    case_ids: Sequence[str],
    overwrite: bool,
) -> None:
    for case_id in case_ids:
        src = src_root / case_id
        dst = dst_root / case_id
        if not src.exists():
            raise FileNotFoundError(f"Original case not found: {src}")
        if dst.exists():
            if not overwrite:
                continue
            shutil.rmtree(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, dst)


def _write_xyz(path: Path, points: torch.Tensor) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pts = points.detach().cpu().to(dtype=torch.float32)
    with path.open("w", encoding="utf-8") as f:
        for row in pts.tolist():
            f.write(f"{float(row[0]):.8f} {float(row[1]):.8f} {float(row[2]):.8f}\n")


def _write_bases_json(path: Path, item: Mapping[str, Any]) -> None:
    labels = item["tooth_label_ids"].detach().cpu().long()
    mask = item["tooth_mask"].detach().cpu().bool()
    occ = item.get("occlusal_dirs", None)
    buc = item.get("buccal_dirs", None)
    if not torch.is_tensor(occ):
        occ = torch.zeros((int(labels.numel()), 3), dtype=torch.float32)
    if not torch.is_tensor(buc):
        buc = torch.zeros((int(labels.numel()), 3), dtype=torch.float32)
    occ = occ.detach().cpu().to(dtype=torch.float32)
    buc = buc.detach().cpu().to(dtype=torch.float32)
    payload: dict[str, Any] = {}
    for slot in range(int(labels.numel())):
        if not bool(mask[slot]):
            continue
        tooth_id = int(labels[slot])
        key = f"{tooth_id:02d}" if tooth_id < 100 else str(tooth_id)
        payload[key] = {
            "tooth_id": tooth_id,
            "occlusal": [float(v) for v in occ[slot].tolist()],
            "buccal": [float(v) for v in buc[slot].tolist()],
        }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _source_xyz_filenames_by_tooth_id(xyz_dir: Path) -> dict[int, str]:
    """Map tooth id to original xyz filename using the loader's permissive parser."""
    out: dict[int, str] = {}
    if not xyz_dir.exists():
        return out
    for xyz_path in sorted(xyz_dir.glob("*.xyz")):
        tooth_id = _extract_int_token(xyz_path.stem)
        if tooth_id is None or int(tooth_id) in out:
            continue
        out[int(tooth_id)] = xyz_path.name
    return out


def _layout_file_path(
    *,
    case_dir: Path,
    location_mode: str,
    subdir_name: str,
    filename: str,
) -> Path:
    mode = str(location_mode).strip().lower()
    if mode == "case_root":
        return case_dir / filename
    if mode in {"subdir", "auto"}:
        return case_dir / subdir_name / filename
    raise ValueError(
        "location_mode must be one of subdir|case_root|auto, "
        f"got {location_mode!r}"
    )


def _xyz_output_dir(*, case_dir: Path, location_mode: str, xyz_dir_name: str) -> Path:
    mode = str(location_mode).strip().lower()
    if mode == "case_root":
        return case_dir
    if mode in {"subdir", "auto"}:
        return case_dir / xyz_dir_name
    raise ValueError(
        "xyz_location_mode must be one of subdir|case_root|auto, "
        f"got {location_mode!r}"
    )


def _write_augmented_case(
    *,
    dst_case_dir: Path,
    item: Mapping[str, Any],
    xyz_location_mode: str,
    xyz_dir_name: str,
    revision_location_mode: str,
    revisions_dir_name: str,
    revision_filename: str,
    directions_location_mode: str,
    directions_dir_name: str,
    directions_filename: str,
    source_xyz_filenames: Mapping[int, str] | None = None,
) -> None:
    scale = item["normalization_scale_xyz"].view(1, 3).to(dtype=torch.float32)
    shift = item["normalization_shift"].view(1, 3).to(dtype=torch.float32)
    centers = item["centers"].to(dtype=torch.float32)
    local = item["sampled_centered_pcds"].to(dtype=torch.float32)
    labels = item["tooth_label_ids"].detach().cpu().long()
    tooth_mask = item["tooth_mask"].detach().cpu().bool()
    centers_world = centers * scale + shift
    points_world = centers_world.view(-1, 1, 3) + local * scale.view(1, 1, 3)

    xyz_dir = _xyz_output_dir(
        case_dir=dst_case_dir,
        location_mode=xyz_location_mode,
        xyz_dir_name=xyz_dir_name,
    )
    if xyz_dir.exists():
        shutil.rmtree(xyz_dir)
    for slot in range(int(labels.numel())):
        if not bool(tooth_mask[slot]):
            continue
        tooth_id = int(labels[slot])
        xyz_name = (
            str(source_xyz_filenames.get(tooth_id))
            if source_xyz_filenames is not None and tooth_id in source_xyz_filenames
            else f"Crown_{tooth_id:02d}.xyz"
        )
        _write_xyz(xyz_dir / xyz_name, points_world[slot])

    final_centers_world = (centers + item["target_t"]) * scale + shift
    revision_payload = build_revision_payload_from_quaternions(
        rotations_wxyz=item["target_q"].to(dtype=torch.float32),
        final_centers_world=final_centers_world.to(dtype=torch.float32),
        input_centers=centers.to(dtype=torch.float32),
        normalization_scale_xyz=item["normalization_scale_xyz"].to(dtype=torch.float32),
        normalization_shift=item["normalization_shift"].to(dtype=torch.float32),
        tooth_mask=tooth_mask,
        tooth_label_ids=labels,
    )
    revision_path = _layout_file_path(
        case_dir=dst_case_dir,
        location_mode=revision_location_mode,
        subdir_name=revisions_dir_name,
        filename=revision_filename,
    )
    directions_path = _layout_file_path(
        case_dir=dst_case_dir,
        location_mode=directions_location_mode,
        subdir_name=directions_dir_name,
        filename=directions_filename,
    )
    save_revision_payload(revision_path, revision_payload)
    _write_bases_json(directions_path, item)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Materialize v10 constrained target-pose augmented cases."
    )
    parser.add_argument("--config", default="pnnext_v15_v4/config/default_train.yaml")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--case-split", default=None)
    parser.add_argument("--xyz-location-mode", default=None)
    parser.add_argument("--xyz-dir-name", default=None)
    parser.add_argument("--revision-location-mode", default=None)
    parser.add_argument("--revisions-dir-name", default=None)
    parser.add_argument("--revision-filename", default=None)
    parser.add_argument("--tooth-directions-location-mode", default=None)
    parser.add_argument("--tooth-directions-dir-name", default=None)
    parser.add_argument("--tooth-directions-filename", default=None)
    parser.add_argument("--ratio", type=float, default=0.5)
    parser.add_argument("--constraint-mode", default="arch_gap_collision_light")
    parser.add_argument("--arch-reference-mode", default=None)
    parser.add_argument("--trans-sigma-mm", type=float, default=1.5)
    parser.add_argument("--rot-deg", type=float, default=20.0)
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    random.seed(int(args.seed))
    torch.manual_seed(int(args.seed))
    cfg = ModuleConfig.from_yaml(args.config)
    dataset_overrides: dict[str, Any] = {}
    for arg_name, field_name in (
        ("xyz_location_mode", "xyz_location_mode"),
        ("xyz_dir_name", "xyz_dir_name"),
        ("revision_location_mode", "revision_location_mode"),
        ("revisions_dir_name", "revisions_dir_name"),
        ("revision_filename", "revision_filename"),
        ("tooth_directions_location_mode", "tooth_directions_location_mode"),
        ("tooth_directions_dir_name", "tooth_directions_dir_name"),
        ("tooth_directions_filename", "tooth_directions_filename"),
    ):
        value = getattr(args, arg_name)
        if value is not None:
            dataset_overrides[field_name] = value
    if dataset_overrides:
        cfg = replace(cfg, dataset=replace(cfg.dataset, **dataset_overrides))
    preprocess_cfg = _resolve_preprocess_cfg(cfg)
    data_root = Path(args.data_root).resolve()
    output_root = Path(args.output_root).resolve()
    if output_root == data_root:
        raise ValueError("--output-root must be different from --data-root")
    if output_root.exists() and args.overwrite:
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    case_split_path = Path(args.case_split).resolve() if args.case_split else None

    if case_split_path is not None:
        split = _limit_split_cases(_read_split(case_split_path), args.max_cases)
        split_case_ids = list(dict.fromkeys(split["train"] + split["val"] + split["test"]))
        discover_case_ids = (
            split_case_ids
            if cfg.dataset.case_ids is None
            else list(dict.fromkeys(list(cfg.dataset.case_ids) + split_case_ids))
        )
        discover_max_cases = None
    else:
        discover_case_ids = cfg.dataset.case_ids
        discover_max_cases = args.max_cases

    records = discover_case_records(
        data_root=data_root,
        xyz_dir_name=cfg.dataset.xyz_dir_name,
        xyz_location_mode=cfg.dataset.xyz_location_mode,
        revisions_dir_name=cfg.dataset.revisions_dir_name,
        revision_location_mode=cfg.dataset.revision_location_mode,
        revision_filename=cfg.dataset.revision_filename,
        use_tooth_directions=cfg.dataset.use_tooth_directions,
        tooth_directions_required=cfg.dataset.tooth_directions_required,
        recursive_case_search=cfg.dataset.recursive_case_search,
        case_ids=discover_case_ids,
        max_cases=discover_max_cases,
        tooth_directions_location_mode=cfg.dataset.tooth_directions_location_mode,
        tooth_directions_dir_name=cfg.dataset.tooth_directions_dir_name,
        tooth_directions_filename=cfg.dataset.tooth_directions_filename,
    )
    record_by_id = {rec.case_id: rec for rec in records}
    if case_split_path is None:
        case_ids = [rec.case_id for rec in records]
        split = {"train": case_ids, "val": [], "test": []}
    all_original_ids = list(dict.fromkeys(split["train"] + split["val"] + split["test"]))
    _copy_original_cases(
        src_root=data_root,
        dst_root=output_root,
        case_ids=all_original_ids,
        overwrite=bool(args.overwrite),
    )

    train_records = [record_by_id[cid] for cid in split["train"] if cid in record_by_id]
    if not train_records:
        raise RuntimeError("No train records found to augment.")
    n_aug = int(math.ceil(float(len(train_records)) * float(args.ratio)))
    dataset = ParsedRevisionDataset(
        records=train_records,
        preprocess_cfg=preprocess_cfg,
        use_tooth_directions=cfg.dataset.use_tooth_directions,
        tooth_directions_required=cfg.dataset.tooth_directions_required,
        direction_log_mode=cfg.dataset.direction_log_mode,
        tooth_key_aliases=cfg.dataset.tooth_direction_tooth_key_aliases,
        occlusal_key_aliases=cfg.dataset.tooth_direction_occlusal_key_aliases,
        buccal_key_aliases=cfg.dataset.tooth_direction_buccal_key_aliases,
        missing_revision_target_policy=cfg.dataset.missing_revision_target_policy,
        use_target_pose_augmentation=True,
        target_aug_probability=1.0,
        target_aug_rot_deg=float(args.rot_deg),
        target_aug_trans_sigma_mm=float(args.trans_sigma_mm),
        target_aug_collision_filter=cfg.dataset.target_aug_collision_filter,
        target_aug_collision_center_threshold_mm=cfg.dataset.target_aug_collision_center_threshold_mm,
        target_aug_arch_regularize=cfg.dataset.target_aug_arch_regularize,
        target_aug_max_retries=cfg.dataset.target_aug_max_retries,
        target_aug_max_arch_shift_mm=cfg.dataset.target_aug_max_arch_shift_mm,
        target_aug_constraint_mode=str(args.constraint_mode),
        target_aug_arch_reference_mode=(
            str(args.arch_reference_mode)
            if args.arch_reference_mode is not None
            else cfg.dataset.target_aug_arch_reference_mode
        ),
        target_aug_gap_threshold_mm=cfg.dataset.target_aug_gap_threshold_mm,
        target_aug_max_arch_deviation_mm=cfg.dataset.target_aug_max_arch_deviation_mm,
        target_aug_arch_fit_mode=cfg.dataset.target_aug_arch_fit_mode,
        target_aug_repair_iters=cfg.dataset.target_aug_repair_iters,
        target_aug_collision_nn_threshold_mm=cfg.dataset.target_aug_collision_nn_threshold_mm,
        target_aug_collision_max_points_per_tooth=cfg.dataset.target_aug_collision_max_points_per_tooth,
    )

    aug_ids: list[str] = []
    manifest: list[dict[str, Any]] = []
    for aug_i in range(n_aug):
        src_idx = aug_i % len(dataset)
        src_id = train_records[src_idx].case_id
        aug_id = f"{src_id}__aug{aug_i:03d}"
        item = dataset[src_idx]
        source_xyz_filenames = _source_xyz_filenames_by_tooth_id(train_records[src_idx].xyz_dir)
        _write_augmented_case(
            dst_case_dir=output_root / aug_id,
            item=item,
            xyz_location_mode=cfg.dataset.xyz_location_mode,
            xyz_dir_name=cfg.dataset.xyz_dir_name,
            revision_location_mode=cfg.dataset.revision_location_mode,
            revisions_dir_name=cfg.dataset.revisions_dir_name,
            revision_filename=cfg.dataset.revision_filename,
            directions_location_mode=cfg.dataset.tooth_directions_location_mode,
            directions_dir_name=cfg.dataset.tooth_directions_dir_name,
            directions_filename=cfg.dataset.tooth_directions_filename,
            source_xyz_filenames=source_xyz_filenames,
        )
        aug_ids.append(aug_id)
        manifest.append(
            {
                "case_id": aug_id,
                "source_case_id": src_id,
                "source_xyz_filename_count": int(len(source_xyz_filenames)),
                "constraint_mode": str(args.constraint_mode),
                "arch_reference_mode": (
                    str(args.arch_reference_mode)
                    if args.arch_reference_mode is not None
                    else cfg.dataset.target_aug_arch_reference_mode
                ),
                "target_aug_succeeded": int(item.get("target_aug_succeeded", 0)),
                "target_aug_fallback_to_original": int(item.get("target_aug_fallback_to_original", 0)),
                "target_aug_failed_collision": int(item.get("target_aug_failed_collision", 0)),
                "target_aug_gap_repaired_count": int(item.get("target_aug_gap_repaired_count", 0)),
                "target_aug_collision_repaired_count": int(item.get("target_aug_collision_repaired_count", 0)),
            }
        )

    out_split = {
        "train": list(split["train"]) + aug_ids,
        "val": list(split["val"]),
        "test": list(split["test"]),
    }
    _write_split(output_root / "training_case_split.json", out_split)
    (output_root / "augmentation_manifest.json").write_text(
        json.dumps(
            {
                "source_data_root": str(data_root),
                "case_split_path": str(case_split_path) if case_split_path is not None else None,
                "seed": int(args.seed),
                "layout_overrides": dataset_overrides,
                "xyz_location_mode": cfg.dataset.xyz_location_mode,
                "xyz_dir_name": cfg.dataset.xyz_dir_name,
                "revision_location_mode": cfg.dataset.revision_location_mode,
                "revisions_dir_name": cfg.dataset.revisions_dir_name,
                "revision_filename": cfg.dataset.revision_filename,
                "tooth_directions_location_mode": cfg.dataset.tooth_directions_location_mode,
                "tooth_directions_dir_name": cfg.dataset.tooth_directions_dir_name,
                "tooth_directions_filename": cfg.dataset.tooth_directions_filename,
                "ratio": float(args.ratio),
                "constraint_mode": str(args.constraint_mode),
                "arch_reference_mode": (
                    str(args.arch_reference_mode)
                    if args.arch_reference_mode is not None
                    else cfg.dataset.target_aug_arch_reference_mode
                ),
                "trans_sigma_mm": float(args.trans_sigma_mm),
                "rot_deg": float(args.rot_deg),
                "num_augmented": len(aug_ids),
                "cases": manifest,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"[materialize] output={output_root}")
    print(f"[materialize] augmented={len(aug_ids)} split={output_root / 'training_case_split.json'}")


if __name__ == "__main__":
    main()

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import yaml
from PIL import Image

from .annotations import (
    BACKGROUND_RGB,
    CaseView,
    PrepareLogger,
    build_fdi_to_class,
    load_legend,
    normalize_class_names,
    write_split,
)


BASE_VIEW = (0, 0)
SECONDARY_ALL_31 = frozenset(
    {BASE_VIEW, *((phi, theta) for phi in (7, 14, 21) for theta in range(0, 360, 36))}
)
SECONDARY_TRAIN_11 = frozenset(
    {BASE_VIEW, *((14, theta) for theta in range(0, 360, 36))}
)
SECONDARY_VAL_7 = frozenset(
    {BASE_VIEW, *((14, theta) for theta in (0, 72, 108, 180, 252, 288))}
)
REFERENCE_ALL_19 = frozenset(
    {BASE_VIEW, *((phi, theta) for phi in (5, 10, 15) for theta in (0, 60, 120, 180, 240, 300))}
)
REFERENCE_VAL_7 = frozenset(
    {BASE_VIEW, *((15, theta) for theta in (0, 60, 120, 180, 240, 300))}
)


@dataclass(frozen=True)
class LegacyIdentity:
    case_id: str
    case_name: str
    split_group: str
    legacy_split: str


@dataclass(frozen=True)
class PreparedCase:
    case_id: str
    source_case_name: str
    jaw: str
    source_json: str
    views: tuple[CaseView, ...]


@dataclass(frozen=True)
class DatasetRecord:
    domain: str
    patient_id: str
    case_id: str
    case_name: str
    jaw: str
    angle: tuple[int, int]
    image_path: Path
    label_path: Path
    identity_status: str
    legacy_split: str | None
    validation_origin: str | None = None

    @property
    def patient_key(self) -> str:
        return f"{self.domain}:{self.patient_id}"


_PIXEL_PREFLIGHT_COLORS: dict[str, frozenset[tuple[int, int, int]]] | None = None


def prepare_corrected_secondary_master(
    config_or_path: str | Path | dict[str, Any],
    *,
    overwrite: bool | None = None,
    resume: bool | None = None,
    preflight_only: bool = False,
) -> dict[str, Any]:
    config, config_path = _load_config(config_or_path)
    source_cfg = _mapping(config, "source")
    prepare_cfg = _mapping(config, "prepare")
    output = Path(_required(config, "output_dir")).resolve()
    cases_root = Path(_required(source_cfg, "cases_root")).resolve()
    legacy_root = Path(_required(source_cfg, "legacy_metadata_root")).resolve()
    do_overwrite = bool(config.get("overwrite", False) if overwrite is None else overwrite)
    do_resume = bool(prepare_cfg.get("resume", False) if resume is None else resume)
    if do_overwrite and do_resume:
        raise ValueError("overwrite and resume are mutually exclusive")

    fdi_to_class = build_fdi_to_class(config)
    class_names = normalize_class_names(_mapping(config, "classes")["names"])
    legend = load_legend(_required(source_cfg, "legend_path"), fdi_to_class)
    cases, inventory = _load_and_preflight_cases(cases_root, source_cfg)
    identities, legacy_counts = _load_legacy_identities(legacy_root)
    reconciliation = _reconcile_identities(cases, identities, legacy_counts)

    if bool(prepare_cfg.get("verify_pixels", True)):
        _pixel_preflight(
            [view for case in cases for view in case.views],
            legend,
            workers=int(prepare_cfg.get("preflight_workers", prepare_cfg.get("workers", 1))),
        )

    preflight = {
        "schema_version": 1,
        "config_path": str(config_path) if config_path else None,
        "cases_root": str(cases_root),
        "counts": {
            "json_files": len(cases),
            "jaw_cases": len(cases),
            "views": sum(len(case.views) for case in cases),
            "hm_files": inventory["physical_hm_files"],
            "gt_files": inventory["physical_gt_files"],
            **reconciliation["counts"],
        },
        "source_inventory_sha256": inventory["sha256"],
        "expected_angles": _angles_payload(_expected_angles(source_cfg)),
        "pixel_preflight": bool(prepare_cfg.get("verify_pixels", True)),
    }
    if preflight_only:
        return preflight

    staging = output.with_name(f"{output.name}.staging")
    _prepare_staging(output, staging, overwrite=do_overwrite, resume=do_resume)
    logger = PrepareLogger(staging / "prepare_log.txt")
    try:
        logger.log("Corrected Secondary neutral-master prepare started.", console=True)
        logger.log(f"source: {cases_root}", console=True)
        logger.log(f"staging: {staging}", console=True)
        logger.log(json.dumps(preflight["counts"], sort_keys=True), console=True)
        stats = write_split(
            [view for case in cases for view in case.views],
            split="all",
            out_dir=staging,
            legend=legend,
            fdi_to_class=fdi_to_class,
            input_config=config.get("input", {}),
            mask_config=config.get("mask_to_polygon", {}),
            logger=logger,
            resume=do_resume,
            write_metadata=False,
            workers=int(prepare_cfg.get("workers", 1)),
        )
        _write_master_metadata(staging, cases, identities)
        all_images = sorted((staging / "images" / "all").glob("*.png"))
        if len(all_images) != preflight["counts"]["views"]:
            raise ValueError(
                f"Prepared image count mismatch: expected {preflight['counts']['views']}, "
                f"got {len(all_images)}"
            )
        _write_path_list(
            staging / "all_images.txt",
            [output / "images" / "all" / path.name for path in all_images],
        )
        (staging / "classes.yaml").write_text(
            yaml.safe_dump({"nc": len(class_names), "names": class_names}, sort_keys=False),
            encoding="utf-8",
        )
        (staging / "identity_manifest.json").write_text(
            json.dumps(_identity_manifest(cases, identities), indent=2), encoding="utf-8"
        )
        (staging / "identity_reconciliation.json").write_text(
            json.dumps(reconciliation, indent=2), encoding="utf-8"
        )
        summary = {
            **preflight,
            "output_dir": str(output),
            "resume": do_resume,
            "written_views": int(stats["written_views"]),
            "reused_views": int(stats["reused_views"]),
            "discarded_fragments_count": int(stats["count"]),
            "discarded_fragments_area_px_total": float(stats["area_px_total"]),
            "discarded_fragments_by_reason": stats["by_reason"],
        }
        (staging / "prepare_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        logger.log("Neutral master prepared successfully.", console=True)
    finally:
        logger.close()

    staging.rename(output)
    return summary


def build_corrected_occlusal_lists(
    config_or_path: str | Path | dict[str, Any], *, overwrite: bool | None = None
) -> dict[str, Any]:
    config, config_path = _load_config(config_or_path)
    source = _mapping(config, "source")
    split_cfg = _mapping(config, "split")
    output = Path(_required(config, "output_dir")).resolve()
    do_overwrite = bool(config.get("overwrite", False) if overwrite is None else overwrite)
    _prepare_output(output, do_overwrite)

    master = Path(_required(source, "secondary_master")).resolve()
    secondary_records = _load_secondary_master_records(master)
    case_records = _records_by_case(secondary_records)
    target_val_jaws = int(split_cfg.get("target_secondary_val_jaws", 457))
    seed = int(split_cfg.get("seed", 42))
    assignments, selected_groups, selection_report = _assign_secondary_split(
        case_records, target_val_jaws=target_val_jaws, seed=seed
    )

    reference_train_list = Path(_required(source, "reference_train_list")).resolve()
    reference_train_anchor = _load_image_list(reference_train_list)
    expected_sha = str(_required(source, "reference_train_sha256")).lower()
    actual_sha = _sha256_file(reference_train_list)
    if actual_sha != expected_sha:
        raise ValueError(
            f"Reference train SHA256 mismatch: expected {expected_sha}, got {actual_sha}"
        )
    _validate_reference_train(
        reference_train_anchor,
        excluded_dataset=Path(_required(source, "excluded_secondary_dataset")).resolve(),
    )
    expected_star_train = source.get("expected_reference_train_images")
    if expected_star_train is not None and len(reference_train_anchor) != int(
        expected_star_train
    ):
        raise ValueError(
            "Expected "
            f"{expected_star_train} Reference train images, got {len(reference_train_anchor)}"
        )
    (
        reference_train_inventory,
        reference_inventory_list,
        reference_inventory_sha,
    ) = _load_reference_train_inventory(source, reference_train_anchor)
    _validate_reference_train(
        reference_train_inventory,
        excluded_dataset=Path(_required(source, "excluded_secondary_dataset")).resolve(),
    )
    expected_star_inventory = source.get("expected_reference_train_inventory_images")
    if expected_star_inventory is not None and len(reference_train_inventory) != int(
        expected_star_inventory
    ):
        raise ValueError(
            "Expected "
            f"{expected_star_inventory} Reference train inventory images, "
            f"got {len(reference_train_inventory)}"
        )
    reference_train_inventory_angles = {
        _angle_from_name(path.name) for path in reference_train_inventory
    }
    reference_train_angles = _configured_view_angles(
        config,
        domain="reference",
        purpose="train",
        default=reference_train_inventory_angles,
        allowed=reference_train_inventory_angles,
    )
    reference_train = [
        path
        for path in reference_train_inventory
        if _angle_from_name(path.name) in reference_train_angles
    ]
    _validate_image_angle_coverage(
        reference_train, reference_train_angles, "reference_train"
    )

    reference_full = _load_reference_validation_records(
        Path(_required(source, "reference_validation_records")).resolve(),
        Path(_required(source, "reference_val_base_list")).resolve(),
    )
    _validate_record_coverage(reference_full, REFERENCE_ALL_19, "reference_full19")
    reference_val_angles = _configured_view_angles(
        config,
        domain="reference",
        purpose="validation",
        default=REFERENCE_VAL_7,
        allowed=REFERENCE_ALL_19,
    )
    secondary_train_angles = _configured_view_angles(
        config,
        domain="secondary",
        purpose="train",
        default=SECONDARY_TRAIN_11,
        allowed=SECONDARY_ALL_31,
    )
    secondary_val_angles = _configured_view_angles(
        config,
        domain="secondary",
        purpose="validation",
        default=SECONDARY_VAL_7,
        allowed=SECONDARY_ALL_31,
    )
    reference_validation = _select_records(reference_full, reference_val_angles)
    reference_val7 = _select_records(reference_full, REFERENCE_VAL_7)
    reference_base = _select_records(reference_full, {BASE_VIEW})
    expected_star_val = source.get("expected_reference_val_jaws")
    if expected_star_val is not None and len(reference_base) != int(expected_star_val):
        raise ValueError(
            f"Expected {expected_star_val} Reference val jaws, got {len(reference_base)}"
        )

    secondary_train_cases = {case_id for case_id, split in assignments.items() if split == "train"}
    secondary_val_cases = {case_id for case_id, split in assignments.items() if split == "val"}
    mapped_train_cases = {
        case_id
        for case_id in secondary_train_cases
        if case_records[case_id][0].identity_status == "mapped"
    }
    secondary_train = _select_case_records(
        secondary_records, secondary_train_cases, secondary_train_angles
    )
    secondary_mapped_train = _select_case_records(
        secondary_records, mapped_train_cases, secondary_train_angles
    )
    secondary_val31 = _select_case_records(secondary_records, secondary_val_cases, SECONDARY_ALL_31)
    secondary_validation = _select_records(secondary_val31, secondary_val_angles)
    secondary_val7 = _select_records(secondary_val31, SECONDARY_VAL_7)
    secondary_base = _select_records(secondary_val31, {BASE_VIEW})
    legacy_val_cases = {
        case_id
        for case_id in secondary_val_cases
        if case_records[case_id][0].legacy_split == "val"
    }
    secondary_legacy_validation = _select_case_records(
        secondary_records, legacy_val_cases, secondary_val_angles
    )
    secondary_legacy_val7 = _select_case_records(
        secondary_records, legacy_val_cases, SECONDARY_VAL_7
    )
    secondary_legacy_base = _select_case_records(
        secondary_records, legacy_val_cases, {BASE_VIEW}
    )

    _validate_record_coverage(secondary_train, secondary_train_angles, "secondary_train")
    _validate_record_coverage(
        secondary_mapped_train, secondary_train_angles, "secondary_mapped_train"
    )
    _validate_record_coverage(secondary_val31, SECONDARY_ALL_31, "secondary_val31")
    _validate_record_coverage(
        secondary_validation, secondary_val_angles, "secondary_validation"
    )
    _validate_no_patient_leakage(case_records, assignments)

    combined_train_full = [*reference_train, *_record_paths(secondary_train)]
    combined_train_mapped = [*reference_train, *_record_paths(secondary_mapped_train)]
    combined_validation = sorted(
        [*reference_validation, *secondary_validation], key=_record_sort_key
    )
    combined_val7 = sorted([*reference_val7, *secondary_val7], key=_record_sort_key)
    combined_base = sorted([*reference_base, *secondary_base], key=_record_sort_key)
    smoke_images = int((config.get("smoke") or {}).get("validation_images", 14))
    if smoke_images < 1 or smoke_images > len(combined_validation):
        raise ValueError(
            "smoke.validation_images must be in "
            f"[1, {len(combined_validation)}], got {smoke_images}"
        )

    lists_dir = output / "lists"
    data_dir = output / "data"
    lists_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    list_payloads: dict[str, list[Path]] = {
        "train_full": combined_train_full,
        "train_mapped_only": combined_train_mapped,
        "val_combined": _record_paths(combined_validation),
        "val_combined_angle7": _record_paths(combined_val7),
        "val_combined_base": _record_paths(combined_base),
        "val_reference_configured": _record_paths(reference_validation),
        "val_reference_angle7": _record_paths(reference_val7),
        "val_reference_base": _record_paths(reference_base),
        "val_reference_full19": _record_paths(reference_full),
        "val_secondary_configured": _record_paths(secondary_validation),
        "val_secondary_angle7": _record_paths(secondary_val7),
        "val_secondary_base": _record_paths(secondary_base),
        "val_secondary_full31": _record_paths(secondary_val31),
        "val_secondary_legacy_configured": _record_paths(secondary_legacy_validation),
        "val_secondary_legacy_angle7": _record_paths(secondary_legacy_val7),
        "val_secondary_legacy_base": _record_paths(secondary_legacy_base),
        "val_smoke": _record_paths(
            _balanced_smoke_records(
                reference_validation, secondary_validation, smoke_images
            )
        ),
    }
    for angle in sorted(REFERENCE_ALL_19):
        name = f"val_reference_{_angle_slug(angle)}"
        list_payloads[name] = _record_paths(_select_records(reference_full, {angle}))
    for angle in sorted(SECONDARY_ALL_31):
        name = f"val_secondary_{_angle_slug(angle)}"
        list_payloads[name] = _record_paths(_select_records(secondary_val31, {angle}))
    slot_records = _combined_slot_records(reference_val7, secondary_val7)
    for slot, records in slot_records.items():
        list_payloads[f"val_slot_{slot}"] = _record_paths(records)
    list_manifest = {
        name: _write_unique_list(lists_dir / f"{name}.txt", paths)
        for name, paths in list_payloads.items()
    }

    classes = _load_classes(master / "classes.yaml")
    yaml_pairs = {
        "train_full": ("train_full", "val_combined"),
        "train_mapped_only": ("train_mapped_only", "val_combined"),
        "val_combined_angle7": ("train_full", "val_combined_angle7"),
        "val_combined_base": ("train_full", "val_combined_base"),
        "val_reference_configured": ("train_full", "val_reference_configured"),
        "val_reference_base": ("train_full", "val_reference_base"),
        "val_reference_full19": ("train_full", "val_reference_full19"),
        "val_secondary_configured": ("train_full", "val_secondary_configured"),
        "val_secondary_base": ("train_full", "val_secondary_base"),
        "val_secondary_full31": ("train_full", "val_secondary_full31"),
        "val_secondary_legacy_angle7": ("train_full", "val_secondary_legacy_angle7"),
        "val_secondary_legacy_configured": (
            "train_full",
            "val_secondary_legacy_configured",
        ),
        "val_smoke": ("train_full", "val_smoke"),
    }
    for slot in slot_records:
        yaml_pairs[f"val_slot_{slot}"] = ("train_full", f"val_slot_{slot}")
    for name in list_payloads:
        if name.startswith(("val_reference_phi_", "val_secondary_phi_")):
            yaml_pairs[name] = ("train_full", name)
    for name, (train_name, val_name) in yaml_pairs.items():
        _write_data_yaml(
            data_dir / f"{name}.yaml",
            lists_dir / f"{train_name}.txt",
            lists_dir / f"{val_name}.txt",
            classes,
        )

    record_sets = {
        "validation_records_configured": combined_validation,
        "validation_records_angle7": combined_val7,
        "validation_records_reference_full19": reference_full,
        "validation_records_secondary_full31": secondary_val31,
        "validation_records_secondary_legacy_angle7": secondary_legacy_val7,
    }
    record_manifests = {
        name: _write_validation_records(output / f"{name}.jsonl", records)
        for name, records in record_sets.items()
    }

    identity_manifest = json.loads((master / "identity_manifest.json").read_text(encoding="utf-8"))
    missing_old = sum(
        1 for item in identity_manifest.get("legacy_cases", []) if item.get("status") == "missing"
    )
    split_rows = _split_manifest_rows(case_records, assignments)
    split_manifest = {
        "schema_version": 1,
        "seed": seed,
        "target_secondary_val_jaws": target_val_jaws,
        "selected_additional_val_groups": selected_groups,
        "selection_report": selection_report,
        "counts": _split_counts(split_rows),
        "cases": split_rows,
    }
    split_manifest_path = output / "secondary_split_manifest.json"
    split_manifest_text = json.dumps(split_manifest, indent=2) + "\n"
    split_manifest_path.write_text(split_manifest_text, encoding="utf-8")

    manifest = {
        "schema_version": 1,
        "config_path": str(config_path) if config_path else None,
        "secondary_master": str(master),
        "reference_train_list": str(reference_train_list),
        "reference_train_sha256": actual_sha,
        "reference_train_inventory_list": str(reference_inventory_list),
        "reference_train_inventory_sha256": reference_inventory_sha,
        "split": {
            "seed": seed,
            "target_secondary_val_jaws": target_val_jaws,
            "selected_additional_val_groups": selected_groups,
            "selection_report": selection_report,
            "case_assignments": dict(sorted(assignments.items())),
            "manifest_path": str(split_manifest_path.resolve()),
            "manifest_sha256": hashlib.sha256(
                split_manifest_text.encode("utf-8")
            ).hexdigest(),
        },
        "angles": {
            "reference_train": _angles_payload(reference_train_angles),
            "secondary_train": _angles_payload(secondary_train_angles),
            "secondary_validation": _angles_payload(secondary_val_angles),
            "reference_validation": _angles_payload(reference_val_angles),
        },
        "counts": {
            "secondary_jaws": len(case_records),
            "secondary_train_jaws": len(secondary_train_cases),
            "secondary_val_jaws": len(secondary_val_cases),
            "secondary_mapped_train_jaws": len(mapped_train_cases),
            "secondary_legacy_val_jaws": len(legacy_val_cases),
            "secondary_unmapped_jaws": sum(
                records[0].identity_status == "unmapped" for records in case_records.values()
            ),
            "secondary_missing_old_jaws": missing_old,
            "reference_train_inventory_images": len(reference_train_inventory),
            "reference_train_images": len(reference_train),
            "reference_val_jaws": len(reference_base),
            "train_full_images": len(combined_train_full),
            "train_mapped_only_images": len(combined_train_mapped),
            "validation_images": len(combined_validation),
            "validation_angle7_images": len(combined_val7),
        },
        "lists": list_manifest,
        "validation_records": record_manifests,
    }
    _validate_expected_counts(manifest["counts"], config.get("expected_counts", {}))
    manifest_path = output / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {**manifest, "manifest_path": str(manifest_path), "output_dir": str(output)}


def _load_and_preflight_cases(
    cases_root: Path, source_cfg: dict[str, Any]
) -> tuple[list[PreparedCase], dict[str, Any]]:
    if not cases_root.is_dir():
        raise FileNotFoundError(f"Cases root does not exist: {cases_root}")
    pattern = str(source_cfg.get("case_json_pattern", "occlusal_*.json"))
    json_paths = sorted(cases_root.glob(pattern))
    expected_jsons = source_cfg.get("expected_json_files")
    if expected_jsons is not None and len(json_paths) != int(expected_jsons):
        raise ValueError(f"Expected {expected_jsons} case JSON files, got {len(json_paths)}")
    if not json_paths:
        raise ValueError(f"No case JSON files matching {pattern!r} in {cases_root}")

    expected_angles = _expected_angles(source_cfg)
    expected_width = int(source_cfg.get("expected_width", 1024))
    expected_height = int(source_cfg.get("expected_height", 1024))
    seen_case_ids: set[str] = set()
    seen_hm: set[str] = set()
    seen_gt: set[str] = set()
    seen_output_stems: set[str] = set()
    cases: list[PreparedCase] = []
    inventory = hashlib.sha256()

    for json_path in json_paths:
        raw = json_path.read_bytes()
        inventory.update(json_path.name.encode("utf-8"))
        inventory.update(hashlib.sha256(raw).digest())
        payload = json.loads(raw)
        items = payload.get("images") if isinstance(payload, dict) else None
        if not isinstance(items, list) or not items:
            raise ValueError(f"Case JSON must contain a non-empty images list: {json_path}")
        case_ids = {_required_str(item, "case_id", json_path) for item in items}
        jaws = {_required_str(item, "jaw", json_path).lower() for item in items}
        if len(case_ids) != 1 or len(jaws) != 1:
            raise ValueError(f"Expected one case_id and jaw in {json_path}: {case_ids}, {jaws}")
        case_id = next(iter(case_ids))
        jaw = next(iter(jaws))
        if jaw not in {"upper", "lower"}:
            raise ValueError(f"Unsupported jaw in {json_path}: {jaw!r}")
        if case_id in seen_case_ids:
            raise ValueError(f"Duplicate case_id across JSON files: {case_id}")
        seen_case_ids.add(case_id)
        source_names = {
            str(item.get("case_name") or case_id).strip() or case_id for item in items
        }
        if len(source_names) != 1:
            raise ValueError(f"Multiple case_name values in {json_path}: {source_names}")
        source_case_name = next(iter(source_names))
        views: list[CaseView] = []
        angles: set[tuple[int, int]] = set()
        for item in items:
            phi = _integer_angle(item.get("phi"))
            theta = _integer_angle(item.get("theta"))
            angle = (phi, theta)
            if angle in angles:
                raise ValueError(f"Duplicate angle {angle} in {json_path}")
            angles.add(angle)
            width = int(item.get("width"))
            height = int(item.get("height"))
            if (width, height) != (expected_width, expected_height):
                raise ValueError(
                    f"Unexpected JSON dimensions in {json_path}: {(width, height)}"
                )
            hm = _required_str(item, "file_name_hm", json_path)
            gt = _required_str(item, "file_name_gt", json_path)
            if hm in seen_hm or gt in seen_gt:
                raise ValueError(f"Duplicate HM/GT filename: {hm}, {gt}")
            seen_hm.add(hm)
            seen_gt.add(gt)
            output_stem = Path(hm).stem
            if output_stem in seen_output_stems:
                raise ValueError(f"Duplicate output stem: {output_stem}")
            seen_output_stems.add(output_stem)
            hm_path = json_path.parent / hm
            gt_path = json_path.parent / gt
            if not hm_path.is_file() or not gt_path.is_file():
                raise FileNotFoundError(f"Missing HM/GT for {json_path}: {hm_path}, {gt_path}")
            for path in (hm_path, gt_path):
                stat = path.stat()
                inventory.update(path.name.encode("utf-8"))
                inventory.update(str(stat.st_size).encode("ascii"))
            views.append(
                CaseView(
                    case_name=case_id,
                    split_group=case_id,
                    case_id=case_id,
                    jaw=jaw,
                    file_name_hm=hm,
                    file_name_gt=gt,
                    phi=float(phi),
                    theta=float(theta),
                    width=width,
                    height=height,
                    case_dir=json_path.parent,
                    source_json=str(json_path),
                )
            )
        if angles != expected_angles:
            raise ValueError(
                f"Angle grid mismatch in {json_path}: "
                f"missing={sorted(expected_angles - angles)}, extra={sorted(angles - expected_angles)}"
            )
        cases.append(
            PreparedCase(
                case_id=case_id,
                source_case_name=source_case_name,
                jaw=jaw,
                source_json=str(json_path),
                views=tuple(sorted(views, key=lambda view: view.angle_key)),
            )
        )
    physical_hm = {path.name for path in cases_root.rglob("*_hm_*.png")}
    physical_gt = {path.name for path in cases_root.rglob("*_gt_*.png")}
    if physical_hm != seen_hm:
        raise ValueError(
            "HM inventory differs from JSON references: "
            f"unreferenced={sorted(physical_hm - seen_hm)[:10]}, "
            f"missing={sorted(seen_hm - physical_hm)[:10]}"
        )
    if physical_gt != seen_gt:
        raise ValueError(
            "GT inventory differs from JSON references: "
            f"unreferenced={sorted(physical_gt - seen_gt)[:10]}, "
            f"missing={sorted(seen_gt - physical_gt)[:10]}"
        )
    return cases, {
        "sha256": inventory.hexdigest(),
        "physical_hm_files": len(physical_hm),
        "physical_gt_files": len(physical_gt),
    }


def _load_legacy_identities(
    root: Path,
) -> tuple[dict[str, LegacyIdentity], dict[str, Any]]:
    identities: dict[str, LegacyIdentity] = {}
    split_groups: dict[str, set[str]] = {"train": set(), "val": set()}
    split_case_ids: dict[str, set[str]] = {"train": set(), "val": set()}
    for split in ("train", "val"):
        directory = root / split
        if not directory.is_dir():
            raise FileNotFoundError(f"Legacy metadata directory not found: {directory}")
        for path in sorted(directory.glob("*.json")):
            payload = json.loads(path.read_text(encoding="utf-8"))
            case_name = _required_str(payload, "case_name", path)
            split_group = _required_str(payload, "split_group", path)
            case_ids = payload.get("case_ids")
            if not isinstance(case_ids, list) or not case_ids:
                raise ValueError(f"Legacy metadata has no case_ids: {path}")
            split_groups[split].add(split_group)
            for raw_case_id in case_ids:
                case_id = str(raw_case_id).strip()
                identity = LegacyIdentity(case_id, case_name, split_group, split)
                previous = identities.get(case_id)
                if previous is not None and previous != identity:
                    raise ValueError(f"Conflicting legacy identity for {case_id}")
                identities[case_id] = identity
                split_case_ids[split].add(case_id)
    overlap = split_groups["train"] & split_groups["val"]
    if overlap:
        raise ValueError(f"Legacy patient leakage: {sorted(overlap)[:10]}")
    return identities, {
        "case_ids": {split: sorted(values) for split, values in split_case_ids.items()},
        "split_groups": {split: sorted(values) for split, values in split_groups.items()},
    }


def _reconcile_identities(
    cases: list[PreparedCase],
    identities: dict[str, LegacyIdentity],
    legacy_counts: dict[str, Any],
) -> dict[str, Any]:
    new_ids = {case.case_id for case in cases}
    legacy_ids = set(identities)
    matched = sorted(new_ids & legacy_ids)
    unmapped = sorted(new_ids - legacy_ids)
    missing = sorted(legacy_ids - new_ids)
    mapped_train = [case_id for case_id in matched if identities[case_id].legacy_split == "train"]
    mapped_val = [case_id for case_id in matched if identities[case_id].legacy_split == "val"]
    mapped_val_patients = {identities[case_id].split_group for case_id in mapped_val}
    old_val_patients = set(legacy_counts["split_groups"]["val"])
    return {
        "schema_version": 1,
        "counts": {
            "matched_jaws": len(matched),
            "unmapped_jaws": len(unmapped),
            "missing_old_jaws": len(missing),
            "mapped_train_jaws": len(mapped_train),
            "mapped_val_jaws": len(mapped_val),
            "mapped_val_patients": len(mapped_val_patients),
            "fully_missing_val_patients": len(old_val_patients - mapped_val_patients),
        },
        "matched_case_ids": matched,
        "unmapped_case_ids": unmapped,
        "missing_old_case_ids": missing,
        "fully_missing_val_split_groups": sorted(old_val_patients - mapped_val_patients),
    }


def _identity_manifest(
    cases: list[PreparedCase], identities: dict[str, LegacyIdentity]
) -> dict[str, Any]:
    new_ids = {case.case_id for case in cases}
    case_rows = []
    for case in sorted(cases, key=lambda item: item.case_id):
        identity = identities.get(case.case_id)
        mapped = identity is not None
        case_rows.append(
            {
                "case_id": case.case_id,
                "source_case_name": case.source_case_name,
                "jaw": case.jaw,
                "identity_status": "mapped" if mapped else "unmapped",
                "resolved_case_name": identity.case_name if identity else case.case_id,
                "split_group": identity.split_group if identity else f"secondary_unmapped:{case.case_id}",
                "legacy_split": identity.legacy_split if identity else None,
                "split_policy": (
                    f"legacy_{identity.legacy_split}" if identity else "train_only_unmapped"
                ),
            }
        )
    legacy_rows = []
    for case_id, identity in sorted(identities.items()):
        legacy_rows.append(
            {
                "case_id": case_id,
                "case_name": identity.case_name,
                "split_group": identity.split_group,
                "legacy_split": identity.legacy_split,
                "status": "matched" if case_id in new_ids else "missing",
            }
        )
    return {"schema_version": 1, "cases": case_rows, "legacy_cases": legacy_rows}


def _write_master_metadata(
    staging: Path, cases: list[PreparedCase], identities: dict[str, LegacyIdentity]
) -> None:
    directory = staging / "metadata" / "all"
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True)
    for case in sorted(cases, key=lambda item: item.case_id):
        identity = identities.get(case.case_id)
        payload = {
            "case_id": case.case_id,
            "source_case_name": case.source_case_name,
            "resolved_case_name": identity.case_name if identity else case.case_id,
            "split_group": identity.split_group if identity else f"secondary_unmapped:{case.case_id}",
            "legacy_split": identity.legacy_split if identity else None,
            "identity_status": "mapped" if identity else "unmapped",
            "split_policy": f"legacy_{identity.legacy_split}" if identity else "train_only_unmapped",
            "jaw": case.jaw,
            "source_json": case.source_json,
            "views": [
                {
                    "file_name": f"{Path(view.file_name_hm).stem}.png",
                    "label_file_name": f"{Path(view.file_name_hm).stem}.txt",
                    "source_hm": view.file_name_hm,
                    "source_gt": view.file_name_gt,
                    "phi": int(view.phi),
                    "theta": int(view.theta),
                    "width": view.width,
                    "height": view.height,
                }
                for view in case.views
            ],
        }
        (directory / f"{case.case_id}.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )


def _pixel_preflight(
    views: list[CaseView],
    legend: dict[tuple[str, tuple[int, int, int]], int],
    *,
    workers: int,
) -> None:
    if workers < 1:
        raise ValueError("prepare.preflight_workers must be >= 1")
    allowed = {
        jaw: frozenset(color for legend_jaw, color in legend if legend_jaw == jaw)
        for jaw in ("upper", "lower")
    }
    if workers == 1:
        _init_pixel_preflight(allowed)
        for view in views:
            _inspect_source_view(view)
        return
    with ProcessPoolExecutor(
        max_workers=workers, initializer=_init_pixel_preflight, initargs=(allowed,)
    ) as executor:
        for _ in executor.map(_inspect_source_view, views, chunksize=16):
            pass


def _init_pixel_preflight(
    allowed: dict[str, frozenset[tuple[int, int, int]]]
) -> None:
    global _PIXEL_PREFLIGHT_COLORS
    _PIXEL_PREFLIGHT_COLORS = allowed


def _inspect_source_view(view: CaseView) -> None:
    if _PIXEL_PREFLIGHT_COLORS is None:
        raise RuntimeError("Pixel preflight worker is not initialized")
    hm_path = view.case_dir / view.file_name_hm
    gt_path = view.case_dir / view.file_name_gt
    with Image.open(hm_path) as image:
        hm_size = image.size
    with Image.open(gt_path) as image:
        gt_size = image.size
        colors = image.convert("RGB").getcolors(maxcolors=gt_size[0] * gt_size[1] + 1)
    expected = (int(view.width or 0), int(view.height or 0))
    if hm_size != expected or gt_size != expected:
        raise ValueError(
            f"Actual dimensions differ for {view.file_name_hm}: "
            f"expected={expected}, hm={hm_size}, gt={gt_size}"
        )
    if colors is None:
        raise ValueError(f"Could not enumerate GT colors: {gt_path}")
    present = {tuple(int(value) for value in color) for _count, color in colors}
    unknown = sorted(present - _PIXEL_PREFLIGHT_COLORS[view.jaw] - {BACKGROUND_RGB})
    if unknown:
        raise ValueError(
            f"Unknown GT colors for {view.case_id} {view.file_name_gt}: {unknown[:20]}"
        )


def _load_secondary_master_records(master: Path) -> list[DatasetRecord]:
    metadata = master / "metadata" / "all"
    if not metadata.is_dir():
        raise FileNotFoundError(f"Secondary master metadata not found: {metadata}")
    records: list[DatasetRecord] = []
    for path in sorted(metadata.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        case_id = _required_str(payload, "case_id", path)
        case_name = _required_str(payload, "resolved_case_name", path)
        split_group = _required_str(payload, "split_group", path)
        jaw = _required_str(payload, "jaw", path).lower()
        identity_status = _required_str(payload, "identity_status", path)
        legacy_split = payload.get("legacy_split")
        views = payload.get("views")
        if not isinstance(views, list) or not views:
            raise ValueError(f"Master metadata has no views: {path}")
        for view in views:
            image = (master / "images" / "all" / _required_str(view, "file_name", path)).resolve()
            label = (master / "labels" / "all" / _required_str(view, "label_file_name", path)).resolve()
            if not image.is_file() or not label.is_file():
                raise FileNotFoundError(f"Missing master image/label: {image}, {label}")
            records.append(
                DatasetRecord(
                    domain="secondary",
                    patient_id=split_group,
                    case_id=case_id,
                    case_name=case_name,
                    jaw=jaw,
                    angle=(_integer_angle(view.get("phi")), _integer_angle(view.get("theta"))),
                    image_path=image,
                    label_path=label,
                    identity_status=identity_status,
                    legacy_split=str(legacy_split) if legacy_split is not None else None,
                )
            )
    _validate_record_coverage(records, SECONDARY_ALL_31, "secondary_master")
    return records


def _load_reference_validation_records(
    records_path: Path, base_list_path: Path
) -> list[DatasetRecord]:
    base_names = {path.name for path in _load_image_list(base_list_path)}
    records: list[DatasetRecord] = []
    for line in records_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        image = Path(raw["image_path"]).resolve()
        label = Path(raw["label_path"]).resolve()
        if _base_view_name(image.name) not in base_names:
            continue
        if not image.is_file() or not label.is_file():
            raise FileNotFoundError(f"Missing Reference validation image/label: {image}, {label}")
        case_name = str(raw["case_name"])
        patient_id = str(raw.get("patient_id") or raw.get("split_group") or case_name)
        records.append(
            DatasetRecord(
                domain="reference",
                patient_id=patient_id,
                case_id=case_name,
                case_name=case_name,
                jaw=str(raw["jaw"]).lower(),
                angle=(_integer_angle(raw["phi"]), _integer_angle(raw["theta"])),
                image_path=image,
                label_path=label,
                identity_status="legacy",
                legacy_split="val",
                validation_origin="legacy_val",
            )
        )
    if not records:
        raise ValueError("No Reference validation records matched the base list")
    return records


def _assign_secondary_split(
    case_records: dict[str, list[DatasetRecord]], *, target_val_jaws: int, seed: int
) -> tuple[dict[str, str], list[str], dict[str, Any]]:
    mandatory_val = {
        case_id for case_id, rows in case_records.items() if rows[0].legacy_split == "val"
    }
    candidates = {
        case_id for case_id, rows in case_records.items() if rows[0].legacy_split == "train"
    }
    unmapped = {
        case_id for case_id, rows in case_records.items() if rows[0].identity_status == "unmapped"
    }
    if mandatory_val & candidates or mandatory_val & unmapped or candidates & unmapped:
        raise ValueError("Secondary identity categories overlap")
    extra_jaws = target_val_jaws - len(mandatory_val)
    if extra_jaws < 0:
        raise ValueError(
            f"target_secondary_val_jaws={target_val_jaws} is below legacy val {len(mandatory_val)}"
        )

    groups: dict[str, list[str]] = defaultdict(list)
    for case_id in sorted(candidates):
        groups[case_records[case_id][0].patient_id].append(case_id)
    selected_groups, selection_report = _select_stratified_patient_groups(
        groups, case_records, target_jaws=extra_jaws, seed=seed
    )
    promoted = {case_id for group in selected_groups for case_id in groups[group]}
    if len(promoted) != extra_jaws:
        raise RuntimeError(f"Expected {extra_jaws} promoted jaws, got {len(promoted)}")
    assignments = {
        case_id: "val" if case_id in mandatory_val or case_id in promoted else "train"
        for case_id in case_records
    }
    if sum(split == "val" for split in assignments.values()) != target_val_jaws:
        raise RuntimeError("Secondary target validation size was not reached")
    return assignments, sorted(selected_groups), selection_report


def _select_stratified_patient_groups(
    groups: dict[str, list[str]],
    case_records: dict[str, list[DatasetRecord]],
    *,
    target_jaws: int,
    seed: int,
) -> tuple[set[str], dict[str, Any]]:
    by_source: dict[str, list[str]] = defaultdict(list)
    for group in groups:
        by_source[_patient_source(group)].append(group)
    source_jaws = {
        source: sum(len(groups[group]) for group in source_groups)
        for source, source_groups in by_source.items()
    }
    feasible = {
        source: _reachable_sums([len(groups[group]) for group in source_groups], target_jaws)
        for source, source_groups in by_source.items()
    }
    quotas = _feasible_source_quotas(source_jaws, feasible, target_jaws)
    selected: set[str] = set()
    actual_upper: Counter[str] = Counter()
    for source in sorted(by_source):
        quota = quotas[source]
        chosen = _select_source_groups(
            by_source[source], groups, case_records, quota=quota, seed=seed, source=source
        )
        selected.update(chosen)
        actual_upper[source] = sum(
            case_records[case_id][0].jaw == "upper"
            for group in chosen
            for case_id in groups[group]
        )
    if sum(len(groups[group]) for group in selected) != target_jaws:
        raise RuntimeError("Stratified patient selection did not hit the requested jaw total")
    return selected, {
        "method": "feasible_source_quota_then_upper_lower_dp",
        "seed": seed,
        "target_jaws": target_jaws,
        "candidate_jaws_by_source": dict(sorted(source_jaws.items())),
        "selected_jaws_by_source": dict(sorted(quotas.items())),
        "selected_upper_jaws_by_source": dict(sorted(actual_upper.items())),
        "selected_groups": len(selected),
    }


def _feasible_source_quotas(
    source_jaws: dict[str, int], feasible: dict[str, set[int]], target: int
) -> dict[str, int]:
    total = sum(source_jaws.values())
    if target > total:
        raise ValueError(f"Cannot select {target} jaws from {total} candidates")
    ideals = {source: target * count / total for source, count in source_jaws.items()}
    states: dict[int, tuple[float, tuple[int, ...]]] = {0: (0.0, ())}
    sources = sorted(source_jaws)
    for source in sources:
        next_states: dict[int, tuple[float, tuple[int, ...]]] = {}
        for current, (cost, quotas) in states.items():
            for value in sorted(feasible[source]):
                new_total = current + value
                if new_total > target:
                    continue
                candidate = (cost + (value - ideals[source]) ** 2, (*quotas, value))
                previous = next_states.get(new_total)
                if previous is None or candidate < previous:
                    next_states[new_total] = candidate
        states = next_states
    if target not in states:
        raise ValueError(f"Patient groups cannot produce exactly {target} validation jaws")
    return dict(zip(sources, states[target][1], strict=True))


def _select_source_groups(
    source_groups: list[str],
    groups: dict[str, list[str]],
    case_records: dict[str, list[DatasetRecord]],
    *,
    quota: int,
    seed: int,
    source: str,
) -> set[str]:
    if quota == 0:
        return set()
    ranked = sorted(
        source_groups,
        key=lambda group: hashlib.sha256(
            f"{seed}:secondary-val:{source}:{group}".encode("utf-8")
        ).hexdigest(),
    )
    total_upper = sum(
        case_records[case_id][0].jaw == "upper"
        for group in ranked
        for case_id in groups[group]
    )
    total_jaws = sum(len(groups[group]) for group in ranked)
    ideal_upper = quota * total_upper / total_jaws
    states: dict[tuple[int, int], tuple[str, ...]] = {(0, 0): ()}
    for group in ranked:
        jaws = len(groups[group])
        upper = sum(case_records[case_id][0].jaw == "upper" for case_id in groups[group])
        additions: dict[tuple[int, int], tuple[str, ...]] = {}
        for (count, upper_count), selected in list(states.items()):
            key = (count + jaws, upper_count + upper)
            if key[0] > quota or key in states or key in additions:
                continue
            additions[key] = (*selected, group)
        states.update(additions)
    candidates = [
        (abs(upper - ideal_upper), selected)
        for (count, upper), selected in states.items()
        if count == quota
    ]
    if not candidates:
        raise ValueError(f"Source {source} cannot provide exactly {quota} whole-group jaws")
    return set(min(candidates)[1])


def _reachable_sums(sizes: list[int], limit: int) -> set[int]:
    reachable = {0}
    for size in sizes:
        reachable |= {value + size for value in list(reachable) if value + size <= limit}
    return reachable


def _records_by_case(records: list[DatasetRecord]) -> dict[str, list[DatasetRecord]]:
    grouped: dict[str, list[DatasetRecord]] = defaultdict(list)
    for record in records:
        grouped[record.case_id].append(record)
    return dict(grouped)


def _select_case_records(
    records: Iterable[DatasetRecord], case_ids: set[str], angles: Iterable[tuple[int, int]]
) -> list[DatasetRecord]:
    angle_set = set(angles)
    return sorted(
        (record for record in records if record.case_id in case_ids and record.angle in angle_set),
        key=_record_sort_key,
    )


def _select_records(
    records: Iterable[DatasetRecord], angles: Iterable[tuple[int, int]]
) -> list[DatasetRecord]:
    angle_set = set(angles)
    return sorted((record for record in records if record.angle in angle_set), key=_record_sort_key)


def _balanced_smoke_records(
    reference: list[DatasetRecord], secondary: list[DatasetRecord], count: int
) -> list[DatasetRecord]:
    if count < 2:
        raise ValueError("smoke.validation_images must be at least 2 to cover both domains")
    reference_count = min(len(reference), count // 2)
    secondary_count = min(len(secondary), count - reference_count)
    if reference_count + secondary_count < count:
        reference_count = min(len(reference), count - secondary_count)
    if reference_count < 1 or secondary_count < 1 or reference_count + secondary_count != count:
        raise ValueError(f"Cannot build a {count}-image smoke set covering both domains")
    return sorted(
        [*reference[:reference_count], *secondary[:secondary_count]],
        key=_record_sort_key,
    )


def _validate_record_coverage(
    records: Iterable[DatasetRecord], expected: Iterable[tuple[int, int]], label: str
) -> None:
    expected_set = set(expected)
    by_case: dict[tuple[str, str, str], set[tuple[int, int]]] = defaultdict(set)
    for record in records:
        key = (record.domain, record.case_id, record.jaw)
        if record.angle in by_case[key]:
            raise ValueError(f"Duplicate angle in {label}: {key}, {record.angle}")
        by_case[key].add(record.angle)
    if not by_case:
        raise ValueError(f"No records in {label}")
    for key, angles in by_case.items():
        if angles != expected_set:
            raise ValueError(
                f"Incomplete views in {label} for {key}: "
                f"missing={sorted(expected_set - angles)}, extra={sorted(angles - expected_set)}"
            )


def _validate_no_patient_leakage(
    case_records: dict[str, list[DatasetRecord]], assignments: dict[str, str]
) -> None:
    patient_splits: dict[str, set[str]] = defaultdict(set)
    for case_id, split in assignments.items():
        patient_splits[case_records[case_id][0].patient_key].add(split)
    leaked = [patient for patient, splits in patient_splits.items() if len(splits) > 1]
    if leaked:
        raise ValueError(f"Patient leakage between train and val: {sorted(leaked)[:10]}")


def _split_manifest_rows(
    case_records: dict[str, list[DatasetRecord]], assignments: dict[str, str]
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for case_id in sorted(case_records):
        record = case_records[case_id][0]
        split = assignments[case_id]
        if record.identity_status == "unmapped" and split != "train":
            raise ValueError(f"Unmapped Secondary case assigned outside train: {case_id}")
        if record.legacy_split == "val":
            reason = "surviving_legacy_val"
        elif split == "val":
            reason = "patient_group_promoted_from_mapped_train"
        elif record.identity_status == "unmapped":
            reason = "identity_unmapped_train_only"
        else:
            reason = "mapped_train"
        rows.append(
            {
                "case_id": case_id,
                "case_name": record.case_name,
                "patient_id": record.patient_id,
                "patient_key": record.patient_key,
                "jaw": record.jaw,
                "source": _patient_source(record.patient_id),
                "identity_status": record.identity_status,
                "legacy_split": record.legacy_split,
                "split": split,
                "assignment_reason": reason,
            }
        )
    if sum(row["split"] == "train" for row in rows) + sum(
        row["split"] == "val" for row in rows
    ) != len(case_records):
        raise RuntimeError("Secondary split does not cover every jaw case exactly once")
    return rows


def _split_counts(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_split = Counter(str(row["split"]) for row in rows)
    by_split_jaw = Counter((str(row["split"]), str(row["jaw"])) for row in rows)
    by_split_source = Counter((str(row["split"]), str(row["source"])) for row in rows)
    patients_by_split: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        patients_by_split[str(row["split"])].add(str(row["patient_key"]))
    return {
        "jaws": dict(sorted(by_split.items())),
        "patients": {
            split: len(values) for split, values in sorted(patients_by_split.items())
        },
        "jaws_by_split_and_jaw": {
            f"{split}:{jaw}": count
            for (split, jaw), count in sorted(by_split_jaw.items())
        },
        "jaws_by_split_and_source": {
            f"{split}:{source}": count
            for (split, source), count in sorted(by_split_source.items())
        },
    }


def _load_reference_train_inventory(
    source: dict[str, Any], anchor_images: list[Path]
) -> tuple[list[Path], Path, str]:
    raw_inventory = source.get("reference_train_inventory_list")
    if raw_inventory is None:
        anchor_path = Path(_required(source, "reference_train_list")).resolve()
        return anchor_images, anchor_path, _sha256_file(anchor_path)

    inventory_path = Path(raw_inventory).resolve()
    expected_sha = str(_required(source, "reference_train_inventory_sha256")).lower()
    actual_sha = _sha256_file(inventory_path)
    if actual_sha != expected_sha:
        raise ValueError(
            "Reference train inventory SHA256 mismatch: "
            f"expected {expected_sha}, got {actual_sha}"
        )

    candidates = _load_image_list(inventory_path)
    anchor_base_names = {_base_view_name(path.name) for path in anchor_images}
    anchor_angles = {_angle_from_name(path.name) for path in anchor_images}
    _validate_image_angle_coverage(
        anchor_images, anchor_angles, "reference_train_anchor"
    )
    inventory = [
        path for path in candidates if _base_view_name(path.name) in anchor_base_names
    ]
    inventory_base_names = {_base_view_name(path.name) for path in inventory}
    if inventory_base_names != anchor_base_names:
        raise ValueError(
            "Expanded Reference inventory does not cover every anchored train jaw: "
            f"missing={sorted(anchor_base_names - inventory_base_names)[:10]}"
        )
    return inventory, inventory_path, actual_sha


def _validate_reference_train(images: list[Path], *, excluded_dataset: Path) -> None:
    excluded_names = {
        path.name
        for split in ("train", "val")
        for path in (excluded_dataset / "images" / split).glob("*.png")
    }
    if not excluded_names:
        raise FileNotFoundError(f"Excluded Secondary reference has no images: {excluded_dataset}")
    contaminated = [path for path in images if _base_view_name(path.name) in excluded_names]
    jaw_named = [path for path in images if re.search(r"(?:upper|lower)jaw", path.name, re.I)]
    if contaminated:
        raise ValueError(f"Reference train contains old Secondary: {contaminated[:10]}")
    if jaw_named:
        raise ValueError(f"Reference train contains jaw-named images: {jaw_named[:10]}")
    for image in images:
        label = _label_for_image(image)
        if not image.is_file() or not label.is_file():
            raise FileNotFoundError(f"Missing Reference train image/label: {image}, {label}")


def _validate_image_angle_coverage(
    images: list[Path], expected: Iterable[tuple[int, int]], label: str
) -> None:
    expected_set = set(expected)
    by_case: dict[tuple[Path, str], set[tuple[int, int]]] = defaultdict(set)
    for image in images:
        key = (image.parent, _base_view_name(image.name))
        angle = _angle_from_name(image.name)
        if angle in by_case[key]:
            raise ValueError(f"Duplicate angle in {label}: {key}, {angle}")
        by_case[key].add(angle)
    if not by_case:
        raise ValueError(f"No images in {label}")
    for key, angles in by_case.items():
        if angles != expected_set:
            raise ValueError(
                f"Incomplete views in {label} for {key}: "
                f"missing={sorted(expected_set - angles)}, extra={sorted(angles - expected_set)}"
            )


def _combined_slot_records(
    reference: list[DatasetRecord], secondary: list[DatasetRecord]
) -> dict[str, list[DatasetRecord]]:
    slots: dict[str, list[DatasetRecord]] = defaultdict(list)
    for record in [*reference, *secondary]:
        slot = _canonical_slot(record.domain, record.angle)
        slots[slot].append(record)
    expected = {"base", "azimuth_0", "azimuth_60", "azimuth_120", "azimuth_180", "azimuth_240", "azimuth_300"}
    if set(slots) != expected:
        raise ValueError(f"Unexpected canonical slots: {sorted(slots)}")
    return {slot: sorted(records, key=_record_sort_key) for slot, records in sorted(slots.items())}


def _canonical_slot(domain: str, angle: tuple[int, int]) -> str:
    if angle == BASE_VIEW:
        return "base"
    maps = {
        "reference": {0: 0, 60: 60, 120: 120, 180: 180, 240: 240, 300: 300},
        "secondary": {0: 0, 72: 60, 108: 120, 180: 180, 252: 240, 288: 300},
    }
    expected_phi = 15 if domain == "reference" else 14
    if angle[0] != expected_phi or angle[1] not in maps[domain]:
        raise ValueError(f"Angle {angle} has no canonical slot for {domain}")
    return f"azimuth_{maps[domain][angle[1]]}"


def _write_validation_records(path: Path, records: list[DatasetRecord]) -> dict[str, Any]:
    lines = []
    for record in sorted(records, key=_record_sort_key):
        canonical_slot = None
        if record.angle in (REFERENCE_VAL_7 if record.domain == "reference" else SECONDARY_VAL_7):
            canonical_slot = _canonical_slot(record.domain, record.angle)
        lines.append(
            json.dumps(
                {
                    "image_path": str(record.image_path),
                    "label_path": str(record.label_path),
                    "patient_id": record.patient_key,
                    "domain": record.domain,
                    "case_id": record.case_id,
                    "case_name": record.case_name,
                    "jaw": record.jaw,
                    "phi": record.angle[0],
                    "theta": record.angle[1],
                    "canonical_slot": canonical_slot,
                    "validation_origin": record.validation_origin or _validation_origin(record),
                },
                sort_keys=True,
            )
        )
    text = "\n".join(lines) + ("\n" if lines else "")
    path.write_text(text, encoding="utf-8")
    return {
        "path": str(path.resolve()),
        "records": len(records),
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    }


def _write_unique_list(path: Path, paths: Iterable[Path]) -> dict[str, Any]:
    values = sorted(str(item.resolve()) for item in paths)
    if len(values) != len(set(values)):
        duplicates = [value for value, count in Counter(values).items() if count > 1]
        raise ValueError(f"Duplicate images in {path}: {duplicates[:10]}")
    text = "\n".join(values) + ("\n" if values else "")
    path.write_text(text, encoding="utf-8")
    return {
        "path": str(path.resolve()),
        "images": len(values),
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    }


def _write_path_list(path: Path, paths: Iterable[Path]) -> None:
    values = sorted(str(item.resolve()) for item in paths)
    path.write_text("\n".join(values) + ("\n" if values else ""), encoding="utf-8")


def _write_data_yaml(path: Path, train: Path, val: Path, classes: dict[str, Any]) -> None:
    path.write_text(
        yaml.safe_dump(
            {
                "path": str(Path.cwd().resolve()),
                "train": str(train.resolve()),
                "val": str(val.resolve()),
                **classes,
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )


def _load_classes(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {"nc": int(payload["nc"]), "names": payload["names"]}


def _load_image_list(path: Path) -> list[Path]:
    if not path.is_file():
        raise FileNotFoundError(f"Image list not found: {path}")
    values = [Path(line.strip()).resolve() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(values) != len(set(values)):
        raise ValueError(f"Duplicate paths in image list: {path}")
    return values


def _record_paths(records: Iterable[DatasetRecord]) -> list[Path]:
    return [record.image_path for record in records]


def _label_for_image(image: Path) -> Path:
    parts = list(image.parts)
    try:
        index = len(parts) - 1 - parts[::-1].index("images")
    except ValueError as exc:
        raise ValueError(f"Image path does not contain an images directory: {image}") from exc
    parts[index] = "labels"
    return Path(*parts).with_suffix(".txt")


def _base_view_name(file_name: str) -> str:
    path = Path(file_name)
    parts = path.stem.rsplit("_", 2)
    if len(parts) != 3:
        raise ValueError(f"Cannot normalize view filename: {file_name}")
    return f"{parts[0]}_0_0{path.suffix}"


def _angle_from_name(file_name: str) -> tuple[int, int]:
    path = Path(file_name)
    parts = path.stem.rsplit("_", 2)
    if len(parts) != 3:
        raise ValueError(f"Cannot parse view angle from filename: {file_name}")
    try:
        return int(parts[1]), int(parts[2])
    except ValueError as exc:
        raise ValueError(f"Cannot parse view angle from filename: {file_name}") from exc


def _patient_source(split_group: str) -> str:
    match = re.match(r"^([A-Za-z]{2})", split_group)
    return match.group(1).upper() if match else "numeric"


def _validation_origin(record: DatasetRecord) -> str | None:
    if record.domain == "reference":
        return "legacy_val"
    if record.legacy_split == "val":
        return "legacy_val"
    if record.legacy_split == "train":
        return "promoted_train"
    return None


def _validate_expected_counts(actual: dict[str, Any], expected: Any) -> None:
    if expected in (None, {}):
        return
    if not isinstance(expected, dict):
        raise ValueError("expected_counts must be a mapping")
    mismatches = {
        key: {"expected": int(value), "actual": int(actual.get(key, -1))}
        for key, value in expected.items()
        if int(actual.get(key, -1)) != int(value)
    }
    if mismatches:
        raise ValueError(f"Dataset count contract failed: {mismatches}")


def _configured_view_angles(
    config: dict[str, Any],
    *,
    domain: str,
    purpose: str,
    default: Iterable[tuple[int, int]],
    allowed: Iterable[tuple[int, int]],
) -> set[tuple[int, int]]:
    views = config.get("views")
    if views is None:
        return set(default)
    if not isinstance(views, dict):
        raise ValueError("views must be a mapping")
    domain_config = views.get(domain)
    if domain_config is None:
        return set(default)
    if not isinstance(domain_config, dict):
        raise ValueError(f"views.{domain} must be a mapping")
    raw = domain_config.get(purpose)
    if raw is None:
        return set(default)
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"views.{domain}.{purpose} must be a non-empty list")

    expanded: list[tuple[int, int]] = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"views.{domain}.{purpose}[{index}] must be a mapping")
        phi = _integer_angle(item.get("phi"))
        raw_theta = item.get("theta")
        theta_values = raw_theta if isinstance(raw_theta, list) else [raw_theta]
        if not theta_values:
            raise ValueError(f"views.{domain}.{purpose}[{index}].theta is empty")
        expanded.extend((phi, _integer_angle(theta)) for theta in theta_values)

    angles = set(expanded)
    if len(angles) != len(expanded):
        raise ValueError(f"views.{domain}.{purpose} contains duplicate angles")
    unsupported = angles - set(allowed)
    if unsupported:
        raise ValueError(
            f"views.{domain}.{purpose} requests unavailable angles: {sorted(unsupported)}"
        )
    return angles


def _expected_angles(source_cfg: dict[str, Any]) -> set[tuple[int, int]]:
    raw = source_cfg.get("expected_angles")
    if raw is None:
        return set(SECONDARY_ALL_31)
    if not isinstance(raw, list) or not raw:
        raise ValueError("source.expected_angles must be a non-empty list")
    if any(not isinstance(item, dict) for item in raw):
        raise ValueError("Every source.expected_angles item must be a mapping")
    angles = [
        (_integer_angle(item.get("phi")), _integer_angle(item.get("theta")))
        for item in raw
    ]
    if len(angles) != len(set(angles)):
        raise ValueError("source.expected_angles contains duplicate angles")
    return set(angles)


def _integer_angle(value: Any) -> int:
    number = float(value)
    rounded = round(number)
    if not math.isclose(number, rounded, abs_tol=1e-6):
        raise ValueError(f"Non-integral angle: {value!r}")
    return int(rounded)


def _angles_payload(angles: Iterable[tuple[int, int]]) -> list[dict[str, int]]:
    return [{"phi": phi, "theta": theta} for phi, theta in sorted(angles)]


def _angle_slug(angle: tuple[int, int]) -> str:
    return f"phi_{angle[0]}_theta_{angle[1]}"


def _record_sort_key(record: DatasetRecord) -> tuple[Any, ...]:
    return (
        record.domain,
        record.patient_id,
        record.case_id,
        record.jaw,
        record.angle,
        str(record.image_path),
    )


def _prepare_staging(
    output: Path, staging: Path, *, overwrite: bool, resume: bool
) -> None:
    if output.exists():
        if not overwrite:
            raise FileExistsError(f"Published output already exists: {output}")
        shutil.rmtree(output)
    if staging.exists() and not resume:
        if not overwrite:
            raise FileExistsError(f"Staging output exists; use --resume or --overwrite: {staging}")
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)


def _prepare_output(output: Path, overwrite: bool) -> None:
    if output.exists() and any(output.iterdir()):
        if not overwrite:
            raise FileExistsError(f"Output is not empty: {output}; enable overwrite")
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_config(
    config_or_path: str | Path | dict[str, Any]
) -> tuple[dict[str, Any], Path | None]:
    if isinstance(config_or_path, dict):
        return config_or_path, None
    path = Path(config_or_path).resolve()
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"Config must contain a mapping: {path}")
    return payload, path


def _mapping(payload: dict[str, Any], key: str) -> dict[str, Any]:
    value = payload.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"{key} must be a mapping")
    return value


def _required(payload: dict[str, Any], key: str, source: Any = "config") -> Any:
    value = payload.get(key)
    if value in (None, ""):
        raise ValueError(f"Missing required value {key!r} in {source}")
    return value


def _required_str(payload: dict[str, Any], key: str, source: Any) -> str:
    value = _required(payload, key, source)
    text = str(value).strip()
    if not text:
        raise ValueError(f"Empty required value {key!r} in {source}")
    return text

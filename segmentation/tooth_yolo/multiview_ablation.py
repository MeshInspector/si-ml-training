from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import yaml

from .annotations import secondary_patient_id


BASE_ANGLE = (0, 0)
RING_THETAS = (0, 60, 120, 180, 240, 300)
PHI5_HALF_THETAS = (0, 120, 240)
PHI10_HALF_THETAS = (60, 180, 300)
REPLAY_PHI5_THETAS = (0,)
REPLAY_PHI10_THETAS = (120, 240)
EXPECTED_ANGLES = (BASE_ANGLE,) + tuple(
    (phi, theta) for phi in (5, 10, 15) for theta in RING_THETAS
)
ARM_ANGLES = {
    "d_base": frozenset({BASE_ANGLE}),
    "a_phi15": frozenset({BASE_ANGLE, *((15, theta) for theta in RING_THETAS)}),
    "b_phi10_phi15": frozenset(
        {BASE_ANGLE, *((phi, theta) for phi in (10, 15) for theta in RING_THETAS)}
    ),
    "c_all": frozenset(EXPECTED_ANGLES),
    "e_phi5_half_phi10_half_phi15": frozenset(
        {
            BASE_ANGLE,
            *((5, theta) for theta in PHI5_HALF_THETAS),
            *((10, theta) for theta in PHI10_HALF_THETAS),
            *((15, theta) for theta in RING_THETAS),
        }
    ),
    "f_replay_70_10_20": frozenset(
        {
            BASE_ANGLE,
            *((5, theta) for theta in REPLAY_PHI5_THETAS),
            *((10, theta) for theta in REPLAY_PHI10_THETAS),
            *((15, theta) for theta in RING_THETAS),
        }
    ),
}


@dataclass(frozen=True)
class MultiviewRecord:
    split: str
    split_group: str
    case_name: str
    jaw: str
    angle: tuple[int, int]
    image_path: Path
    label_path: Path
    domain: str


def prepare_multiview_ablation(
    *,
    master_dataset: str | Path,
    out_dir: str | Path,
    reference_reference: str | Path,
    secondary_reference: str | Path,
    train_fraction: float = 0.10,
    val_fraction: float = 0.20,
    seed: int = 42,
    batch: int = 14,
    max_train_batches: int = 15_000,
    max_epochs: int = 100,
    warmup_batches: int = 1_000,
    overwrite: bool = False,
) -> dict[str, Any]:
    master = Path(master_dataset).resolve()
    output = Path(out_dir).resolve()
    _validate_fraction("train_fraction", train_fraction)
    _validate_fraction("val_fraction", val_fraction)
    if batch < 1 or max_train_batches < 1 or max_epochs < 1 or warmup_batches < 0:
        raise ValueError(
            "batch/max_train_batches/max_epochs must be positive and warmup_batches non-negative"
        )
    if not (master / "data.yaml").is_file():
        raise FileNotFoundError(f"Master data.yaml not found: {master / 'data.yaml'}")
    if output.exists() and any(output.iterdir()) and not overwrite:
        raise FileExistsError(f"Output is not empty: {output}. Pass overwrite=True to replace generated files.")
    output.mkdir(parents=True, exist_ok=True)
    lists_dir = output / "lists"
    data_dir = output / "data"
    lists_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    if overwrite:
        for directory in (lists_dir, data_dir):
            for path in directory.iterdir():
                if path.is_file():
                    path.unlink()

    source_names = {
        "reference": _reference_base_names(Path(reference_reference).resolve()),
        "secondary": _reference_base_names(Path(secondary_reference).resolve()),
    }
    overlap = source_names["reference"] & source_names["secondary"]
    if overlap:
        raise ValueError(f"Reference datasets overlap for {len(overlap)} base images")

    records = _load_master_records(master, source_names)
    grouped = _group_records(records)
    _validate_complete_groups(grouped)

    sampling_groups = _sampling_groups(records)
    train_groups = [key for key in sampling_groups if key[0] == "train"]
    val_groups = [key for key in sampling_groups if key[0] == "val"]

    selected_train: list[tuple[str, str, str]] = []
    train_domain_counts: dict[str, dict[str, int]] = {}
    for domain in ("reference", "secondary"):
        candidates = [key for key in train_groups if key[1] == domain]
        chosen = _deterministic_sample(candidates, train_fraction, seed, f"train:{domain}")
        selected_train.extend(chosen)
        train_domain_counts[domain] = {"available": len(candidates), "selected": len(chosen)}

    reference_val = [key for key in val_groups if key[1] == "reference"]
    selected_val = _deterministic_sample(reference_val, val_fraction, seed, "val:reference")
    train_unit_ids = {(key[1], key[2]) for key in selected_train}
    val_unit_ids = {(key[1], key[2]) for key in selected_val}
    if train_unit_ids & val_unit_ids:
        raise ValueError("Selected train/val split groups overlap")

    selected_train_set = set(selected_train)
    selected_val_set = set(selected_val)
    all_train_records = sorted(
        (record for key in selected_train_set for record in sampling_groups[key]), key=_record_sort_key
    )
    all_val_records = sorted(
        (record for key in selected_val_set for record in sampling_groups[key]), key=_record_sort_key
    )
    full_val_records = sorted(
        (
            record
            for key in reference_val
            for record in sampling_groups[key]
        ),
        key=_record_sort_key,
    )

    list_manifest: dict[str, dict[str, Any]] = {}
    training: dict[str, dict[str, Any]] = {}
    base_val_records = [record for record in all_val_records if record.angle == BASE_ANGLE]
    base_val_path = lists_dir / "val_phi_0_theta_0.txt"
    list_manifest["val_phi_0_theta_0"] = _write_image_list(base_val_path, base_val_records)

    master_yaml = yaml.safe_load((master / "data.yaml").read_text(encoding="utf-8")) or {}
    class_payload = {"nc": int(master_yaml["nc"]), "names": master_yaml["names"]}
    for arm, angles in ARM_ANGLES.items():
        arm_records = [record for record in all_train_records if record.angle in angles]
        list_path = lists_dir / f"train_{arm}.txt"
        list_manifest[f"train_{arm}"] = _write_image_list(list_path, arm_records)
        steps_per_epoch = math.ceil(len(arm_records) / batch)
        epochs = max(1, min(max_epochs, round(max_train_batches / steps_per_epoch)))
        actual_train_batches = epochs * steps_per_epoch
        warmup_epochs = warmup_batches / steps_per_epoch
        training[arm] = {
            "views_per_jaw": len(angles),
            "images": len(arm_records),
            "steps_per_epoch": steps_per_epoch,
            "epochs": epochs,
            "warmup_epochs": warmup_epochs,
            "target_train_batches": max_train_batches,
            "max_train_batches": actual_train_batches,
        }
        _write_data_yaml(
            data_dir / f"train_{arm}.yaml",
            train_list=list_path,
            val_list=base_val_path,
            class_payload=class_payload,
        )

    for angle in EXPECTED_ANGLES:
        if angle == BASE_ANGLE:
            continue
        angle_records = [record for record in all_val_records if record.angle == angle]
        name = _angle_name(angle)
        list_path = lists_dir / f"val_{name}.txt"
        list_manifest[f"val_{name}"] = _write_image_list(list_path, angle_records)
    for phi in (5, 10, 15):
        ring_records = [record for record in all_val_records if record.angle[0] == phi]
        name = f"phi_{phi}_all_theta"
        list_path = lists_dir / f"val_{name}.txt"
        list_manifest[f"val_{name}"] = _write_image_list(list_path, ring_records)
    all_val_path = lists_dir / "val_all_views.txt"
    list_manifest["val_all_views"] = _write_image_list(all_val_path, all_val_records)

    validation_records_path = output / "validation_records.jsonl"
    _write_validation_records(validation_records_path, all_val_records)

    full_lists_dir = lists_dir / "full"
    full_data_dir = data_dir / "full"
    full_lists_dir.mkdir(parents=True, exist_ok=True)
    full_data_dir.mkdir(parents=True, exist_ok=True)
    full_list_manifest: dict[str, dict[str, Any]] = {}
    for angle in EXPECTED_ANGLES:
        name = _angle_name(angle)
        angle_records = [record for record in full_val_records if record.angle == angle]
        list_path = full_lists_dir / f"val_{name}.txt"
        full_list_manifest[f"val_{name}"] = _write_image_list(list_path, angle_records)
        _write_data_yaml(
            full_data_dir / f"val_{name}.yaml",
            train_list=lists_dir / "train_d_base.txt",
            val_list=list_path,
            class_payload=class_payload,
        )
    full_records_path = output / "validation_records_full.jsonl"
    _write_validation_records(full_records_path, full_val_records)

    for name, entry in sorted(list_manifest.items()):
        if not name.startswith("val_"):
            continue
        _write_data_yaml(
            data_dir / f"{name}.yaml",
            train_list=lists_dir / "train_d_base.txt",
            val_list=lists_dir / f"{name}.txt",
            class_payload=class_payload,
        )

    manifest = {
        "schema_version": 1,
        "master_dataset": str(master),
        "source_references": {
            "reference": str(Path(reference_reference).resolve()),
            "secondary": str(Path(secondary_reference).resolve()),
        },
        "seed": seed,
        "train_fraction": train_fraction,
        "val_fraction": val_fraction,
        "batch": batch,
        "max_train_batches": max_train_batches,
        "max_epochs": max_epochs,
        "warmup_batches": warmup_batches,
        "expected_angles": [_angle_payload(angle) for angle in EXPECTED_ANGLES],
        "arms": {
            arm: [_angle_payload(angle) for angle in sorted(angles)]
            for arm, angles in ARM_ANGLES.items()
        },
        "train_domains": train_domain_counts,
        "selection_unit": {
            "reference": "metadata split_group",
            "secondary": "secondary_patient_id(case_name)",
        },
        "selected_train_patient_units": sorted(f"{key[1]}:{key[2]}" for key in selected_train),
        "selected_val_patient_units": sorted(f"{key[1]}:{key[2]}" for key in selected_val),
        "selected_train_split_groups": sorted({record.split_group for record in all_train_records}),
        "selected_val_split_groups": sorted({record.split_group for record in all_val_records}),
        "selected_train_groups": len(selected_train),
        "selected_val_groups": len(selected_val),
        "selected_train_base_jaws": sum(record.angle == BASE_ANGLE for record in all_train_records),
        "selected_val_base_jaws": len(base_val_records),
        "full_val_groups": len(reference_val),
        "full_val_base_jaws": sum(record.angle == BASE_ANGLE for record in full_val_records),
        "training": training,
        "lists": list_manifest,
        "full_validation_lists": full_list_manifest,
        "validation_records": str(validation_records_path),
        "full_validation_records": str(full_records_path),
    }
    manifest_path = output / "ablation_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {**manifest, "manifest_path": str(manifest_path), "out_dir": str(output)}


def _load_master_records(
    master: Path, source_names: dict[str, set[str]]
) -> list[MultiviewRecord]:
    records: list[MultiviewRecord] = []
    for split in ("train", "val"):
        metadata_dir = master / "metadata" / split
        if not metadata_dir.is_dir():
            raise FileNotFoundError(f"Metadata directory not found: {metadata_dir}")
        for metadata_path in sorted(metadata_dir.glob("*.json")):
            payload = json.loads(metadata_path.read_text(encoding="utf-8"))
            case_name = str(payload.get("case_name") or "").strip()
            top_group = str(payload.get("split_group") or "").strip()
            if not case_name or not top_group:
                raise ValueError(f"Missing case_name/split_group in {metadata_path}")
            for view in payload.get("views") or []:
                view_group = str(view.get("split_group") or "").strip()
                if view_group != top_group:
                    raise ValueError(f"Top/view split_group mismatch in {metadata_path}")
                file_name = str(view.get("file_name") or "").strip()
                jaw = str(view.get("jaw") or "").strip().lower()
                if jaw not in {"upper", "lower"}:
                    raise ValueError(f"Invalid jaw in {metadata_path}: {jaw!r}")
                angle = (_normalize_angle(view.get("phi")), _normalize_angle(view.get("theta")))
                image_path = (master / "images" / split / file_name).resolve()
                label_path = (master / "labels" / split / f"{Path(file_name).stem}.txt").resolve()
                if not image_path.is_file() or not label_path.is_file():
                    raise FileNotFoundError(f"Missing image/label for metadata view: {image_path}")
                if angle == BASE_ANGLE:
                    domain = _resolve_domain(file_name, source_names)
                else:
                    base_name = _base_file_name(view, file_name)
                    domain = _resolve_domain(base_name, source_names)
                records.append(
                    MultiviewRecord(split, top_group, case_name, jaw, angle, image_path, label_path, domain)
                )
    return records


def _group_records(
    records: Iterable[MultiviewRecord],
) -> dict[tuple[str, str], list[MultiviewRecord]]:
    grouped: dict[tuple[str, str], list[MultiviewRecord]] = defaultdict(list)
    for record in records:
        grouped[(record.split, record.split_group)].append(record)
    return dict(grouped)


def _sampling_groups(
    records: Iterable[MultiviewRecord],
) -> dict[tuple[str, str, str], list[MultiviewRecord]]:
    grouped: dict[tuple[str, str, str], list[MultiviewRecord]] = defaultdict(list)
    split_by_unit: dict[tuple[str, str], str] = {}
    for record in records:
        unit_id = (
            record.split_group
            if record.domain == "reference"
            else secondary_patient_id(record.case_name)
        )
        unit = (record.domain, unit_id)
        previous_split = split_by_unit.setdefault(unit, record.split)
        if previous_split != record.split:
            raise ValueError(
                f"Patient unit crosses train/val: domain={record.domain}, id={unit_id}, "
                f"splits={previous_split}/{record.split}"
            )
        grouped[(record.split, record.domain, unit_id)].append(record)
    return dict(grouped)


def _validate_complete_groups(
    grouped: dict[tuple[str, str], list[MultiviewRecord]]
) -> None:
    expected = set(EXPECTED_ANGLES)
    for key, records in grouped.items():
        domains = {record.domain for record in records}
        if len(domains) != 1:
            raise ValueError(f"Mixed domains in split group {key}: {sorted(domains)}")
        by_jaw: dict[str, list[MultiviewRecord]] = defaultdict(list)
        for record in records:
            by_jaw[record.jaw].append(record)
        for jaw, jaw_records in by_jaw.items():
            angles = [record.angle for record in jaw_records]
            if len(angles) != len(set(angles)):
                raise ValueError(f"Duplicate angles in split group {key}, jaw={jaw}")
            if set(angles) != expected:
                missing = sorted(expected - set(angles))
                extra = sorted(set(angles) - expected)
                raise ValueError(f"Incomplete angles in split group {key}, jaw={jaw}: missing={missing}, extra={extra}")


def _reference_base_names(dataset: Path) -> set[str]:
    names: set[str] = set()
    for split in ("train", "val"):
        images = dataset / "images" / split
        if images.is_dir():
            names.update(path.name for path in images.glob("*.png"))
    if not names:
        raise FileNotFoundError(f"Reference dataset has no images: {dataset}")
    return names


def _base_file_name(view: dict[str, Any], file_name: str) -> str:
    source = str(view.get("source_hm") or "").strip()
    if source:
        candidate = Path(source).name
        # In the master metadata source_hm names the rendered view, so normalize only the angle suffix.
        stem = Path(candidate).stem
    else:
        stem = Path(file_name).stem
    parts = stem.rsplit("_", 2)
    if len(parts) != 3:
        raise ValueError(f"Cannot normalize view to base file name: {file_name}")
    return f"{parts[0]}_0_0{Path(file_name).suffix}"


def _resolve_domain(file_name: str, source_names: dict[str, set[str]]) -> str:
    matches = [domain for domain, names in source_names.items() if file_name in names]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one source domain for {file_name}, got {matches}")
    return matches[0]


def _deterministic_sample(
    keys: list[tuple[str, str, str]], fraction: float, seed: int, namespace: str
) -> list[tuple[str, str, str]]:
    if not keys:
        return []
    count = max(1, math.ceil(len(keys) * fraction))
    ranked = sorted(
        keys,
        key=lambda key: hashlib.sha256(f"{seed}:{namespace}:{key[2]}".encode("utf-8")).hexdigest(),
    )
    return sorted(ranked[:count])


def _write_image_list(path: Path, records: Iterable[MultiviewRecord]) -> dict[str, Any]:
    image_paths = [record.image_path for record in records]
    if len(image_paths) != len(set(image_paths)):
        raise ValueError(f"Duplicate images in list {path}")
    lines = [str(image_path) for image_path in sorted(image_paths)]
    payload = "\n".join(lines) + ("\n" if lines else "")
    path.write_text(payload, encoding="utf-8")
    return {
        "path": str(path),
        "images": len(lines),
        "sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
    }


def _write_data_yaml(
    path: Path,
    *,
    train_list: Path,
    val_list: Path,
    class_payload: dict[str, Any],
) -> None:
    payload = {
        "path": str(Path.cwd().resolve()),
        "train": str(train_list.resolve()),
        "val": str(val_list.resolve()),
        **class_payload,
    }
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def _write_validation_records(path: Path, records: Iterable[MultiviewRecord]) -> None:
    lines = [
        json.dumps(
            {
                "image_path": str(record.image_path),
                "label_path": str(record.label_path),
                "patient_id": record.split_group,
                "split_group": record.split_group,
                "case_name": record.case_name,
                "jaw": record.jaw,
                "phi": record.angle[0],
                "theta": record.angle[1],
            },
            sort_keys=True,
        )
        for record in records
    ]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _normalize_angle(value: Any) -> int:
    number = float(value)
    rounded = round(number)
    if not math.isclose(number, rounded, abs_tol=1e-6):
        raise ValueError(f"Non-integral multiview angle: {value!r}")
    return int(rounded)


def _angle_name(angle: tuple[int, int]) -> str:
    return f"phi_{angle[0]}_theta_{angle[1]}"


def _angle_payload(angle: tuple[int, int]) -> dict[str, int]:
    return {"phi": angle[0], "theta": angle[1]}


def _record_sort_key(record: MultiviewRecord) -> tuple[Any, ...]:
    return (record.split_group, record.case_name, record.jaw, record.angle, record.image_path.name)


def _validate_fraction(name: str, value: float) -> None:
    if not 0.0 < value <= 1.0:
        raise ValueError(f"{name} must be in (0, 1], got {value}")

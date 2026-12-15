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


BASE_VIEW = (0, 0)
PHYSICAL_7_VIEWS = frozenset(
    {BASE_VIEW, *((15, theta) for theta in (0, 60, 120, 180, 240, 300))}
)


@dataclass(frozen=True)
class ViewRecord:
    domain: str
    patient_id: str
    split_group: str
    case_name: str
    jaw: str
    angle: tuple[int, int]
    image_path: Path
    label_path: Path

    @property
    def patient_key(self) -> str:
        return f"{self.domain}:{self.patient_id}"


def prepare_multiview_lists(
    config_or_path: str | Path | dict[str, Any], *, overwrite: bool | None = None
) -> dict[str, Any]:
    config, config_path = _load_config(config_or_path)
    source = _mapping(config, "source")
    split_cfg = _mapping(config, "split")

    master = Path(_required(source, "master_dataset")).resolve()
    previous_manifest = Path(_required(source, "previous_split_manifest")).resolve()
    output = Path(_required(config, "output_dir")).resolve()
    do_overwrite = bool(config.get("overwrite", False) if overwrite is None else overwrite)
    seed = int(split_cfg.get("seed", 42))
    new_val_fraction = float(split_cfg.get("new_patient_val_fraction", 0.15))
    if not 0.0 <= new_val_fraction <= 1.0:
        raise ValueError("split.new_patient_val_fraction must be in [0, 1]")

    train_domains = _domain_set(split_cfg.get("train_domains", ["reference", "secondary"]))
    val_domains = _domain_set(split_cfg.get("validation_domains", ["reference"]))
    references = {
        str(domain).lower(): Path(path).resolve()
        for domain, path in _mapping(source, "domain_references").items()
    }
    if not references:
        raise ValueError("source.domain_references must not be empty")
    unknown_domains = (train_domains | val_domains) - set(references)
    if unknown_domains:
        raise ValueError(f"Domains have no reference dataset: {sorted(unknown_domains)}")

    _prepare_output(output, do_overwrite)
    records = _load_records(master, references)
    records_by_patient = _group_by_patient(records)
    prior = _load_prior_assignments(previous_manifest)
    assignments, assignment_origins = _assign_patients(
        records_by_patient,
        prior,
        seed=seed,
        new_val_fraction=new_val_fraction,
    )
    _validate_prior_coverage(records, prior)

    train_records = [
        record
        for record in records
        if assignments[record.patient_key] == "train" and record.domain in train_domains
    ]
    validation_records = [
        record
        for record in records
        if assignments[record.patient_key] == "val" and record.domain in val_domains
    ]
    legacy_validation = [
        record
        for record in validation_records
        if assignment_origins[record.patient_key] != "new"
    ]
    new_validation = [
        record
        for record in validation_records
        if assignment_origins[record.patient_key] == "new"
    ]

    train_base = _select_views(train_records, {BASE_VIEW})
    train_physical = _select_views(train_records, PHYSICAL_7_VIEWS)
    val_legacy_base = _select_views(legacy_validation, {BASE_VIEW})
    val_new_base = _select_views(new_validation, {BASE_VIEW})
    val_combined_base = sorted(
        [*val_legacy_base, *val_new_base], key=_record_sort_key
    )

    _validate_view_coverage(train_base, expected={BASE_VIEW}, label="train_base")
    _validate_view_coverage(
        train_physical, expected=PHYSICAL_7_VIEWS, label="train_physical_7"
    )
    _validate_view_coverage(
        val_combined_base, expected={BASE_VIEW}, label="val_combined_base"
    )
    train_patients = {record.patient_key for record in train_records}
    val_patients = {record.patient_key for record in validation_records}
    overlap = train_patients & val_patients
    if overlap:
        raise ValueError(f"Patient leakage between train and val: {sorted(overlap)[:10]}")

    lists_dir = output / "lists"
    lists_dir.mkdir(parents=True, exist_ok=True)
    list_records = {
        "train_base": train_base,
        "train_physical_7": train_physical,
        "val_legacy_base": val_legacy_base,
        "val_new_base": val_new_base,
        "val_combined_base": val_combined_base,
    }
    list_manifest = {
        name: _write_list(lists_dir / f"{name}.txt", values)
        for name, values in list_records.items()
    }
    validation_records_path = output / "validation_records.jsonl"
    validation_records_text = "\n".join(
        json.dumps(
            {
                "image_path": str(record.image_path),
                "label_path": str(record.label_path),
                "patient_id": record.patient_key,
                "domain": record.domain,
                "split_group": record.split_group,
                "case_name": record.case_name,
                "jaw": record.jaw,
            },
            sort_keys=True,
        )
        for record in val_combined_base
    ) + ("\n" if val_combined_base else "")
    validation_records_path.write_text(validation_records_text, encoding="utf-8")

    class_payload = _class_payload(master / "data.yaml")
    data_dir = output / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    _write_data_yaml(
        data_dir / "physical_7.yaml",
        lists_dir / "train_physical_7.txt",
        lists_dir / "val_combined_base.txt",
        class_payload,
    )
    _write_data_yaml(
        data_dir / "base.yaml",
        lists_dir / "train_base.txt",
        lists_dir / "val_combined_base.txt",
        class_payload,
    )

    manifest = {
        "schema_version": 2,
        "master_dataset": str(master),
        "previous_split_manifest": str(previous_manifest),
        "config_path": str(config_path) if config_path else None,
        "seed": seed,
        "new_patient_val_fraction": new_val_fraction,
        "train_domains": sorted(train_domains),
        "validation_domains": sorted(val_domains),
        "views": {
            "base": _angles_payload({BASE_VIEW}),
            "physical_7": _angles_payload(PHYSICAL_7_VIEWS),
        },
        "patient_assignments": dict(sorted(assignments.items())),
        "assignment_origins": dict(sorted(assignment_origins.items())),
        "counts": {
            "patients": len(assignments),
            "train_patients": len(train_patients),
            "validation_patients": len(val_patients),
            "new_patients": sum(value == "new" for value in assignment_origins.values()),
            "legacy_validation_patients": len(
                {record.patient_key for record in legacy_validation}
            ),
            "new_validation_patients": len(
                {record.patient_key for record in new_validation}
            ),
        },
        "lists": list_manifest,
        "validation_records": {
            "path": str(validation_records_path),
            "records": len(val_combined_base),
            "sha256": hashlib.sha256(validation_records_text.encode("utf-8")).hexdigest(),
        },
    }
    manifest_path = output / "derived_split_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {**manifest, "manifest_path": str(manifest_path), "output_dir": str(output)}


def _load_records(master: Path, references: dict[str, Path]) -> list[ViewRecord]:
    if not (master / "data.yaml").is_file():
        raise FileNotFoundError(f"Master data.yaml not found: {master / 'data.yaml'}")
    reference_names = {
        domain: _reference_base_names(path) for domain, path in references.items()
    }
    for left, left_names in reference_names.items():
        for right, right_names in reference_names.items():
            if left < right and left_names & right_names:
                raise ValueError(f"Domain references overlap: {left}/{right}")

    records: list[ViewRecord] = []
    for metadata_split in ("train", "val"):
        metadata_dir = master / "metadata" / metadata_split
        if not metadata_dir.is_dir():
            raise FileNotFoundError(f"Metadata directory not found: {metadata_dir}")
        for metadata_path in sorted(metadata_dir.glob("*.json")):
            payload = json.loads(metadata_path.read_text(encoding="utf-8"))
            case_name = str(payload.get("case_name") or "").strip()
            split_group = str(payload.get("split_group") or "").strip()
            if not case_name or not split_group:
                raise ValueError(f"Missing case_name/split_group: {metadata_path}")
            views = payload.get("views") or []
            if not views:
                raise ValueError(f"Metadata has no views: {metadata_path}")
            base_name = _base_name(views[0])
            domain = _resolve_domain(base_name, reference_names)
            patient_id = (
                split_group if domain == "reference" else secondary_patient_id(case_name)
            )
            if not patient_id:
                raise ValueError(f"Empty patient ID: {metadata_path}")
            for view in views:
                view_group = str(view.get("split_group") or "").strip()
                if view_group != split_group:
                    raise ValueError(f"Top/view split_group mismatch: {metadata_path}")
                if _resolve_domain(_base_name(view), reference_names) != domain:
                    raise ValueError(f"Mixed domains inside metadata: {metadata_path}")
                file_name = str(view.get("file_name") or "").strip()
                jaw = str(view.get("jaw") or "").strip().lower()
                if jaw not in {"upper", "lower"}:
                    raise ValueError(f"Invalid jaw in {metadata_path}: {jaw!r}")
                angle = (_integer_angle(view.get("phi")), _integer_angle(view.get("theta")))
                image = (master / "images" / metadata_split / file_name).resolve()
                label = (master / "labels" / metadata_split / f"{Path(file_name).stem}.txt").resolve()
                if not image.is_file() or not label.is_file():
                    raise FileNotFoundError(f"Missing image/label for {file_name}")
                records.append(
                    ViewRecord(
                        domain=domain,
                        patient_id=patient_id,
                        split_group=split_group,
                        case_name=case_name,
                        jaw=jaw,
                        angle=angle,
                        image_path=image,
                        label_path=label,
                    )
                )
    if not records:
        raise ValueError(f"No metadata records found in {master}")
    return records


def _load_prior_assignments(path: Path) -> dict[str, set[str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Previous split manifest not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload.get("patient_assignments"), dict):
        by_split = {"train": set(), "val": set()}
        for patient_key, split in payload["patient_assignments"].items():
            if split not in by_split:
                raise ValueError(f"Invalid prior patient split {split!r} for {patient_key}")
            by_split[split].add(str(patient_key))
        return {"patient_keys": by_split, "split_groups": {"train": set(), "val": set()}}
    train = set(payload.get("train_split_groups") or payload.get("train_case_names") or [])
    val = set(payload.get("val_split_groups") or payload.get("val_case_names") or [])
    if train & val:
        raise ValueError("Previous manifest has train/val overlap")
    return {
        "patient_keys": {"train": set(), "val": set()},
        "split_groups": {"train": train, "val": val},
    }


def _assign_patients(
    records_by_patient: dict[str, list[ViewRecord]],
    prior: dict[str, set[str]],
    *,
    seed: int,
    new_val_fraction: float,
) -> tuple[dict[str, str], dict[str, str]]:
    assignments: dict[str, str] = {}
    origins: dict[str, str] = {}
    new_by_domain: dict[str, list[str]] = defaultdict(list)
    for patient_key, records in sorted(records_by_patient.items()):
        prior_splits = {
            split
            for split in ("train", "val")
            if patient_key in prior["patient_keys"][split]
            or any(record.split_group in prior["split_groups"][split] for record in records)
        }
        if len(prior_splits) > 1:
            raise ValueError(f"Prior split conflict for patient {patient_key}")
        if prior_splits:
            assignments[patient_key] = next(iter(prior_splits))
            origins[patient_key] = "legacy"
        else:
            new_by_domain[records[0].domain].append(patient_key)

    for domain, patient_keys in sorted(new_by_domain.items()):
        val_count = math.ceil(len(patient_keys) * new_val_fraction) if patient_keys else 0
        ranked = sorted(
            patient_keys,
            key=lambda value: hashlib.sha256(
                f"{seed}:new-val:{domain}:{value}".encode("utf-8")
            ).hexdigest(),
        )
        selected_val = set(ranked[:val_count])
        for patient_key in patient_keys:
            assignments[patient_key] = "val" if patient_key in selected_val else "train"
            origins[patient_key] = "new"
    return assignments, origins


def _validate_prior_coverage(
    records: list[ViewRecord], prior: dict[str, set[str]]
) -> None:
    present_groups = {record.split_group for record in records}
    prior_groups = prior["split_groups"]["train"] | prior["split_groups"]["val"]
    missing_groups = prior_groups - present_groups
    if missing_groups:
        raise ValueError(
            f"{len(missing_groups)} previous split groups disappeared; first: "
            f"{sorted(missing_groups)[:10]}"
        )
    present_patients = {record.patient_key for record in records}
    prior_patients = prior["patient_keys"]["train"] | prior["patient_keys"]["val"]
    missing_patients = prior_patients - present_patients
    if missing_patients:
        raise ValueError(
            f"{len(missing_patients)} previous patients disappeared; first: "
            f"{sorted(missing_patients)[:10]}"
        )


def _group_by_patient(records: Iterable[ViewRecord]) -> dict[str, list[ViewRecord]]:
    grouped: dict[str, list[ViewRecord]] = defaultdict(list)
    for record in records:
        grouped[record.patient_key].append(record)
    return dict(grouped)


def _select_views(records: Iterable[ViewRecord], angles: set[tuple[int, int]] | frozenset[tuple[int, int]]) -> list[ViewRecord]:
    return sorted((record for record in records if record.angle in angles), key=_record_sort_key)


def _validate_view_coverage(
    records: Iterable[ViewRecord], *, expected: set[tuple[int, int]] | frozenset[tuple[int, int]], label: str
) -> None:
    by_jaw: dict[tuple[str, str, str], set[tuple[int, int]]] = defaultdict(set)
    for record in records:
        key = (record.patient_key, record.case_name, record.jaw)
        if record.angle in by_jaw[key]:
            raise ValueError(f"Duplicate angle in {label}: {key}, {record.angle}")
        by_jaw[key].add(record.angle)
    for key, angles in by_jaw.items():
        if angles != set(expected):
            raise ValueError(
                f"Incomplete views in {label} for {key}: "
                f"missing={sorted(set(expected) - angles)}, extra={sorted(angles - set(expected))}"
            )


def _write_list(path: Path, records: Iterable[ViewRecord]) -> dict[str, Any]:
    paths = sorted(str(record.image_path) for record in records)
    if len(paths) != len(set(paths)):
        raise ValueError(f"Duplicate images in {path}")
    text = "\n".join(paths) + ("\n" if paths else "")
    path.write_text(text, encoding="utf-8")
    return {
        "path": str(path.resolve()),
        "images": len(paths),
        "patients": len({record.patient_key for record in records}),
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    }


def _write_data_yaml(path: Path, train: Path, val: Path, classes: dict[str, Any]) -> None:
    payload = {
        "path": str(Path.cwd().resolve()),
        "train": str(train.resolve()),
        "val": str(val.resolve()),
        **classes,
    }
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def _class_payload(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {"nc": int(payload["nc"]), "names": payload["names"]}


def _reference_base_names(dataset: Path) -> set[str]:
    names = {
        path.name
        for split in ("train", "val")
        for path in (dataset / "images" / split).glob("*.png")
    }
    if not names:
        raise FileNotFoundError(f"Reference dataset has no PNG images: {dataset}")
    return names


def _base_name(view: dict[str, Any]) -> str:
    file_name = str(view.get("source_hm") or view.get("file_name") or "").strip()
    stem = Path(file_name).stem
    parts = stem.rsplit("_", 2)
    if len(parts) != 3:
        raise ValueError(f"Cannot normalize view name to base: {file_name}")
    return f"{parts[0]}_0_0{Path(file_name).suffix}"


def _resolve_domain(file_name: str, reference_names: dict[str, set[str]]) -> str:
    matches = [domain for domain, names in reference_names.items() if file_name in names]
    if len(matches) != 1:
        raise ValueError(f"Expected one domain for {file_name}, got {matches}")
    return matches[0]


def _integer_angle(value: Any) -> int:
    number = float(value)
    rounded = round(number)
    if not math.isclose(number, rounded, abs_tol=1e-6):
        raise ValueError(f"Non-integral view angle: {value!r}")
    return int(rounded)


def _angles_payload(angles: Iterable[tuple[int, int]]) -> list[dict[str, int]]:
    return [{"phi": phi, "theta": theta} for phi, theta in sorted(angles)]


def _record_sort_key(record: ViewRecord) -> tuple[Any, ...]:
    return (record.patient_key, record.case_name, record.jaw, record.angle, str(record.image_path))


def _prepare_output(output: Path, overwrite: bool) -> None:
    if output.exists() and any(output.iterdir()) and not overwrite:
        raise FileExistsError(f"Output is not empty: {output}; enable overwrite")
    output.mkdir(parents=True, exist_ok=True)
    if overwrite:
        for relative in ("lists", "data"):
            directory = output / relative
            if directory.exists():
                for path in directory.glob("*"):
                    if path.is_file():
                        path.unlink()


def _domain_set(value: Any) -> set[str]:
    if not isinstance(value, list) or not value:
        raise ValueError("Domain selection must be a non-empty list")
    return {str(item).strip().lower() for item in value}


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


def _required(payload: dict[str, Any], key: str) -> Any:
    value = payload.get(key)
    if value in (None, ""):
        raise ValueError(f"Missing required config value: {key}")
    return value

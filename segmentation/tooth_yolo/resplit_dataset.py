from __future__ import annotations

import json
import math
import os
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from .annotations import select_primary_case_names, split_case_ids, split_group_from_case_name


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class PreparedView:
    case_name: str
    split_group: str
    source_split_group: str
    jaw: str
    phi: float
    theta: float
    image_path: Path
    label_path: Path
    metadata_path: Path | None
    metadata_view: dict[str, Any] | None
    source_split: str
    source_dataset: Path

    @property
    def is_augmented(self) -> bool:
        return not (_is_zero(self.phi) and _is_zero(self.theta))

    @property
    def angle_key(self) -> tuple[float, float]:
        return (_angle_key(self.phi), _angle_key(self.theta))


@dataclass(frozen=True)
class MetadataEntry:
    path: Path
    view: dict[str, Any]
    split_group: str | None
    case_name: str


def resplit_yolo_dataset(
    *,
    source_dataset: str | Path | list[str | Path],
    out_dataset: str | Path,
    val_fraction: float = 0.15,
    fixed_val_cases: str | list[str] | None = None,
    train_view_policy: str = "all_views",
    train_angles: list[dict[str, float]] | None = None,
    val_view_policy: str = "base_only",
    val_angles: list[dict[str, float]] | None = None,
    link_mode: str = "hardlink",
    seed: int = 42,
    overwrite: bool = True,
    reuse_source_split: bool = False,
    split_group_mode: str = "preserve",
    split_conflict_policy: str = "error",
) -> dict[str, Any]:
    source_paths = normalize_source_datasets(source_dataset)
    source_path = source_paths[0]
    out_path = Path(out_dataset)
    for path in source_paths:
        if not path.exists():
            raise FileNotFoundError(f"source_dataset does not exist: {path}")
        if path.resolve() == out_path.resolve():
            raise ValueError("out_dataset must be different from every source_dataset")
    if link_mode not in {"hardlink", "copy"}:
        raise ValueError("link_mode must be 'hardlink' or 'copy'")
    split_group_mode = str(split_group_mode).lower()
    if split_group_mode not in {"preserve", "secondary_patient_id"}:
        raise ValueError("split_group_mode must be 'preserve' or 'secondary_patient_id'")
    split_conflict_policy = str(split_conflict_policy).lower()
    if split_conflict_policy not in {"error", "train_wins"}:
        raise ValueError("split_conflict_policy must be 'error' or 'train_wins'")
    if split_conflict_policy != "error" and not reuse_source_split:
        raise ValueError("split_conflict_policy is used only with reuse_source_split=True")
    if out_path.exists():
        if not overwrite:
            raise FileExistsError(f"out_dataset already exists: {out_path}")
        shutil.rmtree(out_path)
    out_path.mkdir(parents=True, exist_ok=True)

    views: list[PreparedView] = []
    source_group_diagnostics: list[dict[str, Any]] = []
    for path in source_paths:
        source_views, diagnostics = load_prepared_views(path, split_group_mode=split_group_mode)
        views.extend(source_views)
        source_group_diagnostics.append(diagnostics)
    if not views:
        raise ValueError("No prepared views found in source datasets")

    base_case_names_before_filter = sorted({v.case_name for v in views if not v.is_augmented})
    if not base_case_names_before_filter:
        raise ValueError("No base views found. Expected at least one phi=0, theta=0 view.")
    selected_case_names, dropped_revision_case_names = select_primary_case_names(base_case_names_before_filter)
    dropped_revision_case_set = set(dropped_revision_case_names)
    dropped_revision_views = [v for v in views if v.case_name in dropped_revision_case_set]
    views = [v for v in views if v.case_name in selected_case_names]

    validate_case_split_groups(views)
    base_split_groups = sorted({v.split_group for v in views if not v.is_augmented})
    if not base_split_groups:
        raise ValueError("No base split groups found after case revision filtering")
    augmented_without_base = sorted({v.split_group for v in views if v.is_augmented} - set(base_split_groups))
    if augmented_without_base:
        raise ValueError(
            "Augmented views must inherit a split group with a phi=0, theta=0 view: "
            + ", ".join(augmented_without_base[:20])
        )

    split_repair: dict[str, Any]
    if reuse_source_split:
        train_split_groups, val_split_groups, split_repair = reuse_source_split_groups(
            source_paths=source_paths,
            views=views,
            conflict_policy=split_conflict_policy,
        )
    else:
        train_split_groups, val_split_groups = split_case_ids(
            base_split_groups,
            val_fraction=val_fraction,
            fixed_val_cases=fixed_val_cases,
            seed=seed,
        )
        split_repair = empty_split_repair(split_conflict_policy)

    train_records, skipped_train = select_views(
        [v for v in views if v.split_group in train_split_groups],
        policy=train_view_policy,
        angles=train_angles,
        split="train",
    )
    val_records, skipped_val = select_views(
        [v for v in views if v.split_group in val_split_groups],
        policy=val_view_policy,
        angles=val_angles,
        split="val",
    )

    file_stats = {"hardlinked": 0, "copied": 0}
    write_split_files(train_records, out_path, "train", link_mode, file_stats)
    write_split_files(val_records, out_path, "val", link_mode, file_stats)
    metadata_stats = {"train": write_split_metadata(train_records, out_path, "train"), "val": write_split_metadata(val_records, out_path, "val")}
    write_data_yaml(source_path, out_path)
    split_path = write_split_manifest(
        out_path=out_path,
        source_datasets=source_paths,
        train_split_groups=train_split_groups,
        val_split_groups=val_split_groups,
        train_records=train_records,
        val_records=val_records,
        skipped_train=skipped_train,
        skipped_val=skipped_val,
        train_view_policy=train_view_policy,
        train_angles=train_angles,
        val_view_policy=val_view_policy,
        val_angles=val_angles,
        reuse_source_split=reuse_source_split,
        split_group_mode=split_group_mode,
        split_conflict_policy=split_conflict_policy,
        dropped_revision_case_names=dropped_revision_case_names,
        dropped_revision_views=dropped_revision_views,
    )
    summary = {
        "source_dataset": str(source_path),
        "source_datasets": [str(path) for path in source_paths],
        "out_dataset": str(out_path),
        "link_mode": link_mode,
        "hardlinked_files": file_stats["hardlinked"],
        "copied_files": file_stats["copied"],
        "train_images": len(train_records),
        "val_images": len(val_records),
        "train_cases": len(train_split_groups),
        "val_cases": len(val_split_groups),
        "train_split_groups": len(train_split_groups),
        "val_split_groups": len(val_split_groups),
        "train_view_policy": train_view_policy,
        "train_angles": train_angles,
        "val_view_policy": val_view_policy,
        "val_angles": val_angles,
        "reuse_source_split": reuse_source_split,
        "split_group_mode": split_group_mode,
        "split_conflict_policy": split_conflict_policy,
        "split_conflicts": len(split_repair["conflicts"]),
        "moved_val_groups_to_train": len(split_repair["moved_val_source_groups"]),
        "moved_val_images_to_train": len(split_repair["moved_val_images"]),
        "case_revision_policy": "keep_lowest_numeric_suffix_per_family",
        "cases_before_revision_filter": len(base_case_names_before_filter),
        "dropped_revision_cases": len(dropped_revision_case_names),
        "dropped_revision_views": len(dropped_revision_views),
        "metadata_case_files": metadata_stats,
        "split_path": str(split_path),
    }
    repair_report = {
        "split_group_mode": split_group_mode,
        "split_conflict_policy": split_conflict_policy,
        "source_group_diagnostics": source_group_diagnostics,
        **split_repair,
    }
    repair_report_path = out_path / "split_repair_report.json"
    repair_report_path.write_text(json.dumps(repair_report, indent=2), encoding="utf-8")
    summary["split_repair_report"] = str(repair_report_path)
    (out_path / "resplit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def normalize_source_datasets(value: str | Path | list[str | Path]) -> list[Path]:
    if isinstance(value, list):
        source_paths = [Path(item) for item in value]
    else:
        source_paths = [Path(value)]
    if not source_paths:
        raise ValueError("At least one source_dataset is required")
    seen: set[Path] = set()
    unique: list[Path] = []
    for path in source_paths:
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(path)
    return unique


def load_prepared_views(dataset: Path, *, split_group_mode: str = "preserve") -> tuple[list[PreparedView], dict[str, Any]]:
    raw_views: list[tuple[str, str, float, float, Path, Path, MetadataEntry | None, str]] = []
    metadata_lookup = load_metadata_lookup(dataset)
    for split in ("train", "val", "test"):
        image_dir = dataset / "images" / split
        label_dir = dataset / "labels" / split
        if not image_dir.exists():
            continue
        if not label_dir.exists():
            raise FileNotFoundError(f"Labels folder is missing for split {split}: {label_dir}")
        for image_path in sorted(p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES):
            label_path = label_dir / f"{image_path.stem}.txt"
            if not label_path.exists():
                raise FileNotFoundError(f"Label not found for {image_path}: {label_path}")
            metadata_item = metadata_lookup.get((split, image_path.name))
            if metadata_item is not None:
                case_name, jaw, phi, theta = prepared_view_identity_from_metadata(metadata_item, image_path.name)
            else:
                case_name, jaw, phi, theta = parse_prepared_image_name(image_path.name)
            raw_views.append((case_name, jaw, phi, theta, image_path, label_path, metadata_item, split))

    explicit_groups = sum(1 for item in raw_views if item[6] is not None and item[6].split_group is not None)
    if 0 < explicit_groups < len(raw_views):
        missing = [item[4].name for item in raw_views if item[6] is None or item[6].split_group is None]
        raise ValueError(
            f"{dataset}: partial split_group metadata coverage: "
            f"{explicit_groups}/{len(raw_views)} views have a group; missing examples: "
            + ", ".join(missing[:20])
        )
    coverage = "full" if raw_views and explicit_groups == len(raw_views) else "none"

    views: list[PreparedView] = []
    normalization_map: dict[str, str] = {}
    for case_name, jaw, phi, theta, image_path, label_path, metadata_item, split in raw_views:
        source_split_group = (
            metadata_item.split_group
            if metadata_item is not None and metadata_item.split_group is not None
            else case_name
        )
        split_group = (
            split_group_from_case_name(case_name, "secondary_patient_id")
            if split_group_mode == "secondary_patient_id"
            else source_split_group
        )
        if not split_group.strip():
            raise ValueError(f"{dataset} {image_path.name}: split_group must be non-empty")
        normalization_map[source_split_group] = split_group
        views.append(
            PreparedView(
                case_name=case_name,
                split_group=split_group,
                source_split_group=source_split_group,
                jaw=jaw,
                phi=phi,
                theta=theta,
                image_path=image_path,
                label_path=label_path,
                metadata_path=metadata_item.path if metadata_item is not None else None,
                metadata_view=metadata_item.view if metadata_item is not None else None,
                source_split=split,
                source_dataset=dataset,
            )
        )
    diagnostics = {
        "source_dataset": str(dataset),
        "views": len(views),
        "metadata_split_group_coverage": coverage,
        "explicit_split_group_views": explicit_groups,
        "fallback_to_case_name_views": len(views) if coverage == "none" else 0,
        "fallback_reason": "split_group absent for every view" if coverage == "none" else None,
        "normalization_reason": (
            "leading optional two-letter prefix plus numeric patient ID after case-insensitive jaw stripping; "
            "otherwise cleaned casefold name"
            if split_group_mode == "secondary_patient_id"
            else "preserved source metadata split_group or full-source case_name fallback"
        ),
        "normalization_changes": [
            {"source_split_group": source, "split_group": target}
            for source, target in sorted(normalization_map.items())
            if source != target
        ],
    }
    return views, diagnostics


def load_metadata_lookup(dataset: Path) -> dict[tuple[str, str], MetadataEntry]:
    lookup: dict[tuple[str, str], MetadataEntry] = {}
    metadata_root = dataset / "metadata"
    if not metadata_root.exists():
        return lookup
    for split_dir in sorted(p for p in metadata_root.iterdir() if p.is_dir()):
        split = split_dir.name
        for metadata_path in sorted(split_dir.glob("*.json")):
            payload = json.loads(metadata_path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise ValueError(f"{metadata_path}: expected JSON object")
            case_name = payload.get("case_name")
            if not isinstance(case_name, str) or not case_name.strip():
                raise ValueError(f"{metadata_path}: top-level case_name must be a non-empty string")
            case_name = case_name.strip()
            top_group = optional_split_group(payload, metadata_path, "top-level")
            for view in payload.get("views", []):
                if not isinstance(view, dict):
                    continue
                file_name = view.get("file_name")
                if not isinstance(file_name, str) or not file_name:
                    continue
                key = (split, file_name)
                if key in lookup:
                    prev_path = lookup[key].path
                    raise ValueError(f"Duplicate metadata view {file_name!r} in {prev_path} and {metadata_path}")
                view_group = optional_split_group(view, metadata_path, f"view {file_name}")
                if top_group is not None and view_group is not None and top_group != view_group:
                    raise ValueError(
                        f"{metadata_path}: top-level split_group {top_group!r} does not match "
                        f"view {file_name!r} split_group {view_group!r}"
                    )
                lookup[key] = MetadataEntry(metadata_path, view, view_group or top_group, case_name)
    return lookup


def prepared_view_identity_from_metadata(
    metadata_item: MetadataEntry,
    file_name: str,
) -> tuple[str, str, float, float]:
    view = metadata_item.view
    jaw = view.get("jaw")
    if not isinstance(jaw, str) or jaw.lower() not in {"upper", "lower"}:
        raise ValueError(f"{metadata_item.path}: view {file_name!r} has invalid jaw: {jaw!r}")

    angles: list[float] = []
    for key in ("phi", "theta"):
        value = view.get(key)
        if isinstance(value, bool):
            raise ValueError(f"{metadata_item.path}: view {file_name!r} has invalid {key}: {value!r}")
        try:
            angle = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{metadata_item.path}: view {file_name!r} has invalid {key}: {value!r}"
            ) from exc
        if not math.isfinite(angle):
            raise ValueError(f"{metadata_item.path}: view {file_name!r} has invalid {key}: {value!r}")
        angles.append(angle)

    return metadata_item.case_name, jaw.lower(), angles[0], angles[1]


def optional_split_group(payload: dict[str, Any], path: Path, location: str) -> str | None:
    if "split_group" not in payload:
        return None
    value = payload["split_group"]
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{path}: {location} split_group must be a non-empty string")
    return value.strip()


def validate_case_split_groups(views: list[PreparedView]) -> None:
    groups_by_case: dict[tuple[Path, str], set[str]] = {}
    source_groups_by_case: dict[tuple[Path, str], set[str]] = {}
    for view in views:
        key = (view.source_dataset.resolve(), view.case_name)
        groups_by_case.setdefault(key, set()).add(view.split_group)
        source_groups_by_case.setdefault(key, set()).add(view.source_split_group)
    source_conflicts = [
        (source, case, groups)
        for (source, case), groups in source_groups_by_case.items()
        if len(groups) > 1
    ]
    if source_conflicts:
        source, case, groups = source_conflicts[0]
        raise ValueError(f"{source}: case_name {case!r} has multiple metadata split groups: {sorted(groups)}")
    conflicts = [(source, case, groups) for (source, case), groups in groups_by_case.items() if len(groups) > 1]
    if conflicts:
        source, case, groups = conflicts[0]
        raise ValueError(f"{source}: case_name {case!r} maps to multiple split groups: {sorted(groups)}")


def load_source_split_groups(source_dataset: Path, allowed_groups: set[str]) -> tuple[set[str], set[str]]:
    split_path = source_dataset / "train_val_test_split.json"
    if not split_path.exists():
        raise FileNotFoundError(f"Cannot reuse source split; manifest not found: {split_path}")
    payload = json.loads(split_path.read_text(encoding="utf-8"))
    train_key = "train_split_groups" if "train_split_groups" in payload else "train_case_names"
    val_key = "val_split_groups" if "val_split_groups" in payload else "val_case_names"
    train_groups = {str(x) for x in payload.get(train_key, [])}
    val_groups = {str(x) for x in payload.get(val_key, [])}
    if not train_groups and not val_groups:
        raise ValueError(f"Cannot reuse source split; no train/val case names in {split_path}")
    overlap = train_groups & val_groups
    if overlap:
        raise ValueError("Source split has overlapping train/val case names: " + ", ".join(sorted(overlap)[:20]))
    assigned = train_groups | val_groups
    missing = sorted(allowed_groups - assigned)
    if missing:
        raise ValueError(
            f"{split_path}: source split does not assign {len(missing)} available groups: "
            + ", ".join(missing[:20])
        )
    return train_groups & allowed_groups, val_groups & allowed_groups


def reuse_source_split_groups(
    *,
    source_paths: list[Path],
    views: list[PreparedView],
    conflict_policy: str,
) -> tuple[set[str], set[str], dict[str, Any]]:
    assignments: dict[str, dict[str, set[tuple[str, str]]]] = {}
    for source in source_paths:
        source_views = [view for view in views if view.source_dataset.resolve() == source.resolve()]
        allowed_source_groups = {view.source_split_group for view in source_views if not view.is_augmented}
        train_source_groups, val_source_groups = load_source_split_groups(source, allowed_source_groups)
        canonical_by_source_group: dict[str, set[str]] = {}
        for view in source_views:
            canonical_by_source_group.setdefault(view.source_split_group, set()).add(view.split_group)
        invalid = {group: values for group, values in canonical_by_source_group.items() if len(values) != 1}
        if invalid:
            group, values = next(iter(invalid.items()))
            raise ValueError(f"{source}: source split group {group!r} maps to multiple groups: {sorted(values)}")
        for source_group, canonical_values in canonical_by_source_group.items():
            canonical = next(iter(canonical_values))
            bucket = "train" if source_group in train_source_groups else "val"
            assignments.setdefault(canonical, {"train": set(), "val": set()})[bucket].add(
                (str(source.resolve()), source_group)
            )

    conflict_groups = sorted(group for group, value in assignments.items() if value["train"] and value["val"])
    if conflict_groups and conflict_policy == "error":
        raise ValueError(
            f"Source manifests assign {len(conflict_groups)} split groups to both train and val: "
            + ", ".join(conflict_groups[:20])
        )

    train_groups = {group for group, value in assignments.items() if value["train"]}
    val_groups = {group for group, value in assignments.items() if value["val"] and group not in train_groups}
    moved_val_entries = {
        (source, source_group)
        for group in conflict_groups
        for source, source_group in assignments[group]["val"]
    }
    moved_images = sorted(
        view.image_path.name
        for view in views
        if (str(view.source_dataset.resolve()), view.source_split_group) in moved_val_entries
    )
    conflicts = [
        {
            "split_group": group,
            "train_sources": [
                {"source_dataset": source, "source_split_group": source_group}
                for source, source_group in sorted(assignments[group]["train"])
            ],
            "val_sources": [
                {"source_dataset": source, "source_split_group": source_group}
                for source, source_group in sorted(assignments[group]["val"])
            ],
        }
        for group in conflict_groups
    ]
    repair = {
        "conflict_resolution": "val source groups are moved to train" if conflict_groups else None,
        "conflicts": conflicts,
        "moved_val_source_groups": [
            {"source_dataset": source, "source_split_group": source_group}
            for source, source_group in sorted(moved_val_entries)
        ],
        "moved_val_images": moved_images,
        "moved_images": [
            {
                "file_name": view.image_path.name,
                "source_dataset": str(view.source_dataset.resolve()),
                "source_split_group": view.source_split_group,
                "from_split": "val",
                "to_split": "train",
            }
            for view in sorted(views, key=lambda item: item.image_path.name)
            if (str(view.source_dataset.resolve()), view.source_split_group) in moved_val_entries
        ],
    }
    return train_groups, val_groups, repair


def empty_split_repair(conflict_policy: str) -> dict[str, Any]:
    return {
        "conflict_resolution": None,
        "conflicts": [],
        "moved_val_source_groups": [],
        "moved_val_images": [],
        "moved_images": [],
    }


def parse_prepared_image_name(file_name: str) -> tuple[str, str, float, float]:
    stem = Path(file_name).stem
    tokens = stem.split("_")
    jaw_index = next((i for i, token in enumerate(tokens) if token.lower() in {"upper", "lower"}), None)
    if jaw_index is None or jaw_index == 0:
        raise ValueError(f"Cannot parse case_name/jaw from prepared image name: {file_name}")
    if len(tokens) < jaw_index + 4:
        raise ValueError(f"Cannot parse phi/theta from prepared image name: {file_name}")
    try:
        phi = float(tokens[-2])
        theta = float(tokens[-1])
    except ValueError as exc:
        raise ValueError(f"Cannot parse phi/theta from prepared image name: {file_name}") from exc
    case_name = "_".join(tokens[:jaw_index])
    jaw = tokens[jaw_index].lower()
    return case_name, jaw, phi, theta


def select_views(
    views: list[PreparedView],
    *,
    policy: str,
    angles: list[dict[str, float]] | None,
    split: str,
) -> tuple[list[PreparedView], list[PreparedView]]:
    policy = policy.lower()
    if policy == "all_views":
        return views, []
    if policy == "base_only":
        selected = [v for v in views if not v.is_augmented]
    elif policy == "selected_angles":
        allowed = parse_angle_set(angles, split)
        selected = [v for v in views if v.angle_key in allowed]
    else:
        raise ValueError(f"Unsupported {split}_view_policy: {policy}")
    selected_ids = {id(v) for v in selected}
    skipped = [v for v in views if id(v) not in selected_ids]
    return selected, skipped


def parse_angle_set(value: list[dict[str, float]] | None, split: str) -> set[tuple[float, float]]:
    if not value:
        raise ValueError(f"{split}_angles must be non-empty when {split}_view_policy=selected_angles")
    out: set[tuple[float, float]] = set()
    for index, item in enumerate(value):
        if "phi" not in item or "theta" not in item:
            raise ValueError(f"{split}_angles[{index}] must contain phi and theta")
        out.add((_angle_key(float(item["phi"])), _angle_key(float(item["theta"]))))
    return out


def write_split_files(
    records: list[PreparedView],
    out_dataset: Path,
    split: str,
    link_mode: str,
    file_stats: dict[str, int],
) -> None:
    image_out = out_dataset / "images" / split
    label_out = out_dataset / "labels" / split
    image_out.mkdir(parents=True, exist_ok=True)
    label_out.mkdir(parents=True, exist_ok=True)
    seen_stems: set[str] = set()
    for record in records:
        stem = record.image_path.stem
        if stem in seen_stems:
            raise ValueError(
                f"{split}: duplicate output stem {stem}. "
                "Rename input files or keep duplicate cases out of the same output split."
            )
        seen_stems.add(stem)
        link_or_copy(record.image_path, image_out / record.image_path.name, link_mode, file_stats)
        link_or_copy(record.label_path, label_out / record.label_path.name, link_mode, file_stats)


def write_split_metadata(records: list[PreparedView], out_dataset: Path, split: str) -> int:
    """Write metadata case files containing only views selected into this split."""
    metadata_out = out_dataset / "metadata" / split
    metadata_out.mkdir(parents=True, exist_ok=True)
    by_case: dict[str, dict[str, Any]] = {}
    source_payload_cache: dict[Path, dict[str, Any]] = {}

    for record in records:
        case_payload = by_case.setdefault(
            record.case_name,
            {
                "case_name": record.case_name,
                "split_group": record.split_group,
                "split": split,
                "case_ids": [],
                "views": [],
            },
        )
        if case_payload["split_group"] != record.split_group:
            raise ValueError(f"{split}: case_name {record.case_name!r} maps to multiple output split groups")
        if record.metadata_path is not None:
            source_payload = source_payload_cache.get(record.metadata_path)
            if source_payload is None:
                source_payload = json.loads(record.metadata_path.read_text(encoding="utf-8"))
                if not isinstance(source_payload, dict):
                    raise ValueError(f"{record.metadata_path}: expected JSON object")
                source_payload_cache[record.metadata_path] = source_payload
            for case_id in source_payload.get("case_ids", []):
                if case_id not in case_payload["case_ids"]:
                    case_payload["case_ids"].append(case_id)

        view = (
            json.loads(json.dumps(record.metadata_view))
            if record.metadata_view is not None
            else {
                "jaw": record.jaw,
                "phi": record.phi,
                "theta": record.theta,
                "is_augmented": record.is_augmented,
                "instances": [],
            }
        )
        view["file_name"] = record.image_path.name
        view["split_group"] = record.split_group
        case_payload["views"].append(view)

    for case_name, payload in sorted(by_case.items()):
        payload["case_ids"] = sorted(payload["case_ids"])
        payload["views"].sort(
            key=lambda item: (
                str(item.get("jaw", "")),
                float(item.get("phi", 0.0)),
                float(item.get("theta", 0.0)),
                str(item.get("file_name", "")),
            )
        )
        (metadata_out / f"{case_name}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return len(by_case)


def link_or_copy(src: Path, dst: Path, link_mode: str, file_stats: dict[str, int]) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if link_mode == "copy":
        shutil.copy2(src, dst)
        file_stats["copied"] += 1
        return
    try:
        os.link(src, dst)
        file_stats["hardlinked"] += 1
    except OSError:
        shutil.copy2(src, dst)
        file_stats["copied"] += 1


def write_data_yaml(source_dataset: Path, out_dataset: Path) -> None:
    source_yaml = source_dataset / "data.yaml"
    if not source_yaml.exists():
        raise FileNotFoundError(f"Source data.yaml not found: {source_yaml}")
    payload = yaml.safe_load(source_yaml.read_text(encoding="utf-8")) or {}
    payload["path"] = str(out_dataset.resolve())
    payload["train"] = "images/train"
    payload["val"] = "images/val"
    payload.pop("test", None)
    with (out_dataset / "data.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=False, allow_unicode=True)


def write_split_manifest(
    *,
    out_path: Path,
    source_datasets: list[Path],
    train_split_groups: set[str],
    val_split_groups: set[str],
    train_records: list[PreparedView],
    val_records: list[PreparedView],
    skipped_train: list[PreparedView],
    skipped_val: list[PreparedView],
    train_view_policy: str,
    train_angles: list[dict[str, float]] | None,
    val_view_policy: str,
    val_angles: list[dict[str, float]] | None,
    reuse_source_split: bool,
    split_group_mode: str,
    split_conflict_policy: str,
    dropped_revision_case_names: list[str],
    dropped_revision_views: list[PreparedView],
) -> Path:
    payload = {
        "source_dataset": str(source_datasets[0]),
        "source_datasets": [str(path) for path in source_datasets],
        "split_group_key": "split_group",
        "split_group_mode": split_group_mode,
        "split_conflict_policy": split_conflict_policy,
        "case_revision_policy": "keep_lowest_numeric_suffix_per_family",
        "train_split_groups": sorted(train_split_groups),
        "val_split_groups": sorted(val_split_groups),
        "test_split_groups": [],
        "train_case_names": sorted(train_split_groups),
        "val_case_names": sorted(val_split_groups),
        "test_case_names": [],
        "train_view_policy": train_view_policy,
        "train_angles": train_angles,
        "val_view_policy": val_view_policy,
        "val_angles": val_angles,
        "reuse_source_split": reuse_source_split,
        "counts": {
            "train_cases": len(train_split_groups),
            "val_cases": len(val_split_groups),
            "train_split_groups": len(train_split_groups),
            "val_split_groups": len(val_split_groups),
            "test_cases": 0,
            "train_views": len(train_records),
            "val_views": len(val_records),
            "test_views": 0,
            "skipped_train_views": len(skipped_train),
            "skipped_val_views": len(skipped_val),
            "dropped_revision_cases": len(dropped_revision_case_names),
            "dropped_revision_views": len(dropped_revision_views),
        },
        "train_views_by_angle": count_by_angle(train_records),
        "val_views_by_angle": count_by_angle(val_records),
        "skipped_train_views_by_angle": count_by_angle(skipped_train),
        "skipped_val_views_by_angle": count_by_angle(skipped_val),
    }
    path = out_path / "train_val_test_split.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def count_by_angle(views: list[PreparedView]) -> dict[str, int]:
    out: dict[str, int] = {}
    for view in views:
        key = f"{_format_angle(view.phi)},{_format_angle(view.theta)}"
        out[key] = out.get(key, 0) + 1
    return dict(sorted(out.items()))


def _is_zero(value: float) -> bool:
    return abs(float(value)) < 1e-9


def _angle_key(value: float) -> float:
    value = float(value)
    return 0.0 if _is_zero(value) else value


def _format_angle(value: float) -> str:
    value = _angle_key(value)
    return str(int(value)) if float(value).is_integer() else str(value)

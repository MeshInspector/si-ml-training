from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
import yaml

from .rotated_validation import (
    YoloInstance,
    format_yolo_instances,
    parse_yolo_segmentation_label,
)

CONTRACTS = {
    "fit": "offline_roll_fit_v1",
    "fixed": "offline_roll_fixed_v1",
}
DEFAULT_TRAIN_ANGLES = (51, 103, 154, 206, 257, 309)
DEFAULT_UNSEEN_ANGLES = (26, 77, 129, 180, 231, 283, 334)


@dataclass(frozen=True)
class RotationSettings:
    canvas_mode: str
    contract_id: str
    train_angles: tuple[int, ...]
    unseen_angles: tuple[int, ...]
    border_value: int
    polygon_epsilon_px: float
    min_visible_area_px: int
    min_visible_fraction: float
    significant_component_area_px: int
    train_angles_by_domain: tuple[tuple[str, tuple[int, ...]], ...] = ()


def prepare_offline_rotation_dataset(
    config_or_path: str | Path | dict[str, Any], *, overwrite: bool | None = None
) -> dict[str, Any]:
    config, config_path = _load_config(config_or_path)
    source = _mapping(config, "source")
    rotation = _mapping(config, "rotation")
    quality = dict(config.get("quality") or {})
    output = Path(_required(config, "output_dir")).resolve()
    do_overwrite = bool(
        config.get("overwrite", False) if overwrite is None else overwrite
    )
    workers = int(config.get("workers", 1))
    if workers < 1:
        raise ValueError("workers must be >= 1")
    settings = _rotation_settings(rotation)
    domain_markers = _train_rotation_domain_markers(source, settings)

    passthrough_list = Path(_required(source, "passthrough_train_list")).resolve()
    val_base_list = Path(_required(source, "val_base_list")).resolve()
    training_val_value = source.get("training_validation_list")
    training_val_list = (
        Path(str(training_val_value)).resolve() if training_val_value else None
    )
    split_manifest = Path(_required(source, "split_manifest")).resolve()
    train_source_value = source.get("train_rotation_source_list")
    train_source_selector = source.get("train_rotation_source")
    if bool(train_source_value) == bool(train_source_selector):
        raise ValueError(
            "source must provide exactly one of train_rotation_source_list or "
            "train_rotation_source"
        )
    train_source_list = (
        Path(str(train_source_value)).resolve() if train_source_value else None
    )
    control_paths = [passthrough_list, val_base_list, split_manifest]
    if training_val_list is not None:
        control_paths.append(training_val_list)
    if train_source_list is not None:
        control_paths.append(train_source_list)
    for path in control_paths:
        if not path.is_file():
            raise FileNotFoundError(path)

    split_payload = json.loads(split_manifest.read_text(encoding="utf-8"))
    validation_records_path = _validation_records_path(
        split_payload, source.get("validation_records_key")
    )
    validation_metadata = _load_validation_metadata(validation_records_path)
    passthrough = _read_image_list(passthrough_list)
    train_sources = (
        _read_image_list(train_source_list)
        if train_source_list is not None
        else _select_train_rotation_sources(passthrough, train_source_selector)
    )
    val_sources = _read_image_list(val_base_list)
    training_validation = (
        _read_image_list(training_val_list)
        if training_val_list is not None
        else val_sources
    )
    if not set(train_sources).issubset(set(passthrough)):
        missing = sorted(set(train_sources) - set(passthrough))
        raise ValueError(
            "train_rotation_source_list must be a subset of passthrough_train_list; "
            f"first missing: {missing[:5]}"
        )
    if set(passthrough) & set(val_sources):
        raise ValueError("Train and validation image lists overlap")
    if set(passthrough) & set(training_validation):
        raise ValueError("Train and configured training-validation image lists overlap")
    _validate_image_labels([*passthrough, *val_sources, *training_validation])

    staging = output.with_name(f".{output.name}.tmp-{os.getpid()}")
    if staging.exists():
        shutil.rmtree(staging)
    if output.exists() and not do_overwrite:
        raise FileExistsError(f"Output exists: {output}; pass --overwrite")
    staging.mkdir(parents=True)

    work_items: list[tuple[str, Path, int, dict[str, Any]]] = []
    angles_by_domain = dict(settings.train_angles_by_domain)
    for source_path in train_sources:
        domain = (
            _train_source_domain(source_path, domain_markers)
            if angles_by_domain
            else None
        )
        train_angles = angles_by_domain.get(domain, settings.train_angles)
        work_items.extend(
            ("train", source_path, angle, {"domain": domain}) for angle in train_angles
        )
    all_val_angles = tuple(
        dict.fromkeys((*settings.train_angles, *settings.unseen_angles))
    )
    work_items.extend(
        ("val", source_path, angle, validation_metadata[str(source_path)])
        for source_path in val_sources
        for angle in all_val_angles
    )

    try:
        worker_items = [
            (kind, source_path, angle, metadata, staging, settings)
            for kind, source_path, angle, metadata in work_items
        ]
        records: list[dict[str, Any]] = []
        if workers == 1:
            for index, item in enumerate(worker_items, start=1):
                records.append(_process_rotation(item))
                _print_progress(index, len(worker_items))
        else:
            with ProcessPoolExecutor(max_workers=workers) as executor:
                futures = [
                    executor.submit(_process_rotation, item) for item in worker_items
                ]
                for index, future in enumerate(as_completed(futures), start=1):
                    records.append(future.result())
                    _print_progress(index, len(worker_items))
        records.sort(
            key=lambda item: (item["source_image"], item["angle"], item["kind"])
        )

        quality_failure_path = output.with_name(f"{output.name}.quality_failure.json")
        try:
            _enforce_rotation_quality(records, settings, quality)
        except ValueError as exc:
            min_affine_area = int(quality.get("min_affine_raster_area_px", 0))
            failure_payload = {
                "schema_version": 1,
                "output_dir": str(output),
                "rotation_contract_id": settings.contract_id,
                "error": str(exc),
                "serialization_roundtrip": _serialization_roundtrip_summary(records),
                "affine_raster_diagnostic": _distribution_summary(
                    value
                    for record in records
                    for value in record["affine_raster_ious"]
                ),
                "worst_affine_raster_instances": _worst_affine_raster_instances(
                    records, min_area_px=min_affine_area
                ),
                "clipping": _clipping_summary(records),
                "suspicious_records": [
                    {
                        "kind": record["kind"],
                        "source_image": record["source_image"],
                        "angle": record["angle"],
                        "suspicious_instances": record["suspicious_instances"],
                        "dropped_component_areas": record["dropped_component_areas"],
                    }
                    for record in records
                    if record["suspicious_instances"]
                ],
            }
            quality_failure_path.write_text(
                json.dumps(failure_payload, indent=2), encoding="utf-8"
            )
            # Preserve a complete expensive generation for diagnosis/recovery.
            # It is not published as output because it failed the configured gate.
            (staging / "augmentation_records.jsonl").write_text(
                "\n".join(json.dumps(record, sort_keys=True) for record in records)
                + "\n",
                encoding="utf-8",
            )
            (staging / "quality_failure.json").write_text(
                json.dumps(failure_payload, indent=2), encoding="utf-8"
            )
            (staging / "generation_config.yaml").write_text(
                yaml.safe_dump(config, sort_keys=True), encoding="utf-8"
            )
            failed_staging = output.with_name(f".{output.name}.quality-failed")
            if failed_staging.exists():
                shutil.rmtree(failed_staging)
            staging.replace(failed_staging)
            raise ValueError(f"{exc} Audit: {quality_failure_path}") from exc
        quality_failure_path.unlink(missing_ok=True)
        lists = _write_rotation_lists(
            staging=staging,
            final_output=output,
            passthrough=passthrough,
            val_sources=val_sources,
            training_validation=training_validation,
            records=records,
            settings=settings,
        )
        classes = _class_payload(Path(_required(source, "class_data_yaml")).resolve())
        _write_rotation_data_yamls(staging, output, lists, classes, settings)

        records_path = staging / "augmentation_records.jsonl"
        records_path.write_text(
            "\n".join(json.dumps(record, sort_keys=True) for record in records) + "\n",
            encoding="utf-8",
        )
        compatibility = _compatibility_report(
            config.get("compatibility_repro_root"), settings
        )
        if compatibility is not None:
            (staging / "compatibility_report.json").write_text(
                json.dumps(compatibility, indent=2), encoding="utf-8"
            )

        config_snapshot = staging / "generation_config.yaml"
        config_snapshot.write_text(
            yaml.safe_dump(config, sort_keys=True), encoding="utf-8"
        )

        class_data_yaml = Path(_required(source, "class_data_yaml")).resolve()
        source_control_files = {
            passthrough_list,
            val_base_list,
            split_manifest,
            validation_records_path,
            class_data_yaml,
        }
        if training_val_list is not None:
            source_control_files.add(training_val_list)
        if train_source_list is not None:
            source_control_files.add(train_source_list)
        source_control_files = sorted(source_control_files)

        source_files = sorted(
            {
                path
                for image in [*passthrough, *val_sources, *training_validation]
                for path in (image, _label_for_image(image))
            }
        )
        generated_files = sorted(path for path in staging.rglob("*") if path.is_file())
        manifest = {
            "schema_version": 3,
            "rotation_contract_id": settings.contract_id,
            "canvas_mode": settings.canvas_mode,
            "source": {
                "train_rotation_source_list": (
                    str(train_source_list) if train_source_list is not None else None
                ),
                "train_rotation_source": train_source_selector,
                "train_rotation_domain_markers": domain_markers or None,
                "train_rotation_sources_sha256": _path_list_sha256(train_sources),
                "passthrough_train_list": str(passthrough_list),
                "val_base_list": str(val_base_list),
                "training_validation_list": (
                    str(training_val_list) if training_val_list is not None else None
                ),
                "split_manifest": str(split_manifest),
                "split_manifest_sha256": _sha256_file(split_manifest),
                "validation_records_key": source.get("validation_records_key"),
                "validation_records_path": str(validation_records_path),
                "patient_assignments": _patient_assignments(split_payload),
            },
            "rotation": {
                "train_angles": list(settings.train_angles),
                "train_angles_by_domain": {
                    domain: list(angles)
                    for domain, angles in settings.train_angles_by_domain
                }
                or None,
                "offline_unseen_val_angles": list(settings.unseen_angles),
                "positive_direction": "clockwise",
                "border_value": settings.border_value,
                "image_interpolation": "linear",
                "mask_interpolation": "nearest",
                "polygon_epsilon_px": settings.polygon_epsilon_px,
                "min_visible_area_px": settings.min_visible_area_px,
                "min_visible_fraction": settings.min_visible_fraction,
                "source_center": "((width - 1) / 2, (height - 1) / 2)",
                "expanded_dimension_rounding": "ceil",
                "resize_coordinate_convention": "opencv_half_pixel",
            },
            "counts": {
                "passthrough_train_images": len(passthrough),
                "train_rotation_sources": len(train_sources),
                "validation_base_images": len(val_sources),
                "generated_train_images": sum(r["kind"] == "train" for r in records),
                "generated_train_images_by_domain": {
                    domain: sum(
                        record["kind"] == "train" and record.get("domain") == domain
                        for record in records
                    )
                    for domain, _angles in settings.train_angles_by_domain
                },
                "generated_validation_images": sum(r["kind"] == "val" for r in records),
                "records": len(records),
            },
            "serialization_roundtrip": _serialization_roundtrip_summary(records),
            "affine_raster_diagnostic": _distribution_summary(
                value for record in records for value in record["affine_raster_ious"]
            ),
            "clipping": _clipping_summary(records),
            "lists": lists,
            "hashes": {
                "config": {
                    "path": str(config_path) if config_path else None,
                    "sha256": (
                        _sha256_file(config_path)
                        if config_path
                        else _sha256_json(config)
                    ),
                },
                "generator": {
                    "path": str(Path(__file__).resolve()),
                    "sha256": _sha256_file(Path(__file__)),
                },
                "source_control_files": _file_hash_manifest(source_control_files),
                "source_files": _file_hash_manifest(source_files),
                "generated_files": _file_hash_manifest(generated_files, root=staging),
            },
            "environment": {
                "python": platform.python_version(),
                "opencv": cv2.__version__,
                "numpy": np.__version__,
                **_git_state(Path(__file__).resolve().parent),
            },
            "compatibility_report": compatibility,
        }
        manifest_path = staging / "augmentation_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        if output.exists():
            shutil.rmtree(output)
        staging.replace(output)
        return {
            "output_dir": str(output),
            "manifest_path": str(output / "augmentation_manifest.json"),
            "rotation_contract_id": settings.contract_id,
            "counts": manifest["counts"],
            "serialization_roundtrip": manifest["serialization_roundtrip"],
            "affine_raster_diagnostic": manifest["affine_raster_diagnostic"],
        }
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def verify_offline_rotation_dataset(
    config_or_path: str | Path | dict[str, Any], *, mode: str = "full"
) -> dict[str, Any]:
    config, config_path = _load_config(config_or_path)
    output = Path(_required(config, "output_dir")).resolve()
    expected_contract = _rotation_settings(_mapping(config, "rotation")).contract_id
    result = verify_offline_rotation_output(
        output, expected_contract=expected_contract, mode=mode
    )
    expected_config_hash = (
        _sha256_file(config_path) if config_path else _sha256_json(config)
    )
    manifest = json.loads(
        (output / "augmentation_manifest.json").read_text(encoding="utf-8")
    )
    if manifest["hashes"]["config"]["sha256"] != expected_config_hash:
        raise ValueError("Generation config does not match augmentation manifest")
    return result


def verify_offline_rotation_output(
    output_dir: str | Path,
    *,
    expected_contract: str,
    mode: str = "full",
) -> dict[str, Any]:
    output = Path(output_dir).resolve()
    manifest_path = output / "augmentation_manifest.json"
    if mode not in {"fast", "full"}:
        raise ValueError("verify mode must be fast or full")
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("rotation_contract_id") != expected_contract:
        raise ValueError(
            f"Rotation contract mismatch: expected {expected_contract}, "
            f"found {manifest.get('rotation_contract_id')}"
        )
    checked = 0
    if int(manifest.get("schema_version", 0)) < 3:
        raise ValueError("Rotation dataset manifest is too old; regenerate the dataset")
    for category, root in (
        ("source_control_files", None),
        ("source_files", None),
        ("generated_files", output),
    ):
        for key, info in manifest["hashes"][category].items():
            path = Path(key) if root is None else root / key
            if not path.is_file():
                raise FileNotFoundError(path)
            if int(info["size"]) != path.stat().st_size:
                raise ValueError(f"Size mismatch: {path}")
            if mode == "full" and info["sha256"] != _sha256_file(path):
                raise ValueError(f"SHA256 mismatch: {path}")
            checked += 1
    generator = manifest["hashes"]["generator"]
    generator_path = Path(generator["path"])
    if not generator_path.is_file():
        raise FileNotFoundError(generator_path)
    if mode == "full" and generator["sha256"] != _sha256_file(generator_path):
        raise ValueError(f"Generator SHA256 mismatch: {generator_path}")
    config_info = manifest["hashes"]["config"]
    if config_info.get("path"):
        config_path = Path(config_info["path"])
        if not config_path.is_file():
            raise FileNotFoundError(config_path)
        if mode == "full" and config_info["sha256"] != _sha256_file(config_path):
            raise ValueError(f"Generation config SHA256 mismatch: {config_path}")
    checked += 1 + int(bool(config_info.get("path")))
    return {
        "output_dir": str(output),
        "rotation_contract_id": expected_contract,
        "mode": mode,
        "checked_files": checked,
        "valid": True,
    }


def fit_geometry(width: int, height: int, angle: float) -> dict[str, Any]:
    radians = math.radians(angle)
    cos_value = _snap_unit_interval(abs(math.cos(radians)))
    sin_value = _snap_unit_interval(abs(math.sin(radians)))
    expanded_width = int(math.ceil(width * cos_value + height * sin_value))
    expanded_height = int(math.ceil(height * cos_value + width * sin_value))
    source_center = ((width - 1) / 2.0, (height - 1) / 2.0)
    expanded_center = ((expanded_width - 1) / 2.0, (expanded_height - 1) / 2.0)
    matrix = cv2.getRotationMatrix2D(source_center, -float(angle), 1.0)
    matrix[0, 2] += expanded_center[0] - source_center[0]
    matrix[1, 2] += expanded_center[1] - source_center[1]
    return {
        "source_center": source_center,
        "expanded_size": (expanded_width, expanded_height),
        "expanded_center": expanded_center,
        "matrix": matrix,
    }


def _snap_unit_interval(value: float, *, tolerance: float = 1e-12) -> float:
    if abs(value) <= tolerance:
        return 0.0
    if abs(value - 1.0) <= tolerance:
        return 1.0
    return value


def transform_fit_polygon(
    polygon: np.ndarray, width: int, height: int, angle: float
) -> tuple[np.ndarray, dict[str, Any]]:
    geometry = fit_geometry(width, height, angle)
    points = polygon.astype(np.float64).copy()
    points[:, 0] *= width
    points[:, 1] *= height
    homogeneous = np.column_stack([points, np.ones(len(points))])
    expanded = homogeneous @ geometry["matrix"].T
    expanded_width, expanded_height = geometry["expanded_size"]
    transformed = np.empty_like(expanded)
    transformed[:, 0] = (expanded[:, 0] + 0.5) * width / expanded_width - 0.5
    transformed[:, 1] = (expanded[:, 1] + 0.5) * height / expanded_height - 0.5
    transformed[:, 0] /= width
    transformed[:, 1] /= height
    return np.clip(transformed.astype(np.float32), 0.0, 1.0), geometry


def _process_rotation(
    item: tuple[str, Path, int, dict[str, Any], Path, RotationSettings],
) -> dict[str, Any]:
    kind, source_image, angle, metadata, staging, settings = item
    source_label = _label_for_image(source_image)
    image = cv2.imread(str(source_image), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Failed to read image: {source_image}")
    height, width = image.shape[:2]
    instances = parse_yolo_segmentation_label(source_label)
    relative = _source_relative_path(source_image)
    suffix = f"__roll_p{angle:03d}"
    output_relative = relative.with_name(f"{relative.stem}{suffix}.png")
    output_image = staging / "images" / f"{kind}_rotated" / output_relative
    output_label = (
        staging / "labels" / f"{kind}_rotated" / output_relative.with_suffix(".txt")
    )
    output_image.parent.mkdir(parents=True, exist_ok=True)
    output_label.parent.mkdir(parents=True, exist_ok=True)

    if settings.canvas_mode == "fit":
        rotated_image, rotated_instances, details = _rotate_fit(
            image, instances, angle, settings
        )
    else:
        rotated_image, rotated_instances, details = _rotate_fixed(
            image, instances, angle, settings
        )
    if not cv2.imwrite(str(output_image), rotated_image):
        raise IOError(f"Failed to write image: {output_image}")
    output_label.write_text(format_yolo_instances(rotated_instances), encoding="utf-8")
    return {
        "kind": kind,
        "source_image": str(source_image),
        "source_label": str(source_label),
        "angle": angle,
        "rotation_contract_id": settings.contract_id,
        "output_image": str(output_image.relative_to(staging)),
        "output_label": str(output_label.relative_to(staging)),
        "width": width,
        "height": height,
        "patient_id": metadata.get("patient_id"),
        "domain": metadata.get("domain"),
        "case_name": metadata.get("case_name"),
        "jaw": metadata.get("jaw"),
        **details,
    }


def _rotate_fit(
    image: np.ndarray,
    instances: list[YoloInstance],
    angle: int,
    settings: RotationSettings,
) -> tuple[np.ndarray, list[YoloInstance], dict[str, Any]]:
    height, width = image.shape[:2]
    geometry = fit_geometry(width, height, angle)
    expanded_size = geometry["expanded_size"]
    expanded = cv2.warpAffine(
        image,
        geometry["matrix"],
        expanded_size,
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=_image_border_value(image, settings.border_value),
    )
    rotated_image = cv2.resize(
        expanded, (width, height), interpolation=cv2.INTER_LINEAR
    )
    transformed_instances: list[YoloInstance] = []
    serialization_ious: list[float] = []
    affine_raster_ious: list[float] = []
    source_mask_areas: list[int] = []
    for instance in instances:
        transformed, _ = transform_fit_polygon(instance.polygon, width, height, angle)
        transformed_instances.append(YoloInstance(instance.class_id, transformed))
        serialized = np.asarray(
            [float(f"{float(value):.8f}") for value in transformed.reshape(-1)],
            dtype=np.float32,
        ).reshape(-1, 2)
        serialization_ious.append(
            _mask_iou(
                _polygon_mask(transformed, width, height),
                _polygon_mask(serialized, width, height),
            )
        )
        source_mask = _polygon_mask(instance.polygon, width, height)
        source_mask_areas.append(int(np.count_nonzero(source_mask)))
        expected = _warp_source_mask_fit(source_mask, geometry, width, height)
        actual = _polygon_mask(transformed, width, height)
        affine_raster_ious.append(_mask_iou(expected, actual))
    return (
        rotated_image,
        transformed_instances,
        {
            "source_instances": len(instances),
            "kept_instances": len(transformed_instances),
            "dropped_instances": 0,
            "suspicious_instances": 0,
            "serialization_roundtrip_ious": serialization_ious,
            "affine_raster_ious": affine_raster_ious,
            "source_mask_areas": source_mask_areas,
            "source_class_ids": [instance.class_id for instance in instances],
            "dropped_component_areas": [],
            "kept_source_indices": list(range(len(instances))),
            "geometry": _json_geometry(geometry),
        },
    )


def _rotate_fixed(
    image: np.ndarray,
    instances: list[YoloInstance],
    angle: int,
    settings: RotationSettings,
) -> tuple[np.ndarray, list[YoloInstance], dict[str, Any]]:
    height, width = image.shape[:2]
    center = ((width - 1) / 2.0, (height - 1) / 2.0)
    matrix = cv2.getRotationMatrix2D(center, -float(angle), 1.0)
    rotated_image = cv2.warpAffine(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=_image_border_value(image, settings.border_value),
    )
    expanded_geometry = fit_geometry(width, height, angle)
    output_instances: list[YoloInstance] = []
    dropped_components: list[int] = []
    suspicious = 0
    dropped_instances = 0
    kept_source_indices: list[int] = []
    for source_index, instance in enumerate(instances):
        source_mask = _polygon_mask(instance.polygon, width, height)
        full_mask = cv2.warpAffine(
            source_mask,
            expanded_geometry["matrix"],
            expanded_geometry["expanded_size"],
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        visible_mask = cv2.warpAffine(
            source_mask,
            matrix,
            (width, height),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        full_area = int(np.count_nonzero(full_mask))
        visible_area = int(np.count_nonzero(visible_mask))
        visible_fraction = visible_area / full_area if full_area else 0.0
        contours, _ = cv2.findContours(
            visible_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
        )
        contours = [c for c in contours if len(c) >= 3 and cv2.contourArea(c) > 0]
        component_areas = sorted(
            (int(round(cv2.contourArea(contour))) for contour in contours), reverse=True
        )
        if (
            len(
                [
                    area
                    for area in component_areas
                    if area >= settings.significant_component_area_px
                ]
            )
            > 1
        ):
            suspicious += 1
        if (
            visible_area < settings.min_visible_area_px
            or visible_fraction < settings.min_visible_fraction
            or not contours
        ):
            dropped_instances += 1
            dropped_components.extend(component_areas)
            continue
        contour = max(contours, key=cv2.contourArea)
        dropped_components.extend(
            int(round(cv2.contourArea(value)))
            for value in contours
            if value is not contour
        )
        if settings.polygon_epsilon_px > 0:
            contour = cv2.approxPolyDP(contour, settings.polygon_epsilon_px, True)
        polygon = contour[:, 0, :].astype(np.float32)
        polygon[:, 0] /= width
        polygon[:, 1] /= height
        output_instances.append(
            YoloInstance(instance.class_id, np.clip(polygon, 0.0, 1.0))
        )
        kept_source_indices.append(source_index)
    return (
        rotated_image,
        output_instances,
        {
            "source_instances": len(instances),
            "kept_instances": len(output_instances),
            "dropped_instances": dropped_instances,
            "suspicious_instances": suspicious,
            "serialization_roundtrip_ious": [],
            "affine_raster_ious": [],
            "dropped_component_areas": dropped_components,
            "kept_source_indices": kept_source_indices,
            "geometry": {
                "source_center": list(center),
                "matrix": matrix.tolist(),
                "expanded_reference": _json_geometry(expanded_geometry),
            },
        },
    )


def _rotation_settings(config: dict[str, Any]) -> RotationSettings:
    mode = str(config.get("canvas_mode") or "").strip().lower()
    if mode not in CONTRACTS:
        raise ValueError(f"rotation.canvas_mode must be one of {sorted(CONTRACTS)}")
    contract = str(config.get("contract_id") or CONTRACTS[mode])
    if contract != CONTRACTS[mode]:
        raise ValueError(
            f"Contract {contract!r} does not match canvas_mode={mode!r}; expected {CONTRACTS[mode]!r}"
        )
    border = int(config.get("border_value", 0))
    if not 0 <= border <= 255:
        raise ValueError("rotation.border_value must be in [0, 255]")
    direction = str(config.get("positive_direction", "clockwise")).strip().lower()
    if direction != "clockwise":
        raise ValueError(
            "rotation.positive_direction currently supports only 'clockwise'"
        )
    image_interpolation = (
        str(config.get("image_interpolation", "linear")).strip().lower()
    )
    if image_interpolation != "linear":
        raise ValueError(
            "rotation.image_interpolation currently supports only 'linear'"
        )
    mask_interpolation = (
        str(config.get("mask_interpolation", "nearest")).strip().lower()
    )
    if mask_interpolation != "nearest":
        raise ValueError(
            "rotation.mask_interpolation currently supports only 'nearest'"
        )
    raw_angles_by_domain = config.get("train_angles_by_domain")
    if raw_angles_by_domain is not None:
        if config.get("train_angles") is not None:
            raise ValueError(
                "rotation must provide either train_angles or "
                "train_angles_by_domain, not both"
            )
        if not isinstance(raw_angles_by_domain, dict) or not raw_angles_by_domain:
            raise ValueError(
                "rotation.train_angles_by_domain must be a non-empty mapping"
            )
        train_angles_by_domain = tuple(
            sorted(
                (
                    str(domain).strip().lower(),
                    _angles(values),
                )
                for domain, values in raw_angles_by_domain.items()
            )
        )
        if any(not domain for domain, _values in train_angles_by_domain):
            raise ValueError("rotation.train_angles_by_domain has an empty domain")
        train_angles = tuple(
            sorted(
                {
                    angle
                    for _domain, domain_angles in train_angles_by_domain
                    for angle in domain_angles
                }
            )
        )
    else:
        train_angles_by_domain = ()
        train_angles = _angles(config.get("train_angles", DEFAULT_TRAIN_ANGLES))
    unseen_angles = _angles(
        config.get("offline_unseen_val_angles", DEFAULT_UNSEEN_ANGLES)
    )
    overlap = set(train_angles) & set(unseen_angles)
    if overlap:
        raise ValueError(
            "rotation.train_angles and rotation.offline_unseen_val_angles "
            f"must be disjoint; overlap={sorted(overlap)}"
        )
    polygon_epsilon = float(config.get("polygon_epsilon_px", 0.0))
    min_visible_area = int(config.get("min_visible_area_px", 32))
    min_visible_fraction = float(config.get("min_visible_fraction", 0.01))
    significant_component_area = int(config.get("significant_component_area_px", 32))
    if polygon_epsilon < 0:
        raise ValueError("rotation.polygon_epsilon_px must be >= 0")
    if min_visible_area < 0:
        raise ValueError("rotation.min_visible_area_px must be >= 0")
    if not 0.0 <= min_visible_fraction <= 1.0:
        raise ValueError("rotation.min_visible_fraction must be in [0, 1]")
    if significant_component_area < 1:
        raise ValueError("rotation.significant_component_area_px must be >= 1")
    return RotationSettings(
        canvas_mode=mode,
        contract_id=contract,
        train_angles=train_angles,
        unseen_angles=unseen_angles,
        border_value=border,
        polygon_epsilon_px=polygon_epsilon,
        min_visible_area_px=min_visible_area,
        min_visible_fraction=min_visible_fraction,
        significant_component_area_px=significant_component_area,
        train_angles_by_domain=train_angles_by_domain,
    )


def _train_rotation_domain_markers(
    source: dict[str, Any], settings: RotationSettings
) -> dict[str, str]:
    raw = source.get("train_rotation_domain_markers")
    if not settings.train_angles_by_domain:
        if raw is not None:
            raise ValueError(
                "source.train_rotation_domain_markers requires "
                "rotation.train_angles_by_domain"
            )
        return {}
    if not isinstance(raw, dict) or not raw:
        raise ValueError(
            "source.train_rotation_domain_markers must map every configured "
            "train domain to a path substring"
        )
    markers = {
        str(domain).strip().lower(): str(marker) for domain, marker in raw.items()
    }
    expected = {domain for domain, _angles in settings.train_angles_by_domain}
    if set(markers) != expected:
        raise ValueError(
            "train rotation domain marker mismatch: "
            f"expected={sorted(expected)}, actual={sorted(markers)}"
        )
    if any(not marker for marker in markers.values()):
        raise ValueError("train rotation domain markers must be non-empty")
    return markers


def _train_source_domain(path: Path, markers: dict[str, str]) -> str:
    matches = [domain for domain, marker in markers.items() if marker in str(path)]
    if len(matches) != 1:
        raise ValueError(
            f"Train rotation source {path} matched {matches}; expected exactly one "
            "configured domain marker"
        )
    return matches[0]


def _write_rotation_lists(
    *,
    staging: Path,
    final_output: Path,
    passthrough: list[Path],
    val_sources: list[Path],
    training_validation: list[Path],
    records: list[dict[str, Any]],
    settings: RotationSettings,
) -> dict[str, dict[str, Any]]:
    lists_dir = staging / "lists"
    lists_dir.mkdir(parents=True, exist_ok=True)

    def final_generated(record: dict[str, Any]) -> Path:
        return final_output / record["output_image"]

    train_generated = [
        final_generated(record) for record in records if record["kind"] == "train"
    ]
    entries: dict[str, list[Path]] = {
        "train": sorted([*passthrough, *train_generated]),
        "val_base": sorted(val_sources),
        "train_validation": sorted(training_validation),
    }
    for angle in settings.train_angles:
        entries[f"val_train_roll_{angle:03d}"] = sorted(
            final_generated(record)
            for record in records
            if record["kind"] == "val" and record["angle"] == angle
        )
    for angle in settings.unseen_angles:
        entries[f"val_offline_unseen_roll_{angle:03d}"] = sorted(
            final_generated(record)
            for record in records
            if record["kind"] == "val" and record["angle"] == angle
        )
    entries["val_base_and_all_rolls"] = sorted(
        [
            *val_sources,
            *(final_generated(record) for record in records if record["kind"] == "val"),
        ]
    )
    manifest: dict[str, dict[str, Any]] = {}
    for name, paths in entries.items():
        text = "\n".join(str(path) for path in paths) + ("\n" if paths else "")
        list_path = lists_dir / f"{name}.txt"
        list_path.write_text(text, encoding="utf-8")
        manifest[name] = {
            "path": str(final_output / "lists" / f"{name}.txt"),
            "images": len(paths),
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        }
    return manifest


def _write_rotation_data_yamls(
    staging: Path,
    final_output: Path,
    lists: dict[str, dict[str, Any]],
    classes: dict[str, Any],
    settings: RotationSettings,
) -> None:
    data_dir = staging / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    def write(name: str, val_name: str) -> None:
        payload = {
            "path": str(Path.cwd().resolve()),
            "train": lists["train"]["path"],
            "val": lists[val_name]["path"],
            "rotation_contract_id": settings.contract_id,
            **classes,
        }
        (data_dir / f"{name}.yaml").write_text(
            yaml.safe_dump(payload, sort_keys=False), encoding="utf-8"
        )

    write("train", "train_validation")
    for name in lists:
        if name.startswith("val_"):
            write(name, name)


def _enforce_rotation_quality(
    records: list[dict[str, Any]], settings: RotationSettings, quality: dict[str, Any]
) -> None:
    suspicious = sum(record["suspicious_instances"] for record in records)
    max_suspicious = int(quality.get("max_suspicious_instances", 0))
    if max_suspicious < 0:
        raise ValueError("quality.max_suspicious_instances must be >= 0")
    if suspicious > max_suspicious:
        raise ValueError(
            "Fixed-mask component quality failed: "
            f"suspicious_instances={suspicious}, allowed={max_suspicious}. "
            "Set quality.max_suspicious_instances explicitly to override."
        )
    if settings.canvas_mode != "fit":
        return
    serialization_values = np.asarray(
        [
            value
            for record in records
            for value in record["serialization_roundtrip_ious"]
        ],
        dtype=np.float64,
    )
    affine_values = np.asarray(
        [value for record in records for value in record["affine_raster_ious"]],
        dtype=np.float64,
    )
    affine_source_areas = np.asarray(
        [area for record in records for area in record.get("source_mask_areas", [])],
        dtype=np.int64,
    )
    if not len(serialization_values):
        return
    serialization_limits = {
        "minimum": _iou_limit(quality, "min_serialization_iou", 0.999999),
        "p1": _iou_limit(quality, "p1_serialization_iou", 0.999999),
        "median": _iou_limit(quality, "median_serialization_iou", 0.999999),
    }
    serialization_actual = {
        "minimum": float(serialization_values.min()),
        "p1": float(np.percentile(serialization_values, 1)),
        "median": float(np.median(serialization_values)),
    }
    failed = [
        name
        for name in serialization_limits
        if serialization_actual[name] + 1e-12 < serialization_limits[name]
    ]
    if failed:
        raise ValueError(
            "Fit serialization quality failed: "
            f"actual={serialization_actual}, required={serialization_limits}"
        )
    if not len(affine_values):
        raise ValueError("Fit affine-raster quality has no measurements")
    min_affine_area = int(quality.get("min_affine_raster_area_px", 0))
    if min_affine_area < 0:
        raise ValueError("quality.min_affine_raster_area_px must be >= 0")
    if len(affine_source_areas) != len(affine_values):
        raise ValueError("Fit affine-raster quality has inconsistent area measurements")
    affine_values_for_min = affine_values[affine_source_areas >= min_affine_area]
    if not len(affine_values_for_min):
        raise ValueError(
            "Fit affine-raster quality has no measurements at or above "
            f"min_affine_raster_area_px={min_affine_area}"
        )
    # This diagnostic compares a vector affine transform with a nearest-neighbor
    # warp of an already rasterized mask. One-pixel boundary disagreement is
    # expected, so these limits are calibrated below the serialization gate.
    affine_limits = {
        "minimum": _iou_limit(quality, "min_affine_raster_iou", 0.90),
        "p1": _iou_limit(quality, "p1_affine_raster_iou", 0.95),
        "median": _iou_limit(quality, "median_affine_raster_iou", 0.97),
    }
    affine_actual = {
        "minimum": float(affine_values_for_min.min()),
        "p1": float(np.percentile(affine_values, 1)),
        "median": float(np.median(affine_values)),
        "minimum_area_px": min_affine_area,
    }
    failed = [
        name
        for name in affine_limits
        if affine_actual[name] + 1e-12 < affine_limits[name]
    ]
    if failed:
        raise ValueError(
            "Fit affine-raster quality failed: "
            f"actual={affine_actual}, required={affine_limits}"
        )


def _iou_limit(quality: dict[str, Any], key: str, default: float) -> float:
    value = float(quality.get(key, default))
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"quality.{key} must be in [0, 1]")
    return value


def _compatibility_report(
    root_value: Any, settings: RotationSettings
) -> dict[str, Any] | None:
    if not root_value:
        return None
    root = Path(str(root_value)).resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    case_reports = []
    for case_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        source_path = case_dir / "hm_base.png"
        if not source_path.is_file():
            continue
        source = cv2.imread(str(source_path), cv2.IMREAD_UNCHANGED)
        if source is None:
            raise ValueError(f"Failed to read compatibility source: {source_path}")
        angle_metrics = []
        for angle in settings.train_angles:
            expected_path = case_dir / f"hm_r{angle}.png"
            if not expected_path.is_file():
                continue
            expected = cv2.imread(str(expected_path), cv2.IMREAD_UNCHANGED)
            generated = _rotate_image_only(source, angle, settings)
            if expected is None or expected.shape != generated.shape:
                raise ValueError(f"Invalid compatibility image: {expected_path}")
            expected_gray = _gray(expected)
            generated_gray = _gray(generated)
            difference = np.abs(
                expected_gray.astype(np.float32) - generated_gray.astype(np.float32)
            )
            correlation = float(
                np.corrcoef(expected_gray.ravel(), generated_gray.ravel())[0, 1]
            )
            expected_mask = expected_gray > 0
            generated_mask = generated_gray > 0
            angle_metrics.append(
                {
                    "angle": angle,
                    "mad": float(difference.mean()),
                    "correlation": correlation,
                    "silhouette_iou": _mask_iou(expected_mask, generated_mask),
                }
            )
        case_reports.append({"case": case_dir.name, "angles": angle_metrics})
    golden = next(
        (item for item in case_reports if item["case"] == "54499-PN-upperjaw_ply"), None
    )
    golden_pass = bool(
        golden
        and len(golden["angles"]) == len(settings.train_angles)
        and all(
            row["mad"] <= 2.0
            and row["correlation"] >= 0.98
            and row["silhouette_iou"] >= 0.97
            for row in golden["angles"]
        )
    )
    if settings.canvas_mode == "fit" and not golden_pass:
        raise ValueError("Golden compatibility check failed for 54499-PN-upperjaw_ply")
    return {
        "golden_case": "54499-PN-upperjaw_ply",
        "golden_thresholds": {
            "mad_max": 2.0,
            "correlation_min": 0.98,
            "silhouette_iou_min": 0.97,
        },
        "golden_pass": golden_pass,
        "global_gate": False,
        "cases": case_reports,
    }


def _rotate_image_only(
    image: np.ndarray, angle: int, settings: RotationSettings
) -> np.ndarray:
    height, width = image.shape[:2]
    if settings.canvas_mode == "fit":
        geometry = fit_geometry(width, height, angle)
        expanded = cv2.warpAffine(
            image,
            geometry["matrix"],
            geometry["expanded_size"],
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=_image_border_value(image, settings.border_value),
        )
        return cv2.resize(expanded, (width, height), interpolation=cv2.INTER_LINEAR)
    matrix = cv2.getRotationMatrix2D(
        ((width - 1) / 2.0, (height - 1) / 2.0), -float(angle), 1.0
    )
    return cv2.warpAffine(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=_image_border_value(image, settings.border_value),
    )


def _serialization_roundtrip_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    return _distribution_summary(
        value for record in records for value in record["serialization_roundtrip_ious"]
    )


def _distribution_summary(values: Iterable[float]) -> dict[str, Any]:
    values = list(values)
    if not values:
        return {"instances": 0, "minimum": None, "p1": None, "median": None}
    array = np.asarray(values)
    return {
        "instances": len(values),
        "minimum": float(array.min()),
        "p1": float(np.percentile(array, 1)),
        "median": float(np.median(array)),
    }


def _clipping_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "dropped_instances": sum(record["dropped_instances"] for record in records),
        "suspicious_instances": sum(
            record["suspicious_instances"] for record in records
        ),
        "dropped_component_areas": [
            area for record in records for area in record["dropped_component_areas"]
        ],
    }


def _worst_affine_raster_instances(
    records: list[dict[str, Any]], *, min_area_px: int, limit: int = 20
) -> list[dict[str, Any]]:
    """Return the lowest-IoU qualifying instances with source provenance."""
    rows: list[dict[str, Any]] = []
    for record in records:
        values = record.get("affine_raster_ious", [])
        areas = record.get("source_mask_areas", [])
        class_ids = record.get("source_class_ids", [])
        for index, (value, area) in enumerate(zip(values, areas)):
            if int(area) < min_area_px:
                continue
            rows.append(
                {
                    "iou": float(value),
                    "source_area_px": int(area),
                    "instance_index": index,
                    "class_id": (
                        int(class_ids[index]) if index < len(class_ids) else None
                    ),
                    "kind": record["kind"],
                    "source_image": record["source_image"],
                    "angle": record["angle"],
                }
            )
    return sorted(
        rows,
        key=lambda row: (
            row["iou"],
            row["source_image"],
            row["angle"],
            row["instance_index"],
        ),
    )[:limit]


def _polygon_mask(polygon: np.ndarray, width: int, height: int) -> np.ndarray:
    points = polygon.astype(np.float64).copy()
    points[:, 0] *= width
    points[:, 1] *= height
    points = np.rint(points).astype(np.int32)
    points[:, 0] = np.clip(points[:, 0], 0, width - 1)
    points[:, 1] = np.clip(points[:, 1], 0, height - 1)
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [points], 1)
    return mask


def _warp_source_mask_fit(
    mask: np.ndarray, geometry: dict[str, Any], width: int, height: int
) -> np.ndarray:
    expanded = cv2.warpAffine(
        mask,
        geometry["matrix"],
        geometry["expanded_size"],
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return cv2.resize(expanded, (width, height), interpolation=cv2.INTER_NEAREST)


def _mask_iou(left: np.ndarray, right: np.ndarray) -> float:
    left_bool = left.astype(bool)
    right_bool = right.astype(bool)
    union = int(np.count_nonzero(left_bool | right_bool))
    if not union:
        return 1.0
    return float(np.count_nonzero(left_bool & right_bool) / union)


def _image_border_value(image: np.ndarray, value: int) -> int | tuple[int, ...]:
    if image.ndim == 2:
        return value
    return tuple([value] * image.shape[2])


def _gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _json_geometry(geometry: dict[str, Any]) -> dict[str, Any]:
    return {
        "source_center": list(geometry["source_center"]),
        "expanded_size": list(geometry["expanded_size"]),
        "expanded_center": list(geometry["expanded_center"]),
        "matrix": geometry["matrix"].tolist(),
    }


def _source_relative_path(path: Path) -> Path:
    parts = path.parts
    image_indices = [index for index, part in enumerate(parts) if part == "images"]
    if not image_indices:
        raise ValueError(f"Image path has no images component: {path}")
    return Path(*parts[image_indices[-1] + 1 :])


def _label_for_image(path: Path) -> Path:
    parts = list(path.parts)
    image_indices = [index for index, part in enumerate(parts) if part == "images"]
    if not image_indices:
        raise ValueError(f"Image path has no images component: {path}")
    parts[image_indices[-1]] = "labels"
    return Path(*parts).with_suffix(".txt")


def _validate_image_labels(images: Iterable[Path]) -> None:
    for image in images:
        if not image.is_file():
            raise FileNotFoundError(image)
        label = _label_for_image(image)
        if not label.is_file():
            raise FileNotFoundError(label)


def _read_image_list(path: Path) -> list[Path]:
    values = [
        Path(line.strip()).resolve()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(values) != len(set(values)):
        raise ValueError(f"Duplicate image paths in {path}")
    return sorted(values)


def _select_train_rotation_sources(
    passthrough: list[Path], selector: Any
) -> list[Path]:
    if not isinstance(selector, dict):
        raise ValueError("source.train_rotation_source must be a mapping")
    mode = str(selector.get("mode", "")).strip().lower()
    if mode != "filename_suffix":
        raise ValueError(
            "source.train_rotation_source.mode currently supports only filename_suffix"
        )
    suffix = str(selector.get("suffix", "")).strip()
    if not suffix:
        raise ValueError("source.train_rotation_source.suffix must be non-empty")
    selected = sorted(path for path in passthrough if path.name.endswith(suffix))
    if not selected:
        raise ValueError(f"No passthrough images match filename suffix {suffix!r}")
    expected = selector.get("expected_images")
    if expected is not None and len(selected) != int(expected):
        raise ValueError(
            f"Expected {expected} train rotation sources matching {suffix!r}, "
            f"got {len(selected)}"
        )
    return selected


def _validation_records_path(split_payload: dict[str, Any], key: Any = None) -> Path:
    entries = split_payload.get("validation_records") or {}
    if key is None:
        entry = entries
    else:
        if not isinstance(entries, dict) or str(key) not in entries:
            raise ValueError(
                f"Split manifest does not provide validation_records.{key}"
            )
        entry = entries[str(key)]
    path_value = entry.get("path") if isinstance(entry, dict) else None
    if not path_value:
        suffix = f".{key}" if key is not None else ""
        raise ValueError(
            f"Split manifest does not provide validation_records{suffix}.path"
        )
    path = Path(str(path_value)).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _load_validation_metadata(path: Path) -> dict[str, dict[str, Any]]:
    records = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    result = {str(Path(record["image_path"]).resolve()): record for record in records}
    if len(result) != len(records):
        raise ValueError(f"Duplicate validation image metadata in {path}")
    return result


def _patient_assignments(split_payload: dict[str, Any]) -> dict[str, Any]:
    assignments = split_payload.get("patient_assignments")
    if isinstance(assignments, dict):
        return assignments
    split = split_payload.get("split") or {}
    case_assignments = (
        split.get("case_assignments") if isinstance(split, dict) else None
    )
    return case_assignments if isinstance(case_assignments, dict) else {}


def _path_list_sha256(paths: Iterable[Path]) -> str:
    content = "\n".join(str(path) for path in paths) + "\n"
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _class_payload(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {"nc": int(payload["nc"]), "names": payload["names"]}


def _file_hash_manifest(
    paths: Iterable[Path], root: Path | None = None
) -> dict[str, dict[str, Any]]:
    result = {}
    for path in paths:
        key = str(path.relative_to(root)) if root is not None else str(path)
        result[key] = {"size": path.stat().st_size, "sha256": _sha256_file(path)}
    return result


def _sha256_file(path: Path | None) -> str:
    if path is None:
        raise ValueError("Cannot hash an unspecified path")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_json(payload: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()


def _git_state(start: Path) -> dict[str, Any]:
    try:
        root = subprocess.run(
            ["git", "-C", str(start), "rev-parse", "--show-toplevel"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        commit = subprocess.run(
            ["git", "-C", root, "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "-C", root, "status", "--porcelain"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
        return {"git_root": root, "git_commit": commit, "git_dirty": dirty}
    except (subprocess.CalledProcessError, FileNotFoundError):
        return {"git_root": None, "git_commit": None, "git_dirty": None}


def _angles(value: Any) -> tuple[int, ...]:
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError("Rotation angles must be a non-empty list")
    angles = tuple(int(item) for item in value)
    if len(angles) != len(set(angles)) or any(
        angle <= 0 or angle >= 360 for angle in angles
    ):
        raise ValueError("Rotation angles must be unique integers in (0, 360)")
    return angles


def _load_config(
    config_or_path: str | Path | dict[str, Any],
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


def _print_progress(done: int, total: int) -> None:
    if done == total or done == 1 or done % max(1, total // 100) == 0:
        print(f"[offline-rotations] {done}/{total} ({done / total:.1%})", flush=True)

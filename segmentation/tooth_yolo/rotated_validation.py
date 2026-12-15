from __future__ import annotations

import json
import math
import os
import shutil
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
import yaml


IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
DEFAULT_ANGLES = (-150.0, -120.0, -90.0, -60.0, -30.0, 0.0, 30.0, 60.0, 90.0, 120.0, 150.0, 180.0)


@dataclass(frozen=True)
class YoloInstance:
    class_id: int
    polygon: np.ndarray


def create_rotated_validation_dataset(
    source_data_yaml: str | Path,
    out_dir: str | Path,
    *,
    split: str = "val",
    angles: Iterable[float] = DEFAULT_ANGLES,
    border_value: int = 114,
    epsilon_px: float = 1.0,
    min_visible_area_px: int = 4,
    min_visible_fraction: float = 0.01,
    workers: int = 4,
    overwrite: bool = False,
    max_images: int | None = None,
) -> dict[str, Any]:
    source_data_yaml = Path(source_data_yaml).resolve()
    out_dir = Path(out_dir).resolve()
    if not source_data_yaml.is_file():
        raise FileNotFoundError(f"Source data YAML not found: {source_data_yaml}")
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")
    if not 0 <= border_value <= 255:
        raise ValueError(f"border_value must be in [0, 255], got {border_value}")
    if epsilon_px < 0:
        raise ValueError(f"epsilon_px must be >= 0, got {epsilon_px}")
    if min_visible_area_px < 1:
        raise ValueError(f"min_visible_area_px must be >= 1, got {min_visible_area_px}")
    if not 0 <= min_visible_fraction <= 1:
        raise ValueError(f"min_visible_fraction must be in [0, 1], got {min_visible_fraction}")

    normalized_angles = normalize_angles(angles)
    source_config = load_yaml_mapping(source_data_yaml)
    source_image_dir = resolve_split_directory(source_config, source_data_yaml, split)
    source_label_dir = corresponding_label_directory(source_image_dir)
    image_paths = sorted(
        path for path in source_image_dir.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if max_images is not None:
        if max_images < 1:
            raise ValueError(f"max_images must be >= 1, got {max_images}")
        image_paths = image_paths[:max_images]
    if not image_paths:
        raise ValueError(f"No images found in source split: {source_image_dir}")

    records: list[tuple[Path, Path, Path]] = []
    missing_labels: list[Path] = []
    for image_path in image_paths:
        relative_path = image_path.relative_to(source_image_dir)
        label_path = source_label_dir / relative_path.with_suffix(".txt")
        if not label_path.is_file():
            missing_labels.append(label_path)
        records.append((image_path, label_path, relative_path))
    if missing_labels:
        preview = ", ".join(str(path) for path in missing_labels[:5])
        raise FileNotFoundError(f"Missing {len(missing_labels)} labels; first paths: {preview}")

    staging_dir = out_dir.with_name(f".{out_dir.name}.tmp-{os.getpid()}")
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    if out_dir.exists() and not overwrite:
        raise FileExistsError(f"Output already exists (pass --overwrite to replace it): {out_dir}")

    angle_outputs = []
    for angle in normalized_angles:
        slug = angle_slug(angle)
        image_dir = staging_dir / "images" / slug
        label_dir = staging_dir / "labels" / slug
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        angle_outputs.append((angle, slug, image_dir, label_dir))

    work_items = [
        (
            image_path,
            label_path,
            relative_path,
            angle_outputs,
            border_value,
            epsilon_px,
            min_visible_area_px,
            min_visible_fraction,
        )
        for image_path, label_path, relative_path in records
    ]

    aggregate: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    try:
        if workers == 1:
            results = map(_process_one_image, work_items)
            for index, result in enumerate(results, start=1):
                merge_angle_stats(aggregate, result)
                print_progress(index, len(work_items), result["file_name"])
        else:
            with ProcessPoolExecutor(max_workers=workers) as executor:
                futures = [executor.submit(_process_one_image, item) for item in work_items]
                for index, future in enumerate(as_completed(futures), start=1):
                    result = future.result()
                    merge_angle_stats(aggregate, result)
                    print_progress(index, len(work_items), result["file_name"])

        data_yamls = write_angle_data_yamls(
            staging_dir=staging_dir,
            final_dir=out_dir,
            source_config=source_config,
            source_data_yaml=source_data_yaml,
            source_split=split,
            angle_outputs=angle_outputs,
        )
        summary = {
            "source_data_yaml": str(source_data_yaml),
            "source_split": split,
            "source_image_dir": str(source_image_dir),
            "source_label_dir": str(source_label_dir),
            "out_dir": str(out_dir),
            "angles": list(normalized_angles),
            "image_count_per_angle": len(records),
            "total_generated_images": len(records) * len(normalized_angles),
            "border_value": border_value,
            "epsilon_px": epsilon_px,
            "min_visible_area_px": min_visible_area_px,
            "min_visible_fraction": min_visible_fraction,
            "workers": workers,
            "angle_stats": {slug: dict(stats) for slug, stats in sorted(aggregate.items())},
            "data_yamls": {slug: str(out_dir / path.relative_to(staging_dir)) for slug, path in data_yamls.items()},
        }
        (staging_dir / "rotation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

        if out_dir.exists():
            shutil.rmtree(out_dir)
        staging_dir.replace(out_dir)
        return summary
    except Exception:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise


def normalize_angles(angles: Iterable[float]) -> tuple[float, ...]:
    values: list[float] = []
    seen: set[float] = set()
    for raw_angle in angles:
        angle = float(raw_angle)
        if not math.isfinite(angle):
            raise ValueError(f"Angle must be finite, got {raw_angle}")
        if abs(angle) < 1e-9:
            angle = 0.0
        key = round(angle, 6)
        if key in seen:
            raise ValueError(f"Duplicate angle: {angle}")
        seen.add(key)
        values.append(angle)
    if not values:
        raise ValueError("At least one angle is required")
    return tuple(values)


def angle_slug(angle: float) -> str:
    if angle == 0:
        return "deg_000"
    absolute = float(abs(angle))
    if absolute.is_integer():
        value = f"{int(absolute):03d}"
    else:
        value = f"{absolute:.6f}".rstrip("0").rstrip(".").replace(".", "p")
        integer, _, decimal = value.partition("p")
        value = f"{int(integer):03d}" + (f"p{decimal}" if decimal else "")
    return f"deg_{'p' if angle > 0 else 'm'}{value}"


def load_yaml_mapping(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        value = yaml.safe_load(stream) or {}
    if not isinstance(value, dict):
        raise ValueError(f"YAML must contain a mapping: {path}")
    return value


def resolve_split_directory(config: dict[str, Any], data_yaml: Path, split: str) -> Path:
    split_value = config.get(split)
    if not isinstance(split_value, str) or not split_value.strip():
        raise ValueError(f"{data_yaml}: split {split!r} must be a single directory path")

    root_value = config.get("path")
    if root_value:
        root = Path(str(root_value))
        if not root.is_absolute():
            root = (data_yaml.parent / root).resolve()
    else:
        root = data_yaml.parent

    split_path = Path(split_value)
    if not split_path.is_absolute():
        split_path = root / split_path
    split_path = split_path.resolve()
    if not split_path.is_dir():
        raise FileNotFoundError(f"Source split directory not found: {split_path}")
    return split_path


def corresponding_label_directory(image_dir: Path) -> Path:
    parts = list(image_dir.parts)
    indices = [index for index, part in enumerate(parts) if part == "images"]
    if not indices:
        raise ValueError(f"Image split path must contain an 'images' directory: {image_dir}")
    parts[indices[-1]] = "labels"
    label_dir = Path(*parts)
    if not label_dir.is_dir():
        raise FileNotFoundError(f"Corresponding label directory not found: {label_dir}")
    return label_dir


def parse_yolo_segmentation_label(path: Path) -> list[YoloInstance]:
    instances: list[YoloInstance] = []
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        tokens = line.split()
        if len(tokens) < 7 or (len(tokens) - 1) % 2:
            raise ValueError(f"{path}:{line_number}: invalid YOLO segmentation line with {len(tokens)} tokens")
        try:
            class_id = int(tokens[0])
            polygon = np.asarray([float(value) for value in tokens[1:]], dtype=np.float32).reshape(-1, 2)
        except ValueError as exc:
            raise ValueError(f"{path}:{line_number}: invalid numeric value") from exc
        if not np.isfinite(polygon).all():
            raise ValueError(f"{path}:{line_number}: polygon contains a non-finite coordinate")
        if (polygon < -1e-6).any() or (polygon > 1 + 1e-6).any():
            raise ValueError(f"{path}:{line_number}: normalized polygon coordinate is outside [0, 1]")
        instances.append(YoloInstance(class_id=class_id, polygon=np.clip(polygon, 0.0, 1.0)))
    return instances


def build_instance_map(instances: list[YoloInstance], width: int, height: int) -> tuple[np.ndarray, list[int]]:
    if len(instances) >= np.iinfo(np.uint16).max:
        raise ValueError(f"Too many instances for uint16 rasterization: {len(instances)}")
    instance_map = np.zeros((height, width), dtype=np.uint16)
    source_areas: list[int] = []
    for instance_id, instance in enumerate(instances, start=1):
        points = instance.polygon.copy()
        points[:, 0] *= width
        points[:, 1] *= height
        points = np.rint(points).astype(np.int32)
        points[:, 0] = np.clip(points[:, 0], 0, width - 1)
        points[:, 1] = np.clip(points[:, 1], 0, height - 1)
        cv2.fillPoly(instance_map, [points], color=instance_id)
        source_areas.append(int(np.count_nonzero(instance_map == instance_id)))
    return instance_map, source_areas


def rotation_matrix(width: int, height: int, angle: float) -> np.ndarray:
    return cv2.getRotationMatrix2D((width / 2.0, height / 2.0), angle, 1.0)


def rotate_instances(
    instance_map: np.ndarray,
    instances: list[YoloInstance],
    source_areas: list[int],
    matrix: np.ndarray,
    *,
    epsilon_px: float,
    min_visible_area_px: int,
    min_visible_fraction: float,
) -> tuple[list[YoloInstance], dict[str, int]]:
    height, width = instance_map.shape
    rotated_map = cv2.warpAffine(
        instance_map,
        matrix,
        dsize=(width, height),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    rotated_instances: list[YoloInstance] = []
    dropped = 0
    extra_fragments = 0
    for instance_id, (instance, source_area) in enumerate(zip(instances, source_areas), start=1):
        mask = np.asarray(rotated_map == instance_id, dtype=np.uint8)
        visible_area = int(mask.sum())
        visible_fraction = visible_area / source_area if source_area else 0.0
        if visible_area < min_visible_area_px or visible_fraction < min_visible_fraction:
            dropped += 1
            continue

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        valid_contours = [contour for contour in contours if len(contour) >= 3 and cv2.contourArea(contour) > 0]
        if not valid_contours:
            dropped += 1
            continue
        contour = max(valid_contours, key=cv2.contourArea)
        extra_fragments += len(valid_contours) - 1
        approximated = cv2.approxPolyDP(contour, epsilon_px, closed=True) if epsilon_px > 0 else contour
        if len(approximated) < 3:
            approximated = contour
        if len(approximated) < 3:
            dropped += 1
            continue

        polygon = approximated[:, 0, :].astype(np.float32)
        polygon[:, 0] /= width
        polygon[:, 1] /= height
        rotated_instances.append(YoloInstance(instance.class_id, np.clip(polygon, 0.0, 1.0)))
    return rotated_instances, {
        "source_instances": len(instances),
        "kept_instances": len(rotated_instances),
        "dropped_instances": dropped,
        "extra_fragments_discarded": extra_fragments,
    }


def format_yolo_instances(instances: list[YoloInstance]) -> str:
    lines = []
    for instance in instances:
        coordinates = " ".join(f"{float(value):.8f}" for value in instance.polygon.reshape(-1))
        lines.append(f"{instance.class_id} {coordinates}")
    return "\n".join(lines) + ("\n" if lines else "")


def _process_one_image(item: tuple[Any, ...]) -> dict[str, Any]:
    (
        source_image,
        source_label,
        relative_path,
        angle_outputs,
        border_value,
        epsilon_px,
        min_visible_area_px,
        min_visible_fraction,
    ) = item
    image = cv2.imread(str(source_image), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Failed to read image: {source_image}")
    height, width = image.shape[:2]
    instances = parse_yolo_segmentation_label(source_label)
    instance_map, source_areas = build_instance_map(instances, width, height)
    result: dict[str, Any] = {"file_name": str(relative_path), "angles": {}}

    for angle, slug, output_image_dir, output_label_dir in angle_outputs:
        output_image = output_image_dir / relative_path
        output_label = output_label_dir / relative_path.with_suffix(".txt")
        output_image.parent.mkdir(parents=True, exist_ok=True)
        output_label.parent.mkdir(parents=True, exist_ok=True)

        if angle == 0:
            link_or_copy(source_image, output_image)
            link_or_copy(source_label, output_label)
            result["angles"][slug] = {
                "source_instances": len(instances),
                "kept_instances": len(instances),
                "dropped_instances": 0,
                "extra_fragments_discarded": 0,
            }
            continue

        matrix = rotation_matrix(width, height, angle)
        rotated_image = cv2.warpAffine(
            image,
            matrix,
            dsize=(width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(border_value, border_value, border_value),
        )
        rotated_instances, stats = rotate_instances(
            instance_map,
            instances,
            source_areas,
            matrix,
            epsilon_px=epsilon_px,
            min_visible_area_px=min_visible_area_px,
            min_visible_fraction=min_visible_fraction,
        )
        if not cv2.imwrite(str(output_image), rotated_image):
            raise OSError(f"Failed to write image: {output_image}")
        output_label.write_text(format_yolo_instances(rotated_instances), encoding="utf-8")
        result["angles"][slug] = stats
    return result


def link_or_copy(source: Path, destination: Path) -> None:
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def merge_angle_stats(aggregate: dict[str, dict[str, int]], result: dict[str, Any]) -> None:
    for slug, stats in result["angles"].items():
        aggregate[slug]["images"] += 1
        for key, value in stats.items():
            aggregate[slug][key] += int(value)


def print_progress(index: int, total: int, file_name: str) -> None:
    if index == 1 or index == total or index % 25 == 0:
        print(f"Rotating validation: {index}/{total} {file_name}", flush=True)


def write_angle_data_yamls(
    *,
    staging_dir: Path,
    final_dir: Path,
    source_config: dict[str, Any],
    source_data_yaml: Path,
    source_split: str,
    angle_outputs: list[tuple[float, str, Path, Path]],
) -> dict[str, Path]:
    names = source_config.get("names")
    if names is None:
        raise ValueError(f"{source_data_yaml}: names is required")
    train_value = source_config.get("train")
    train_path = None
    if isinstance(train_value, str) and train_value.strip():
        train_path = resolve_dataset_entry(source_config, source_data_yaml, train_value)

    paths: dict[str, Path] = {}
    for angle, slug, _, _ in angle_outputs:
        config: dict[str, Any] = {"path": str(final_dir)}
        if train_path is not None:
            config["train"] = str(train_path)
        config[source_split] = f"images/{slug}"
        if "nc" in source_config:
            config["nc"] = source_config["nc"]
        config["names"] = names
        config["rotation_degrees"] = angle
        path = staging_dir / f"data_{slug}.yaml"
        path.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=False), encoding="utf-8")
        paths[slug] = path
    return paths


def resolve_dataset_entry(config: dict[str, Any], data_yaml: Path, value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path.resolve()
    root_value = config.get("path")
    root = Path(str(root_value)) if root_value else data_yaml.parent
    if not root.is_absolute():
        root = data_yaml.parent / root
    return (root / path).resolve()

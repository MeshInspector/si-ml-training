from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image, ImageDraw

from .predict import scaled_result_masks


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
MOLAR_CLASS_ID = 0


def audit_missing_annotations(
    dataset: str | Path,
    weights: str | Path,
    out_dir: str | Path,
    *,
    splits: Iterable[str] = ("train", "val"),
    imgsz: int = 1024,
    batch: int = 4,
    device: str | int = 0,
    conf: float = 0.5,
    min_uncovered_fraction: float = 0.7,
    min_mask_area_px: int = 500,
    overlay_limit: int | None = 200,
) -> dict[str, Any]:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Install ultralytics to run annotation audit") from exc

    dataset_path = Path(dataset).resolve()
    weights_path = Path(weights).resolve()
    output_path = Path(out_dir).resolve()
    splits = tuple(splits)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")
    if not weights_path.exists():
        raise FileNotFoundError(f"Weights not found: {weights_path}")
    output_path.mkdir(parents=True, exist_ok=True)

    metadata = load_view_metadata(dataset_path)
    image_records = collect_images(dataset_path, splits)
    model = YOLO(str(weights_path))
    class_names = _normalize_names(model.names)
    rows: list[dict[str, Any]] = []
    suspects_by_image: dict[str, list[dict[str, Any]]] = {}

    record_by_path = {path.resolve(): (split, path) for split, path in image_records}
    processed = 0
    for split in splits:
        results = model.predict(
            source=str(dataset_path / "images" / split),
            imgsz=imgsz,
            batch=batch,
            device=device,
            conf=conf,
            iou=0.7,
            retina_masks=False,
            save=False,
            verbose=False,
            stream=True,
        )
        for result in results:
            result_path = Path(result.path).resolve()
            split, image_path = record_by_path[result_path]
            height, width = result.orig_shape
            label_path = dataset_path / "labels" / split / f"{image_path.stem}.txt"
            gt_union, gt_class_ids = load_yolo_gt(label_path, width, height)
            view = metadata.get(image_path.name, {})
            fdis = sorted(int(instance["fdi"]) for instance in view.get("instances", []) if "fdi" in instance)
            jaw = str(view.get("jaw") or infer_jaw(image_path.name) or "unknown")
            missing_molar_sides = infer_missing_molar_sides(fdis, jaw)
            suspects = unmatched_predictions(
                result,
                gt_union,
                class_names,
                min_uncovered_fraction=min_uncovered_fraction,
                min_mask_area_px=min_mask_area_px,
            )
            key = f"{split}/{image_path.name}"
            suspects_by_image[key] = suspects
            molar_suspects = [item for item in suspects if item["class_id"] == MOLAR_CLASS_ID]
            max_score = max((float(item["score"]) for item in suspects), default=0.0)
            rows.append(
                {
                    "split": split,
                    "file_name": image_path.name,
                    "case_name": view.get("case_name", image_path.stem),
                    "patient_id": view.get("split_group"),
                    "jaw": jaw,
                    "gt_instance_count": len(gt_class_ids),
                    "gt_molar_count": gt_class_ids.count(MOLAR_CLASS_ID),
                    "gt_fdis": " ".join(str(value) for value in fdis),
                    "missing_molar_sides": " ".join(missing_molar_sides),
                    "suspect_count": len(suspects),
                    "suspect_molar_count": len(molar_suspects),
                    "suspect_classes": " ".join(item["class_name"] for item in suspects),
                    "max_suspect_score": round(max_score, 6),
                    "review_required": bool(suspects),
                }
            )
            processed += 1
            if processed % 100 == 0 or processed == len(image_records):
                print(f"Audited {processed}/{len(image_records)} images", flush=True)

    rows.sort(key=lambda item: (-float(item["max_suspect_score"]), str(item["split"]), str(item["file_name"])))
    write_csv(output_path / "annotation_audit.csv", rows)
    write_json(output_path / "annotation_audit.json", rows)
    flagged = [row for row in rows if row["review_required"]]
    flagged_molar = [row for row in flagged if int(row["suspect_molar_count"]) > 0]
    write_row_lists(output_path, "flagged_molar", flagged_molar)
    write_row_lists(output_path, "flagged", flagged)
    no_molar_gt = [row for row in rows if int(row["gt_molar_count"]) == 0]
    (output_path / "images_without_molar_gt.txt").write_text(
        "".join(f"{row['split']}/{row['file_name']}\n" for row in no_molar_gt),
        encoding="utf-8",
    )
    write_fully_labeled_csvs(output_path, rows)

    selected = flagged if overlay_limit is None else flagged[:overlay_limit]
    for row in selected:
        split = str(row["split"])
        image_path = dataset_path / "images" / split / str(row["file_name"])
        label_path = dataset_path / "labels" / split / f"{image_path.stem}.txt"
        with Image.open(image_path) as image:
            rgb = image.convert("RGB")
        gt_union, _ = load_yolo_gt(label_path, rgb.width, rgb.height)
        key = f"{split}/{image_path.name}"
        save_review_overlay(
            rgb,
            gt_union,
            suspects_by_image[key],
            output_path / "overlays" / split / f"{image_path.stem}_audit.png",
        )

    summary = build_summary(rows, selected_count=len(selected))
    summary.update(
        {
            "dataset": str(dataset_path),
            "weights": str(weights_path),
            "thresholds": {
                "confidence": conf,
                "min_uncovered_fraction": min_uncovered_fraction,
                "min_mask_area_px": min_mask_area_px,
            },
        }
    )
    write_json(output_path / "summary.json", summary)
    return summary


def collect_images(dataset: Path, splits: Iterable[str]) -> list[tuple[str, Path]]:
    records: list[tuple[str, Path]] = []
    for split in splits:
        image_dir = dataset / "images" / split
        if not image_dir.exists():
            raise FileNotFoundError(f"Image split not found: {image_dir}")
        records.extend((split, path) for path in sorted(image_dir.iterdir()) if path.suffix.lower() in IMAGE_SUFFIXES)
    if not records:
        raise ValueError(f"No images found in requested splits: {dataset}")
    return records


def load_view_metadata(dataset: Path) -> dict[str, dict[str, Any]]:
    views: dict[str, dict[str, Any]] = {}
    for metadata_path in sorted((dataset / "metadata").glob("*/*.json")):
        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        for view in payload.get("views", []):
            item = dict(view)
            item["case_name"] = payload.get("case_name")
            item["split_group"] = view.get("split_group", payload.get("split_group"))
            file_name = str(view.get("file_name", ""))
            if file_name:
                views[file_name] = item
    return views


def load_yolo_gt(label_path: Path, width: int, height: int) -> tuple[np.ndarray, list[int]]:
    union_image = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(union_image)
    class_ids: list[int] = []
    if not label_path.exists():
        return np.zeros((height, width), dtype=bool), class_ids
    for line in label_path.read_text(encoding="utf-8").splitlines():
        tokens = line.split()
        if len(tokens) < 7 or (len(tokens) - 1) % 2:
            continue
        class_ids.append(int(tokens[0]))
        values = [float(value) for value in tokens[1:]]
        points = [
            (round(values[i] * (width - 1)), round(values[i + 1] * (height - 1)))
            for i in range(0, len(values), 2)
        ]
        draw.polygon(points, fill=255)
    return np.asarray(union_image) > 0, class_ids


def unmatched_predictions(
    result: Any,
    gt_union: np.ndarray,
    class_names: dict[int, str],
    *,
    min_uncovered_fraction: float,
    min_mask_area_px: int,
) -> list[dict[str, Any]]:
    boxes = result.boxes
    masks = scaled_result_masks(result)
    if boxes is None or masks is None:
        return []
    classes = boxes.cls.detach().cpu().numpy().astype(int)
    confidences = boxes.conf.detach().cpu().numpy()
    suspects: list[dict[str, Any]] = []
    for index, mask in enumerate(masks):
        area = int(mask.sum())
        if area < min_mask_area_px:
            continue
        overlap_fraction = float(np.logical_and(mask, gt_union).sum()) / area
        uncovered_fraction = 1.0 - overlap_fraction
        if uncovered_fraction < min_uncovered_fraction:
            continue
        class_id = int(classes[index])
        confidence = float(confidences[index])
        suspects.append(
            {
                "index": index,
                "class_id": class_id,
                "class_name": class_names.get(class_id, str(class_id)),
                "confidence": confidence,
                "mask_area_px": area,
                "overlap_fraction": overlap_fraction,
                "uncovered_fraction": uncovered_fraction,
                "score": confidence * uncovered_fraction,
                "mask": mask,
            }
        )
    return sorted(suspects, key=lambda item: float(item["score"]), reverse=True)


def infer_missing_molar_sides(fdis: list[int], jaw: str) -> list[str]:
    quadrants = (1, 2) if jaw == "upper" else (4, 3) if jaw == "lower" else ()
    labels = ("right", "left")
    return [
        label
        for quadrant, label in zip(quadrants, labels)
        if not any(quadrant * 10 + tooth in fdis for tooth in (6, 7, 8))
    ]


def infer_jaw(file_name: str) -> str | None:
    lowered = file_name.lower()
    if "upper" in lowered:
        return "upper"
    if "lower" in lowered:
        return "lower"
    return None


def save_review_overlay(image: Image.Image, gt_union: np.ndarray, suspects: list[dict[str, Any]], path: Path) -> None:
    image_array = np.asarray(image).copy()
    gt_panel = image_array.copy()
    gt_panel[gt_union] = (0.55 * gt_panel[gt_union] + 0.45 * np.array([40, 220, 80])).astype(np.uint8)
    suspect_panel = image_array.copy()
    combined = gt_panel.copy()
    for suspect in suspects:
        mask = suspect["mask"]
        color = np.array([255, 45, 180]) if suspect["class_id"] == MOLAR_CLASS_ID else np.array([20, 210, 255])
        suspect_panel[mask] = (0.35 * suspect_panel[mask] + 0.65 * color).astype(np.uint8)
        combined[mask] = (0.35 * combined[mask] + 0.65 * color).astype(np.uint8)
    panels = [Image.fromarray(item) for item in (image_array, gt_panel, suspect_panel, combined)]
    canvas = Image.new("RGB", (image.width * 2, image.height * 2), "white")
    labels = ("INPUT", "GT (green)", "SUSPECTS (molar=magenta)", "COMBINED")
    draw = ImageDraw.Draw(canvas)
    for index, (panel, label) in enumerate(zip(panels, labels)):
        x = (index % 2) * image.width
        y = (index // 2) * image.height
        canvas.paste(panel, (x, y))
        draw.rectangle((x, y, x + 310, y + 28), fill=(0, 0, 0))
        draw.text((x + 8, y + 7), label, fill=(255, 255, 255))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def build_summary(rows: list[dict[str, Any]], *, selected_count: int) -> dict[str, Any]:
    split_counts = Counter(str(row["split"]) for row in rows)
    flagged_counts = Counter(str(row["split"]) for row in rows if row["review_required"])
    no_molar_counts = Counter(str(row["split"]) for row in rows if int(row["gt_molar_count"]) == 0)
    molar_flagged = [row for row in rows if int(row["suspect_molar_count"]) > 0]
    return {
        "images": len(rows),
        "images_by_split": dict(sorted(split_counts.items())),
        "flagged_images": sum(flagged_counts.values()),
        "flagged_images_by_split": dict(sorted(flagged_counts.items())),
        "flagged_cases": len({str(row["case_name"]) for row in rows if row["review_required"]}),
        "flagged_patients": len({str(row["patient_id"]) for row in rows if row["review_required"]}),
        "flagged_molar_images": len(molar_flagged),
        "flagged_molar_cases": len({str(row["case_name"]) for row in molar_flagged}),
        "flagged_molar_patients": len({str(row["patient_id"]) for row in molar_flagged}),
        "images_without_molar_gt": sum(no_molar_counts.values()),
        "images_without_molar_gt_by_split": dict(sorted(no_molar_counts.items())),
        "overlays_written": selected_count,
    }


def write_row_lists(output_path: Path, prefix: str, rows: list[dict[str, Any]]) -> None:
    (output_path / f"{prefix}_images.txt").write_text(
        "".join(f"{row['split']}/{row['file_name']}\n" for row in rows),
        encoding="utf-8",
    )
    (output_path / f"{prefix}_cases.txt").write_text(
        "".join(f"{value}\n" for value in sorted({str(row["case_name"]) for row in rows})),
        encoding="utf-8",
    )
    (output_path / f"{prefix}_patients.txt").write_text(
        "".join(f"{value}\n" for value in sorted({str(row["patient_id"]) for row in rows})),
        encoding="utf-8",
    )


def write_fully_labeled_csvs(output_path: Path, rows: list[dict[str, Any]]) -> None:
    jaw_groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        case_name = strip_jaw_suffix(str(row["case_name"]))
        jaw = str(row["jaw"])
        jaw_groups.setdefault((case_name, jaw), []).append(row)

    jaw_rows: list[dict[str, Any]] = []
    jaw_status: dict[tuple[str, str], bool] = {}
    for (case_name, jaw), group in sorted(jaw_groups.items()):
        fully_labeled = all(not bool(row["review_required"]) for row in group)
        jaw_status[(case_name, jaw)] = fully_labeled
        if not fully_labeled:
            continue
        jaw_rows.append(
            {
                "case_name": case_name,
                "case_jaw_name": str(group[0]["case_name"]),
                "patient_id": group[0]["patient_id"],
                "jaw": jaw,
                "split": " ".join(sorted({str(row["split"]) for row in group})),
                "image_count": len(group),
                "gt_teeth_total": sum(int(row["gt_instance_count"]) for row in group),
                "max_suspect_score": max(float(row["max_suspect_score"]) for row in group),
            }
        )
    write_csv(output_path / "fully_labeled_jaws.csv", jaw_rows)

    case_names = sorted({case_name for case_name, _jaw in jaw_groups})
    case_rows: list[dict[str, Any]] = []
    for case_name in case_names:
        available = [jaw for jaw in ("upper", "lower") if (case_name, jaw) in jaw_groups]
        if not available or not all(jaw_status[(case_name, jaw)] for jaw in available):
            continue
        case_group = [row for jaw in available for row in jaw_groups[(case_name, jaw)]]
        case_rows.append(
            {
                "case_name": case_name,
                "patient_id": case_group[0]["patient_id"],
                "upper_fully_labeled": "yes" if "upper" in available else "not_available",
                "lower_fully_labeled": "yes" if "lower" in available else "not_available",
                "available_jaws": len(available),
                "split": " ".join(sorted({str(row["split"]) for row in case_group})),
                "image_count": len(case_group),
                "gt_teeth_total": sum(int(row["gt_instance_count"]) for row in case_group),
            }
        )
    write_csv(output_path / "fully_labeled_cases.csv", case_rows)


def strip_jaw_suffix(case_name: str) -> str:
    return re.sub(r"[-_ ](?:upper|lower)jaw$", "", case_name, flags=re.IGNORECASE)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")


def _normalize_names(names: Any) -> dict[int, str]:
    if isinstance(names, dict):
        return {int(key): str(value) for key, value in names.items()}
    return {index: str(value) for index, value in enumerate(names)}

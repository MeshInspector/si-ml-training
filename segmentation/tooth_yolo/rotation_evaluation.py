from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
import yaml

from .inference_calibration import (
    GroundTruthInstance,
    PredictionInstance,
    SweepPoint,
    compose_predictions,
    hungarian_mask_matching,
    load_yolo_instances,
    pairwise_mask_iou,
)
from .offline_rotations import verify_offline_rotation_output
from .predict import result_to_production_candidates, scaled_result_masks


@dataclass(frozen=True)
class RotationEvalRecord:
    contract_id: str
    source_image: Path
    image_path: Path
    label_path: Path
    patient_id: str
    jaw: str
    angle: int
    kept_source_indices: tuple[int, ...]
    geometry: dict[str, Any] | None
    source_instance_count: int | None = None

    @property
    def sample_id(self) -> str:
        return str(self.source_image)


@dataclass
class CompletenessRow:
    contract_id: str
    model_id: str
    patient_id: str
    jaw: str
    sample_id: str
    angle: int
    source_gt: int
    gt: int
    not_evaluable_clipped: int
    matched: int
    unmatched_gt: int
    fp: int
    duplicates: int
    wrong_class: int
    matched_iou_sum: float
    gt_classes: dict[int, int]
    found: dict[int, tuple[int, int]]

    @property
    def recall(self) -> float:
        return self.matched / self.gt if self.gt else 1.0


def run_rotation_evaluation(
    config_path: str | Path,
    *,
    model_filter: Iterable[str] | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    config_path = Path(config_path).resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    output = Path(config["output_root"]).resolve()
    output.mkdir(parents=True, exist_ok=True)
    evaluation = config.get("evaluation") or {}
    classes = {
        int(key): str(value) for key, value in config["classes"]["names"].items()
    }
    models = _expand_models(config.get("models") or [], set(model_filter or []))
    contracts = _load_contracts(config.get("contracts") or [])

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Install ultralytics to run rotation evaluation") from exc

    official_rows: list[dict[str, Any]] = []
    official_class_rows: list[dict[str, Any]] = []
    completeness_rows: list[dict[str, Any]] = []
    completeness_class_rows: list[dict[str, Any]] = []
    consistency_rows: list[dict[str, Any]] = []
    confidence_sweep_rows: list[dict[str, Any]] = []
    patient_rows_by_key: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
    confidence_values = _confidence_values(evaluation)
    primary_confidence = float(evaluation.get("conf", 0.25))
    official_enabled = bool(evaluation.get("official_enabled", True))
    for model_cfg in models:
        model_id = model_cfg["id"]
        print(f"[rotation-eval] loading {model_id}: {model_cfg['weights']}", flush=True)
        model = YOLO(model_cfg["weights"])
        for contract in contracts:
            contract_id = contract["contract_id"]
            records_by_angle = contract["records_by_angle"]
            contract_dir = output / model_id / contract_id
            if official_enabled:
                for angle in sorted(records_by_angle):
                    angle_slug = _angle_slug(angle)
                    official_path = contract_dir / "official" / f"{angle_slug}.json"
                    if official_path.is_file() and not overwrite:
                        official = json.loads(official_path.read_text(encoding="utf-8"))
                    else:
                        metrics = model.val(
                            data=str(
                                _data_yaml(
                                    contract["root"], angle, contract["manifest"]
                                )
                            ),
                            split="val",
                            imgsz=int(evaluation.get("imgsz", 1024)),
                            batch=int(evaluation.get("batch", 8)),
                            device=evaluation.get("device", 0),
                            iou=float(evaluation.get("bbox_nms_iou", 0.7)),
                            rect=True,
                            plots=bool(
                                evaluation.get("plots_base", True) and angle == 0
                            ),
                            project=str(contract_dir / "ultralytics"),
                            name=f"val_{angle_slug}",
                            exist_ok=True,
                            verbose=False,
                        )
                        official = _official_metrics(metrics, classes)
                        official_path.parent.mkdir(parents=True, exist_ok=True)
                        official_path.write_text(
                            json.dumps(official, indent=2), encoding="utf-8"
                        )
                    official_rows.append(
                        {
                            "model_id": model_id,
                            "contract_id": contract_id,
                            "angle": angle,
                            "angle_group": _angle_group(angle, contract["manifest"]),
                            **official["overall"],
                        }
                    )
                    for class_id, class_name in classes.items():
                        if class_name not in official["per_class"]:
                            continue
                        official_class_rows.append(
                            {
                                "model_id": model_id,
                                "contract_id": contract_id,
                                "angle": angle,
                                "angle_group": _angle_group(
                                    angle, contract["manifest"]
                                ),
                                "class_id": class_id,
                                "class_name": class_name,
                                **official["per_class"][class_name],
                            }
                        )

            rows_by_confidence, consistency_by_confidence = (
                _evaluate_production_contract(
                    model,
                    model_id=model_id,
                    contract_id=contract_id,
                    records_by_angle=records_by_angle,
                    settings=evaluation,
                    classes=classes,
                    confidence_values=confidence_values,
                )
            )
            rows = rows_by_confidence[primary_confidence]
            consistency = consistency_by_confidence[primary_confidence]
            serialized = [_serialize_completeness(row) for row in rows]
            custom_dir = contract_dir / "production"
            custom_dir.mkdir(parents=True, exist_ok=True)
            (custom_dir / "per_image.jsonl").write_text(
                "\n".join(json.dumps(item, sort_keys=True) for item in serialized)
                + "\n",
                encoding="utf-8",
            )
            for confidence, confidence_rows in rows_by_confidence.items():
                sweep_serialized = [
                    _serialize_completeness(row) for row in confidence_rows
                ]
                sweep_dir = contract_dir / f"production_conf_{confidence:.2f}"
                sweep_dir.mkdir(parents=True, exist_ok=True)
                (sweep_dir / "per_image.jsonl").write_text(
                    "\n".join(
                        json.dumps(item, sort_keys=True) for item in sweep_serialized
                    )
                    + "\n",
                    encoding="utf-8",
                )
                confidence_sweep_rows.extend(
                    _aggregate_confidence_sweep(
                        confidence_rows,
                        contract["manifest"],
                        confidence=confidence,
                    )
                )
            completeness_rows.extend(
                _aggregate_completeness(rows, contract["manifest"])
            )
            completeness_class_rows.extend(
                _aggregate_completeness_per_class(rows, contract["manifest"], classes)
            )
            for domain, domain_rows in _domain_slices(rows).items():
                domain_consistency = (
                    consistency
                    if domain == "combined"
                    else _consistency_summary(domain_rows)
                )
                consistency_rows.append(
                    {
                        "model_id": model_id,
                        "contract_id": contract_id,
                        "domain": domain,
                        **domain_consistency,
                    }
                )
            for angle in records_by_angle:
                patient_rows_by_key[(model_id, contract_id, angle)] = [
                    item for item in serialized if item["angle"] == angle
                ]
            print(f"[rotation-eval] {model_id} / {contract_id} complete", flush=True)

    bootstrap_rows = _bootstrap_rows(
        models,
        contracts,
        patient_rows_by_key,
        baseline_id=str(
            config.get("selection", {}).get("baseline_model_id", "production_v3")
        ),
        iterations=int(evaluation.get("bootstrap_iterations", 1000)),
        seed=int(evaluation.get("bootstrap_seed", 42)),
    )
    _write_csv(output / "ultralytics_ap.csv", official_rows)
    _write_csv(output / "ultralytics_per_class.csv", official_class_rows)
    _write_csv(output / "production_completeness.csv", completeness_rows)
    _write_csv(output / "production_per_class.csv", completeness_class_rows)
    _write_csv(output / "stability_consistency.csv", consistency_rows)
    _write_csv(output / "paired_bootstrap.csv", bootstrap_rows)
    _write_csv(output / "confidence_sweep.csv", confidence_sweep_rows)
    recommendation = _recommend(
        models,
        contracts,
        official_rows,
        completeness_rows,
        consistency_rows,
        bootstrap_rows,
        config.get("selection") or {},
    )
    (output / "comparison.md").write_text(recommendation["markdown"], encoding="utf-8")
    summary = {
        "models": [model["id"] for model in models],
        "contracts": [contract["contract_id"] for contract in contracts],
        "output_root": str(output),
        "recommendation": recommendation["model_id"],
        "reason": recommendation["reason"],
    }
    (output / "evaluation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def _evaluate_production_contract(
    model: Any,
    *,
    model_id: str,
    contract_id: str,
    records_by_angle: dict[int, list[RotationEvalRecord]],
    settings: dict[str, Any],
    classes: dict[int, str],
    confidence_values: tuple[float, ...] | None = None,
) -> tuple[dict[float, list[CompletenessRow]], dict[float, dict[str, Any]]]:
    confidence_values = confidence_values or _confidence_values(settings)
    points = {
        confidence: SweepPoint(
            conf=confidence,
            bbox_nms_iou=float(settings.get("bbox_nms_iou", 0.7)),
            mask_nms_iou=float(settings.get("mask_nms_iou", 0.8)),
        )
        for confidence in confidence_values
    }
    filter_config = {
        "instance_filter": {
            "min_visible_pixels": int(settings.get("min_visible_pixels", 32)),
            "min_retained_fraction": float(settings.get("min_retained_fraction", 0.01)),
        }
    }
    rows_by_confidence: dict[float, list[CompletenessRow]] = {
        confidence: [] for confidence in confidence_values
    }
    batch = int(settings.get("prediction_batch", settings.get("batch", 8)))
    base_masks: dict[float, dict[tuple[str, int], np.ndarray]] = {
        confidence: {} for confidence in confidence_values
    }
    inverse_ious: dict[float, list[float]] = {
        confidence: [] for confidence in confidence_values
    }
    for angle in sorted(records_by_angle):
        angle_records = records_by_angle[angle]
        for record_batch in _chunks(angle_records, batch):
            results = model.predict(
                source=[str(record.image_path) for record in record_batch],
                imgsz=int(settings.get("imgsz", 1024)),
                conf=min(confidence_values),
                iou=float(settings.get("bbox_nms_iou", 0.7)),
                device=settings.get("device", 0),
                batch=batch,
                rect=True,
                retina_masks=True,
                agnostic_nms=False,
                max_det=int(settings.get("max_det", 300)),
                stream=True,
                save=False,
                verbose=False,
            )
            for result, record in _pair_results(results, record_batch):
                height, width = (int(value) for value in result.orig_shape)
                candidates = result_to_production_candidates(result, classes)
                masks = scaled_result_masks(result)
                ground_truth = load_yolo_instances(record.label_path, width, height)
                for confidence, point in points.items():
                    predictions = compose_predictions(
                        candidates,
                        masks,
                        (height, width),
                        point,
                        filter_config,
                    )
                    row, found_masks = _class_agnostic_result(
                        predictions,
                        ground_truth,
                        record,
                        model_id=model_id,
                        contract_id=contract_id,
                        threshold=float(settings.get("match_iou", 0.5)),
                    )
                    rows_by_confidence[confidence].append(row)
                    for source_index, mask in found_masks.items():
                        key = (record.sample_id, source_index)
                        if angle == 0:
                            base_masks[confidence][key] = _pack_mask(mask)
                        elif key in base_masks[confidence]:
                            inverse = _inverse_mask(mask, record)
                            inverse_ious[confidence].append(
                                _packed_mask_iou(
                                    _pack_mask(inverse),
                                    base_masks[confidence][key],
                                )
                            )
        print(
            f"[rotation-eval] {model_id} {contract_id} angle={angle} "
            f"{len(angle_records)} images",
            flush=True,
        )
    consistency_by_confidence = {}
    for confidence, rows in rows_by_confidence.items():
        consistency = _consistency_summary(rows)
        consistency["inverse_mask_consistency_iou"] = (
            float(np.mean(inverse_ious[confidence]))
            if inverse_ious[confidence]
            else None
        )
        consistency_by_confidence[confidence] = consistency
    return rows_by_confidence, consistency_by_confidence


def _class_agnostic_row(
    predictions: list[PredictionInstance],
    ground_truth: list[GroundTruthInstance],
    record: RotationEvalRecord,
    *,
    model_id: str,
    contract_id: str,
    threshold: float,
) -> CompletenessRow:
    row, _found_masks = _class_agnostic_result(
        predictions,
        ground_truth,
        record,
        model_id=model_id,
        contract_id=contract_id,
        threshold=threshold,
    )
    return row


def _class_agnostic_result(
    predictions: list[PredictionInstance],
    ground_truth: list[GroundTruthInstance],
    record: RotationEvalRecord,
    *,
    model_id: str,
    contract_id: str,
    threshold: float,
) -> tuple[CompletenessRow, dict[int, np.ndarray]]:
    ious = pairwise_mask_iou(
        [prediction.mask for prediction in predictions],
        [ground_truth_item.mask for ground_truth_item in ground_truth],
    )
    matches = hungarian_mask_matching(ious, threshold)
    matched_predictions = {prediction for prediction, _gt, _iou in matches}
    matched_gt = {gt for _prediction, gt, _iou in matches}
    found: dict[int, tuple[int, int]] = {}
    found_masks: dict[int, np.ndarray] = {}
    wrong_class = 0
    for prediction_index, gt_index, _iou in matches:
        prediction = predictions[prediction_index]
        gt = ground_truth[gt_index]
        source_index = record.kept_source_indices[gt_index]
        found[source_index] = (gt.class_id, prediction.class_id)
        found_masks[source_index] = prediction.mask
        wrong_class += int(gt.class_id != prediction.class_id)
    duplicates = 0
    for prediction_index, prediction in enumerate(predictions):
        if prediction_index in matched_predictions:
            continue
        if any(
            ious[prediction_index, gt_index] >= threshold for gt_index in matched_gt
        ):
            duplicates += 1
    row = CompletenessRow(
        contract_id=contract_id,
        model_id=model_id,
        patient_id=record.patient_id,
        jaw=record.jaw,
        sample_id=record.sample_id,
        angle=record.angle,
        source_gt=record.source_instance_count or len(ground_truth),
        gt=len(ground_truth),
        not_evaluable_clipped=max(
            0, (record.source_instance_count or len(ground_truth)) - len(ground_truth)
        ),
        matched=len(matches),
        unmatched_gt=len(ground_truth) - len(matches),
        fp=len(predictions) - len(matches),
        duplicates=duplicates,
        wrong_class=wrong_class,
        matched_iou_sum=sum(iou for _prediction, _gt, iou in matches),
        gt_classes={
            record.kept_source_indices[index]: item.class_id
            for index, item in enumerate(ground_truth)
        },
        found=found,
    )
    return row, found_masks


def _load_contracts(raw_contracts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    contracts = []
    for raw in raw_contracts:
        if not raw.get("enabled", True):
            continue
        root = Path(raw["dataset_dir"]).resolve()
        manifest_path = root / "augmentation_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected = str(raw["contract_id"])
        verify_offline_rotation_output(
            root,
            expected_contract=expected,
            mode=str(raw.get("verify_mode", "full")),
        )
        if manifest.get("rotation_contract_id") != expected:
            raise ValueError(
                f"Contract mismatch for {root}: expected {expected}, "
                f"found {manifest.get('rotation_contract_id')}"
            )
        base_items = _base_validation_items(manifest)
        base_records = []
        for item in base_items:
            label_path = Path(item["label_path"]).resolve()
            source_image = Path(item["image_path"]).resolve()
            gt_count = len(load_yolo_instances(label_path, 1024, 1024))
            base_records.append(
                RotationEvalRecord(
                    contract_id=expected,
                    source_image=source_image,
                    image_path=source_image,
                    label_path=label_path,
                    patient_id=item["patient_id"],
                    jaw=item["jaw"],
                    angle=0,
                    kept_source_indices=tuple(range(gt_count)),
                    geometry=None,
                    source_instance_count=gt_count,
                )
            )
        records_by_angle: dict[int, list[RotationEvalRecord]] = defaultdict(list)
        records_by_angle[0] = base_records
        for line in (
            (root / "augmentation_records.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ):
            item = json.loads(line)
            if item["kind"] != "val":
                continue
            record = RotationEvalRecord(
                contract_id=expected,
                source_image=Path(item["source_image"]).resolve(),
                image_path=(root / item["output_image"]).resolve(),
                label_path=(root / item["output_label"]).resolve(),
                patient_id=item["patient_id"],
                jaw=item["jaw"],
                angle=int(item["angle"]),
                kept_source_indices=tuple(
                    int(value) for value in item["kept_source_indices"]
                ),
                geometry=item["geometry"],
                source_instance_count=int(item["source_instances"]),
            )
            records_by_angle[record.angle].append(record)
        expected_count = len(base_records)
        for angle, records in records_by_angle.items():
            if len(records) != expected_count:
                raise ValueError(
                    f"{expected}: angle {angle} has {len(records)} images, expected {expected_count}"
                )
            records.sort(key=lambda value: value.sample_id)
        contracts.append(
            {
                "contract_id": expected,
                "root": root,
                "manifest": manifest,
                "records_by_angle": dict(records_by_angle),
            }
        )
    if not contracts:
        raise ValueError("No evaluation contracts selected")
    return contracts


def _base_validation_items(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """Resolve base-view metadata from either current or legacy manifests."""
    source = manifest.get("source") or {}
    validation_value = source.get("validation_records_path")
    if validation_value:
        validation_path = Path(str(validation_value)).resolve()
    else:
        split_manifest = Path(source["split_manifest"]).resolve()
        split_payload = json.loads(split_manifest.read_text(encoding="utf-8"))
        entries = split_payload.get("validation_records") or {}
        key = source.get("validation_records_key")
        entry = entries.get(str(key)) if key is not None else entries
        path_value = entry.get("path") if isinstance(entry, dict) else None
        if not path_value:
            suffix = f".{key}" if key is not None else ""
            raise ValueError(
                f"Split manifest does not provide validation_records{suffix}.path"
            )
        validation_path = Path(str(path_value)).resolve()
    if not validation_path.is_file():
        raise FileNotFoundError(validation_path)

    items = [
        json.loads(line)
        for line in validation_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_image = {str(Path(item["image_path"]).resolve()): item for item in items}
    if len(by_image) != len(items):
        raise ValueError(f"Duplicate validation image metadata in {validation_path}")

    val_base_value = source.get("val_base_list")
    if not val_base_value:
        return items
    val_base_path = Path(str(val_base_value)).resolve()
    if not val_base_path.is_file():
        raise FileNotFoundError(val_base_path)
    base_images = [
        Path(line.strip()).resolve()
        for line in val_base_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(base_images) != len(set(base_images)):
        raise ValueError(f"Duplicate base validation images in {val_base_path}")
    missing = [str(path) for path in base_images if str(path) not in by_image]
    if missing:
        raise ValueError(
            f"Missing metadata for {len(missing)} base validation images; "
            f"first missing: {missing[:5]}"
        )
    selected = [by_image[str(path)] for path in base_images]
    non_base = [
        item
        for item in selected
        if int(item.get("phi", 0)) != 0 or int(item.get("theta", 0)) != 0
    ]
    if non_base:
        raise ValueError(
            f"Base validation list contains {len(non_base)} non-base metadata records"
        )
    return selected


def _expand_models(
    raw_models: list[dict[str, Any]], requested: set[str]
) -> list[dict[str, str]]:
    models: list[dict[str, str]] = []
    for raw in raw_models:
        if not raw.get("enabled", True):
            continue
        if raw.get("weights"):
            candidates = [Path(raw["weights"]).resolve()]
        elif raw.get("weights_glob"):
            pattern = str(raw["weights_glob"])
            candidates = sorted(Path().glob(pattern), key=_checkpoint_sort_key)
        else:
            raise ValueError(f"Model entry needs weights or weights_glob: {raw}")
        if not candidates:
            raise FileNotFoundError(f"No checkpoints match model entry: {raw}")
        for candidate in candidates:
            if not candidate.is_file():
                raise FileNotFoundError(candidate)
            model_id = str(raw["id"])
            if len(candidates) > 1:
                model_id = f"{model_id}_{candidate.stem}"
            if (
                requested
                and model_id not in requested
                and str(raw["id"]) not in requested
            ):
                continue
            models.append({"id": model_id, "weights": str(candidate)})
    ids = [model["id"] for model in models]
    if len(ids) != len(set(ids)):
        raise ValueError("Expanded model IDs are not unique")
    if not models:
        raise ValueError("No models selected")
    return models


def _confidence_values(evaluation: dict[str, Any]) -> tuple[float, ...]:
    primary = float(evaluation.get("conf", 0.25))
    raw = evaluation.get("confidence_sweep")
    values = [primary] if raw is None else [float(value) for value in raw]
    values.append(primary)
    unique = tuple(sorted(set(values)))
    if any(not 0.0 < value < 1.0 for value in unique):
        raise ValueError("evaluation confidence values must be in (0, 1)")
    return unique


def _aggregate_confidence_sweep(
    rows: list[CompletenessRow],
    manifest: dict[str, Any],
    *,
    confidence: float,
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for aggregate in _aggregate_completeness(rows, manifest):
        matched = int(aggregate["matched_instances"])
        fp = int(aggregate["fp"])
        aggregate["confidence"] = confidence
        aggregate["precision"] = matched / (matched + fp) if matched + fp else 1.0
        aggregate["fp_per_image"] = fp / int(aggregate["images"])
        output.append(aggregate)
    return output


def _aggregate_completeness(
    rows: list[CompletenessRow], manifest: dict[str, Any]
) -> list[dict[str, Any]]:
    output = []
    for domain, selected in _domain_slices(rows).items():
        output.extend(_aggregate_completeness_slice(selected, manifest, domain))
    return output


def _aggregate_completeness_slice(
    rows: list[CompletenessRow], manifest: dict[str, Any], domain: str
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, tuple[int, ...]], list[CompletenessRow]] = {}
    angles = sorted({row.angle for row in rows})
    train_angles = set(manifest["rotation"]["train_angles"])
    unseen_angles = set(manifest["rotation"]["offline_unseen_val_angles"])
    groups = {
        **{f"angle_{angle:03d}": (angle,) for angle in angles},
        "base": (0,),
        "train_rolls": tuple(sorted(train_angles)),
        "offline_unseen": tuple(sorted(unseen_angles)),
        "all_rolls": tuple(sorted(train_angles | unseen_angles)),
    }
    output = []
    for group_name, group_angles in groups.items():
        selected = [row for row in rows if row.angle in group_angles]
        if not selected:
            continue
        common_support = _common_support_by_sample(selected)
        gt = sum(len(common_support[row.sample_id]) for row in selected)
        matched = sum(
            len(set(row.found) & common_support[row.sample_id]) for row in selected
        )
        fp = sum(row.fp for row in selected)
        wrong_class = sum(
            gt_class != pred_class
            for row in selected
            for source_index, (gt_class, pred_class) in row.found.items()
            if source_index in common_support[row.sample_id]
        )
        output.append(
            {
                "model_id": rows[0].model_id,
                "contract_id": rows[0].contract_id,
                "domain": domain,
                "group": group_name,
                "angles": len(group_angles),
                "images": len(selected),
                "gt_instances": gt,
                "visible_gt_instances": sum(row.gt for row in selected),
                "not_evaluable_clipped": sum(
                    row.not_evaluable_clipped for row in selected
                ),
                "matched_instances": matched,
                "class_agnostic_recall": matched / gt if gt else 1.0,
                "unmatched_gt": gt - matched,
                "fp": fp,
                "duplicates": sum(row.duplicates for row in selected),
                "wrong_class_among_found": wrong_class,
                "wrong_class_rate_among_found": (
                    wrong_class / matched if matched else 0.0
                ),
                # IoU remains a visible-GT diagnostic because excluded matches
                # are intentionally not stored after per-image matching.
                "matched_mask_iou": (
                    sum(row.matched_iou_sum for row in selected)
                    / sum(row.matched for row in selected)
                    if sum(row.matched for row in selected)
                    else 0.0
                ),
            }
        )
    return output


def _aggregate_completeness_per_class(
    rows: list[CompletenessRow], manifest: dict[str, Any], classes: dict[int, str]
) -> list[dict[str, Any]]:
    output = []
    for domain, selected in _domain_slices(rows).items():
        output.extend(
            _aggregate_completeness_per_class_slice(selected, manifest, classes, domain)
        )
    return output


def _aggregate_completeness_per_class_slice(
    rows: list[CompletenessRow],
    manifest: dict[str, Any],
    classes: dict[int, str],
    domain: str,
) -> list[dict[str, Any]]:
    angles = sorted({row.angle for row in rows})
    train_angles = set(manifest["rotation"]["train_angles"])
    unseen_angles = set(manifest["rotation"]["offline_unseen_val_angles"])
    groups = {
        **{f"angle_{angle:03d}": (angle,) for angle in angles},
        "base": (0,),
        "train_rolls": tuple(sorted(train_angles)),
        "offline_unseen": tuple(sorted(unseen_angles)),
        "all_rolls": tuple(sorted(train_angles | unseen_angles)),
    }
    output = []
    for group_name, group_angles in groups.items():
        selected = [row for row in rows if row.angle in group_angles]
        if not selected:
            continue
        common_support = _common_support_by_sample(selected)
        for class_id, class_name in classes.items():
            gt = sum(
                row.gt_classes[source_index] == class_id
                for row in selected
                for source_index in common_support[row.sample_id]
            )
            found = sum(
                gt_class == class_id
                for row in selected
                for source_index, (gt_class, _pred_class) in row.found.items()
                if source_index in common_support[row.sample_id]
            )
            correct_class = sum(
                gt_class == class_id and pred_class == class_id
                for row in selected
                for source_index, (gt_class, pred_class) in row.found.items()
                if source_index in common_support[row.sample_id]
            )
            output.append(
                {
                    "model_id": rows[0].model_id,
                    "contract_id": rows[0].contract_id,
                    "domain": domain,
                    "group": group_name,
                    "class_id": class_id,
                    "class_name": class_name,
                    "gt_instances": gt,
                    "found_instances": found,
                    "unmatched_gt": gt - found,
                    "class_agnostic_recall": found / gt if gt else 1.0,
                    "correct_class_among_found": correct_class,
                    "class_accuracy_among_found": (
                        correct_class / found if found else 1.0
                    ),
                }
            )
    return output


def _common_support_by_sample(
    rows: list[CompletenessRow],
) -> dict[str, set[int]]:
    supports: dict[str, set[int]] = {}
    for row in rows:
        visible = set(row.gt_classes)
        if row.sample_id in supports:
            supports[row.sample_id].intersection_update(visible)
        else:
            supports[row.sample_id] = visible
    return supports


def _patient_domain(patient_id: str) -> str:
    prefix, separator, _remainder = patient_id.partition(":")
    return prefix.lower() if separator and prefix else "unknown"


def _domain_slices(rows: list[Any]) -> dict[str, list[Any]]:
    grouped: dict[str, list[Any]] = defaultdict(list)
    for row in rows:
        patient_id = (
            row.patient_id if isinstance(row, CompletenessRow) else row["patient_id"]
        )
        grouped[_patient_domain(str(patient_id))].append(row)
    return {"combined": rows, **dict(sorted(grouped.items()))}


def _consistency_summary(rows: list[CompletenessRow]) -> dict[str, Any]:
    by_sample: dict[str, list[CompletenessRow]] = defaultdict(list)
    for row in rows:
        by_sample[row.sample_id].append(row)
    found_all = 0
    base_gt_total = 0
    common_support_total = 0
    excluded_by_clipping = 0
    transitions = 0
    consistent_class = 0
    comparable_class = 0
    for sample_rows in by_sample.values():
        ordered = sorted(sample_rows, key=lambda row: row.angle)
        base = next(row for row in ordered if row.angle == 0)
        base_gt_total += base.gt
        common_support = set(base.gt_classes)
        for row in ordered:
            common_support.intersection_update(row.gt_classes)
        common_support_total += len(common_support)
        excluded_by_clipping += base.gt - len(common_support)
        for source_index in sorted(common_support):
            statuses = [source_index in row.found for row in ordered]
            found_all += int(all(statuses))
            transitions += sum(
                statuses[index - 1] and not statuses[index] and statuses[index + 1]
                for index in range(1, len(statuses) - 1)
            )
            classes = [
                row.found[source_index][1]
                for row in ordered
                if source_index in row.found
            ]
            if len(classes) >= 2:
                comparable_class += 1
                consistent_class += int(len(set(classes)) == 1)
    return {
        "samples": len(by_sample),
        "base_gt_instances": base_gt_total,
        "common_support_gt_instances": common_support_total,
        "excluded_from_consistency_by_clipping": excluded_by_clipping,
        "gt_found_at_every_angle": found_all,
        "gt_found_at_every_angle_rate": (
            found_all / common_support_total if common_support_total else 1.0
        ),
        "present_missing_present_events": transitions,
        "class_consistency_rate": (
            consistent_class / comparable_class if comparable_class else 1.0
        ),
    }


def _inverse_mask(mask: np.ndarray, record: RotationEvalRecord) -> np.ndarray:
    if record.angle == 0 or record.geometry is None:
        return mask
    height, width = mask.shape
    if record.contract_id == "offline_roll_fit_v1":
        expanded_width, expanded_height = record.geometry["expanded_size"]
        expanded = cv2.resize(
            mask.astype(np.uint8),
            (int(expanded_width), int(expanded_height)),
            interpolation=cv2.INTER_NEAREST,
        )
        matrix = np.asarray(record.geometry["matrix"], dtype=np.float64)
        inverse = cv2.invertAffineTransform(matrix)
        restored = cv2.warpAffine(
            expanded,
            inverse,
            (width, height),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
    else:
        matrix = np.asarray(record.geometry["matrix"], dtype=np.float64)
        inverse = cv2.invertAffineTransform(matrix)
        restored = cv2.warpAffine(
            mask.astype(np.uint8),
            inverse,
            (width, height),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
    return restored.astype(bool)


def _bootstrap_rows(
    models: list[dict[str, str]],
    contracts: list[dict[str, Any]],
    rows_by_key: dict[tuple[str, str, int], list[dict[str, Any]]],
    *,
    baseline_id: str,
    iterations: int,
    seed: int,
) -> list[dict[str, Any]]:
    if baseline_id not in {model["id"] for model in models}:
        return []
    output = []
    for model in models:
        if model["id"] == baseline_id:
            continue
        for contract in contracts:
            contract_id = contract["contract_id"]
            for angle in sorted(contract["records_by_angle"]):
                challenger = rows_by_key[(model["id"], contract_id, angle)]
                baseline = rows_by_key[(baseline_id, contract_id, angle)]
                challenger_domains = _domain_slices(challenger)
                baseline_domains = _domain_slices(baseline)
                if set(challenger_domains) != set(baseline_domains):
                    raise ValueError(
                        f"Paired domain coverage differs for {contract_id} angle={angle}"
                    )
                for domain in challenger_domains:
                    output.append(
                        {
                            "model_id": model["id"],
                            "baseline_id": baseline_id,
                            "contract_id": contract_id,
                            "domain": domain,
                            "angle": angle,
                            **_patient_bootstrap(
                                challenger_domains[domain],
                                baseline_domains[domain],
                                iterations,
                                seed,
                            ),
                        }
                    )
    return output


def _patient_bootstrap(
    challenger: list[dict[str, Any]],
    baseline: list[dict[str, Any]],
    iterations: int,
    seed: int,
) -> dict[str, Any]:
    challenger_by_patient = _group_serialized_by_patient(challenger)
    baseline_by_patient = _group_serialized_by_patient(baseline)
    patients = sorted(challenger_by_patient)
    if set(patients) != set(baseline_by_patient):
        raise ValueError("Paired patient coverage differs")
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(iterations):
        sample = rng.choice(patients, size=len(patients), replace=True)
        candidate_matched = sum(
            row["matched"]
            for patient in sample
            for row in challenger_by_patient[patient]
        )
        candidate_gt = sum(
            row["gt"] for patient in sample for row in challenger_by_patient[patient]
        )
        baseline_matched = sum(
            row["matched"] for patient in sample for row in baseline_by_patient[patient]
        )
        baseline_gt = sum(
            row["gt"] for patient in sample for row in baseline_by_patient[patient]
        )
        deltas.append(candidate_matched / candidate_gt - baseline_matched / baseline_gt)
    return {
        "patients": len(patients),
        "iterations": iterations,
        "recall_delta_mean": float(np.mean(deltas)),
        "recall_delta_one_sided_95_low": float(np.percentile(deltas, 5)),
        "recall_delta_ci95_high": float(np.percentile(deltas, 97.5)),
    }


def _recommend(
    models: list[dict[str, str]],
    contracts: list[dict[str, Any]],
    official: list[dict[str, Any]],
    completeness: list[dict[str, Any]],
    consistency: list[dict[str, Any]],
    bootstrap: list[dict[str, Any]],
    selection: dict[str, Any],
) -> dict[str, Any]:
    baseline = str(selection.get("baseline_model_id", "production_v3"))
    model_ids = [model["id"] for model in models]
    if baseline not in model_ids:
        return {
            "model_id": None,
            "reason": "baseline model is absent",
            "markdown": "# Rotation Evaluation\n\nNo recommendation: baseline model is absent.\n",
        }
    _ = official
    comp = {
        (
            row["model_id"],
            row["contract_id"],
            row.get("domain", "combined"),
            row["group"],
        ): row
        for row in completeness
    }
    stable = {
        (row["model_id"], row["contract_id"], row.get("domain", "combined")): row
        for row in consistency
    }
    boot = {
        (
            row["model_id"],
            row["contract_id"],
            row.get("domain", "combined"),
            row["angle"],
        ): row
        for row in bootstrap
    }
    domains_by_contract = {}
    for contract in contracts:
        contract_id = contract["contract_id"]
        domains = sorted(
            {
                domain
                for model_id, row_contract, domain, group in comp
                if model_id == baseline
                and row_contract == contract_id
                and domain != "combined"
                and group == "base"
            }
        )
        domains_by_contract[contract_id] = domains or ["combined"]
    eligible = []
    for model_id in model_ids:
        if model_id == baseline:
            eligible.append(model_id)
            continue
        passes = True
        for contract in contracts:
            contract_id = contract["contract_id"]
            for domain in domains_by_contract[contract_id]:
                base_candidate = comp[(model_id, contract_id, domain, "base")]
                base_reference = comp[(baseline, contract_id, domain, "base")]
                if base_candidate["class_agnostic_recall"] < base_reference[
                    "class_agnostic_recall"
                ] - float(selection.get("max_base_recall_drop", 0.001)):
                    passes = False
                if base_candidate["unmatched_gt"] > base_reference[
                    "unmatched_gt"
                ] + int(selection.get("max_extra_base_unmatched_gt", 10)):
                    passes = False
                if boot[(model_id, contract_id, domain, 0)][
                    "recall_delta_one_sided_95_low"
                ] < -float(selection.get("max_base_recall_drop", 0.001)):
                    passes = False
        if passes:
            eligible.append(model_id)
    winners = {}
    for contract in contracts:
        contract_id = contract["contract_id"]
        domains = domains_by_contract[contract_id]
        roll_angles = [
            angle for angle in sorted(contract["records_by_angle"]) if angle != 0
        ]

        def ranking_key(model_id: str) -> tuple[float, ...]:
            angle_deltas = [
                comp[(model_id, contract_id, domain, f"angle_{angle:03d}")][
                    "class_agnostic_recall"
                ]
                - comp[(baseline, contract_id, domain, f"angle_{angle:03d}")][
                    "class_agnostic_recall"
                ]
                for domain in domains
                for angle in roll_angles
            ]
            unseen_deltas = [
                comp[(model_id, contract_id, domain, "offline_unseen")][
                    "class_agnostic_recall"
                ]
                - comp[(baseline, contract_id, domain, "offline_unseen")][
                    "class_agnostic_recall"
                ]
                for domain in domains
            ]
            all_roll_deltas = [
                comp[(model_id, contract_id, domain, "all_rolls")][
                    "class_agnostic_recall"
                ]
                - comp[(baseline, contract_id, domain, "all_rolls")][
                    "class_agnostic_recall"
                ]
                for domain in domains
            ]
            stability = [
                stable[(model_id, contract_id, domain)]["gt_found_at_every_angle_rate"]
                for domain in domains
            ]
            return (
                min(angle_deltas, default=0.0),
                min(unseen_deltas, default=0.0),
                min(all_roll_deltas, default=0.0),
                float(np.mean(angle_deltas)) if angle_deltas else 0.0,
                float(np.mean(unseen_deltas)) if unseen_deltas else 0.0,
                min(stability, default=0.0),
                -_checkpoint_epoch(model_id),
            )

        winners[contract_id] = max(
            eligible,
            key=ranking_key,
        )
    unique_winners = set(winners.values())
    if len(unique_winners) == 1:
        recommended = next(iter(unique_winners))
        if len(contracts) == 1:
            reason = (
                "best domain-balanced recall candidate that passes separate base "
                f"guardrails for every domain on {contracts[0]['contract_id']}"
            )
        else:
            reason = "same domain-balanced recall winner across all evaluated contracts"
    else:
        recommended = baseline
        reason = f"fit/fixed conclusions conflict ({winners}); keep production baseline"
    lines = [
        "# Stage I Rotation Evaluation",
        "",
        f"Recommendation: **{recommended}**.",
        "",
        reason,
        "",
        "Wrong-class matches count as found teeth in production completeness; they are reported separately.",
        "",
        "| Model | Contract | Domain | Base recall | Unseen recall | All-roll unmatched GT | Found every angle |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for model_id in model_ids:
        for contract in contracts:
            contract_id = contract["contract_id"]
            for domain in domains_by_contract[contract_id]:
                lines.append(
                    f"| {model_id} | {contract_id} | {domain} | "
                    f"{comp[(model_id, contract_id, domain, 'base')]['class_agnostic_recall']:.5f} | "
                    f"{comp[(model_id, contract_id, domain, 'offline_unseen')]['class_agnostic_recall']:.5f} | "
                    f"{comp[(model_id, contract_id, domain, 'all_rolls')]['unmatched_gt']} | "
                    f"{stable[(model_id, contract_id, domain)]['gt_found_at_every_angle_rate']:.5f} |"
                )
    return {
        "model_id": recommended,
        "reason": reason,
        "markdown": "\n".join(lines) + "\n",
    }


def _official_metrics(metrics: Any, classes: dict[int, str]) -> dict[str, Any]:
    mean = [float(value) for value in metrics.mean_results()]
    if len(mean) != 8:
        raise ValueError(f"Expected 8 Ultralytics metrics, got {len(mean)}")
    names = (
        "box_precision",
        "box_recall",
        "box_map50",
        "box_map50_95",
        "mask_precision",
        "mask_recall",
        "mask_map50",
        "mask_map50_95",
    )
    per_class = {}
    for position, class_id_value in enumerate(metrics.ap_class_index):
        class_id = int(class_id_value)
        class_name = classes.get(class_id, str(class_id))
        values = [float(value) for value in metrics.class_result(position)]
        per_class[class_name] = dict(zip(names, values, strict=True))
    return {"overall": dict(zip(names, mean, strict=True)), "per_class": per_class}


def _data_yaml(root: Path, angle: int, manifest: dict[str, Any]) -> Path:
    if angle == 0:
        name = "val_base.yaml"
    elif angle in manifest["rotation"]["train_angles"]:
        name = f"val_train_roll_{angle:03d}.yaml"
    else:
        name = f"val_offline_unseen_roll_{angle:03d}.yaml"
    path = root / "data" / name
    if not path.is_file():
        raise FileNotFoundError(path)
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if payload.get("rotation_contract_id") != manifest["rotation_contract_id"]:
        raise ValueError(f"Rotation contract mismatch in {path}")
    return path


def _serialize_completeness(row: CompletenessRow) -> dict[str, Any]:
    return {
        "contract_id": row.contract_id,
        "model_id": row.model_id,
        "patient_id": row.patient_id,
        "jaw": row.jaw,
        "sample_id": row.sample_id,
        "angle": row.angle,
        "source_gt": row.source_gt,
        "gt": row.gt,
        "not_evaluable_clipped": row.not_evaluable_clipped,
        "matched": row.matched,
        "unmatched_gt": row.unmatched_gt,
        "fp": row.fp,
        "duplicates": row.duplicates,
        "wrong_class": row.wrong_class,
        "matched_iou_sum": row.matched_iou_sum,
        "gt_classes": {str(key): value for key, value in row.gt_classes.items()},
        "found_source_indices": sorted(row.found),
        "found_classes": {
            str(key): [value[0], value[1]] for key, value in row.found.items()
        },
    }


def _group_serialized_by_patient(
    rows: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["patient_id"]].append(row)
    return grouped


def _pair_results(
    results: Iterable[Any], records: list[RotationEvalRecord]
) -> Iterable[tuple[Any, RotationEvalRecord]]:
    count = 0
    for count, result in enumerate(results, start=1):
        if count > len(records):
            raise RuntimeError("YOLO returned more results than inputs")
        yield result, records[count - 1]
    if count != len(records):
        raise RuntimeError(f"YOLO returned {count} results for {len(records)} inputs")


def _chunks(items: list[Any], size: int) -> Iterable[list[Any]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def _angle_group(angle: int, manifest: dict[str, Any]) -> str:
    if angle == 0:
        return "base"
    if angle in manifest["rotation"]["train_angles"]:
        return "train_roll"
    return "offline_unseen"


def _angle_slug(angle: int) -> str:
    return "base" if angle == 0 else f"roll_{angle:03d}"


def _mask_iou(left: np.ndarray, right: np.ndarray) -> float:
    union = np.count_nonzero(left | right)
    return float(np.count_nonzero(left & right) / union) if union else 1.0


_BYTE_POPCOUNT = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(
    axis=1
)


def _pack_mask(mask: np.ndarray) -> np.ndarray:
    return np.packbits(np.asarray(mask, dtype=bool), axis=None)


def _packed_mask_iou(left: np.ndarray, right: np.ndarray) -> float:
    if left.shape != right.shape:
        raise ValueError(f"Packed mask shapes differ: {left.shape} != {right.shape}")
    intersection = int(_BYTE_POPCOUNT[np.bitwise_and(left, right)].sum())
    union = int(_BYTE_POPCOUNT[np.bitwise_or(left, right)].sum())
    return intersection / union if union else 1.0


def _checkpoint_sort_key(path: Path) -> tuple[int, str]:
    match = re.search(r"epoch(\d+)", path.stem)
    return (int(match.group(1)) if match else 10**9, str(path))


def _checkpoint_epoch(model_id: str) -> int:
    match = re.search(r"epoch(\d+)", model_id)
    return int(match.group(1)) if match else 10**9


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

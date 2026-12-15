from __future__ import annotations

import csv
import fnmatch
import glob
import json
import re
from pathlib import Path
from typing import Any, Iterable

import yaml

from .evaluation_metrics import official_segmentation_metrics
from .multiview_evaluation import (
    _aggregate,
    _evaluate_custom_angle,
    _load_image_metrics,
    _load_validation_records,
)


def run_checkpoint_evaluation(
    config_path: str | Path,
    *,
    model_filter: Iterable[str] | None = None,
    suite_filter: Iterable[str] | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    config_path = Path(config_path).resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    output = Path(config["output_root"]).resolve()
    output.mkdir(parents=True, exist_ok=True)
    evaluation = config.get("evaluation") or {}
    official_enabled = bool(evaluation.get("official_enabled", True))
    requested_models = set(model_filter or [])
    requested_suites = set(suite_filter or [])
    models = _expand_models(config.get("models") or [], requested_models)
    suites = _expand_suites(config.get("suites") or [], requested_suites)

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Install ultralytics to evaluate checkpoints") from exc

    overall_rows: list[dict[str, Any]] = []
    class_rows: list[dict[str, Any]] = []
    instance_rows: list[dict[str, Any]] = []
    instance_class_rows: list[dict[str, Any]] = []
    for model_cfg in models:
        model_id = model_cfg["id"]
        print(f"[checkpoint-eval] loading {model_id}: {model_cfg['weights']}", flush=True)
        model = YOLO(model_cfg["weights"])
        for suite in suites:
            suite_id = suite["id"]
            if not _model_supports_suite(model_cfg, suite_id):
                continue
            result_path = output / model_id / f"{suite_id}.json"
            if result_path.is_file() and not overwrite:
                result = json.loads(result_path.read_text(encoding="utf-8"))
            else:
                print(f"[checkpoint-eval] {model_id} / {suite_id}", flush=True)
                classes = _load_classes(Path(suite["data"]))
                if official_enabled:
                    metrics = model.val(
                        data=suite["data"],
                        split="val",
                        imgsz=int(evaluation.get("imgsz", 1024)),
                        batch=int(evaluation.get("batch", 14)),
                        device=evaluation.get("device", 0),
                        iou=float(evaluation.get("iou", 0.7)),
                        rect=bool(evaluation.get("rect", False)),
                        plots=bool(suite.get("plots", evaluation.get("plots", False))),
                        project=str(output / model_id / "ultralytics"),
                        name=suite_id,
                        exist_ok=True,
                        verbose=bool(evaluation.get("verbose", False)),
                    )
                    official = _official_metrics(metrics, classes)
                else:
                    official = {"overall": {}, "per_class": {}}
                exposed = bool(
                    set(model_cfg["train_exposed_domains"]) & set(suite["domains"])
                )
                result = {
                    "model_id": model_id,
                    "weights": model_cfg["weights"],
                    "suite_id": suite_id,
                    "data": suite["data"],
                    "images": _validation_image_count(Path(suite["data"])),
                    "domains": suite["domains"],
                    "train_exposed": exposed,
                    "comparison_status": "train_exposed" if exposed else "unseen_eligible",
                    **official,
                }

            classes = _load_classes(Path(suite["data"]))
            if suite["records"] and (overwrite or "instance" not in result):
                records = _load_suite_records(suite["records"], Path(suite["data"]))
                custom_path = output / model_id / "custom" / f"{suite_id}.jsonl"
                if custom_path.is_file() and not overwrite:
                    image_metrics = _load_image_metrics(custom_path)
                else:
                    print(
                        f"[checkpoint-eval] {model_id} / {suite_id} instance metrics",
                        flush=True,
                    )
                    image_metrics = _evaluate_custom_angle(
                        model,
                        records,
                        eval_cfg=evaluation,
                        class_names=classes,
                    )
                    custom_path.parent.mkdir(parents=True, exist_ok=True)
                    _write_suite_image_metrics(custom_path, image_metrics, records)
                aggregate = _aggregate(image_metrics)
                result["instance_records"] = len(image_metrics)
                result["instance"] = aggregate.summary()
                result["instance_per_class"] = {
                    class_name: aggregate.class_summary(class_id)
                    for class_id, class_name in sorted(classes.items())
                }

            result_path.parent.mkdir(parents=True, exist_ok=True)
            result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

            common = {
                "model_id": result["model_id"],
                "weights": result["weights"],
                "suite_id": result["suite_id"],
                "data": result["data"],
                "images": result["images"],
                "domains": ",".join(result["domains"]),
                "train_exposed": result["train_exposed"],
                "comparison_status": result["comparison_status"],
            }
            overall_rows.append({**common, **result["overall"]})
            for class_name, values in result["per_class"].items():
                class_rows.append({**common, "class_name": class_name, **values})
            if "instance" in result:
                instance_rows.append(
                    {**common, "instance_records": result["instance_records"], **result["instance"]}
                )
                for class_name, values in result["instance_per_class"].items():
                    instance_class_rows.append(
                        {**common, "class_name": class_name, **values}
                    )

    _write_csv(output / "official_metrics.csv", overall_rows)
    _write_csv(output / "official_per_class.csv", class_rows)
    _write_csv(output / "instance_metrics.csv", instance_rows)
    _write_csv(output / "instance_per_class.csv", instance_class_rows)
    summary = {
        "config_path": str(config_path),
        "output_root": str(output),
        "models": [model["id"] for model in models],
        "suites": [suite["id"] for suite in suites],
        "evaluations": len(overall_rows),
        "instance_evaluations": len(instance_rows),
        "official_enabled": official_enabled,
        "official_metrics": str((output / "official_metrics.csv").resolve()),
        "official_per_class": str((output / "official_per_class.csv").resolve()),
        "instance_metrics": str((output / "instance_metrics.csv").resolve()),
        "instance_per_class": str((output / "instance_per_class.csv").resolve()),
    }
    (output / "evaluation_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def _expand_models(
    raw_models: list[dict[str, Any]], requested: set[str]
) -> list[dict[str, Any]]:
    models: list[dict[str, Any]] = []
    for raw in raw_models:
        if not raw.get("enabled", True):
            continue
        base_id = str(raw["id"])
        if requested and base_id not in requested and not any(
            value.startswith(f"{base_id}_") for value in requested
        ):
            continue
        if raw.get("weights"):
            candidates = [Path(str(raw["weights"])).resolve()]
        elif raw.get("weights_glob"):
            candidates = sorted(
                (Path(value).resolve() for value in glob.glob(str(raw["weights_glob"]))),
                key=_checkpoint_sort_key,
            )
        else:
            raise ValueError(f"Model entry needs weights or weights_glob: {raw}")
        if not candidates:
            raise FileNotFoundError(f"No checkpoints match model entry: {raw}")
        for candidate in candidates:
            model_id = base_id if len(candidates) == 1 else f"{base_id}_{candidate.stem}"
            if requested and base_id not in requested and model_id not in requested:
                continue
            if not candidate.is_file():
                raise FileNotFoundError(candidate)
            models.append(
                {
                    "id": model_id,
                    "weights": str(candidate),
                    "train_exposed_domains": [
                        str(value) for value in raw.get("train_exposed_domains", [])
                    ],
                    "include_suites": [str(value) for value in raw.get("include_suites", [])],
                    "exclude_suites": [str(value) for value in raw.get("exclude_suites", [])],
                }
            )
    _validate_unique_ids(models, "model")
    if not models:
        raise ValueError("No models selected")
    return models


def _expand_suites(
    raw_suites: list[dict[str, Any]], requested: set[str]
) -> list[dict[str, Any]]:
    suites: list[dict[str, Any]] = []
    for raw in raw_suites:
        if not raw.get("enabled", True):
            continue
        base_id = str(raw["id"])
        if requested and base_id not in requested:
            if raw.get("data"):
                continue
            glob_prefix = Path(str(raw.get("data_glob", ""))).name.split("*", 1)[0]
            if not any(value.startswith(glob_prefix) for value in requested):
                continue
        if raw.get("data"):
            candidates = [Path(str(raw["data"])).resolve()]
        elif raw.get("data_glob"):
            candidates = sorted(Path(value).resolve() for value in glob.glob(str(raw["data_glob"])))
        else:
            raise ValueError(f"Suite entry needs data or data_glob: {raw}")
        if not candidates:
            raise FileNotFoundError(f"No data YAMLs match suite entry: {raw}")
        for candidate in candidates:
            suite_id = base_id if len(candidates) == 1 else candidate.stem
            if requested and base_id not in requested and suite_id not in requested:
                continue
            if not candidate.is_file():
                raise FileNotFoundError(candidate)
            suites.append(
                {
                    "id": suite_id,
                    "data": str(candidate),
                    "domains": [str(value) for value in raw.get("domains", [])],
                    "plots": bool(raw.get("plots", False)),
                    "records": _resolve_record_paths(raw.get("records", [])),
                }
            )
    _validate_unique_ids(suites, "suite")
    if not suites:
        raise ValueError("No evaluation suites selected")
    return suites


def _official_metrics(metrics: Any, classes: dict[int, str]) -> dict[str, Any]:
    return official_segmentation_metrics(metrics, classes)


def _model_supports_suite(model: dict[str, Any], suite_id: str) -> bool:
    included = model.get("include_suites") or []
    excluded = model.get("exclude_suites") or []
    if included and not any(fnmatch.fnmatchcase(suite_id, pattern) for pattern in included):
        return False
    return not any(fnmatch.fnmatchcase(suite_id, pattern) for pattern in excluded)


def _resolve_record_paths(raw: Any) -> list[str]:
    values = [raw] if isinstance(raw, (str, Path)) else list(raw or [])
    paths = [Path(str(value)).resolve() for value in values]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Validation records not found: {path}")
    return [str(path) for path in paths]


def _load_suite_records(record_paths: list[str], data_yaml: Path) -> list[dict[str, Any]]:
    expected_images = _validation_image_paths(data_yaml)
    by_image: dict[Path, dict[str, Any]] = {}
    for record_path in record_paths:
        for record in _load_validation_records(Path(record_path)):
            image_path = Path(record["image_path"]).resolve()
            if image_path in by_image:
                raise ValueError(f"Duplicate validation record for {image_path}")
            by_image[image_path] = record
    missing = [str(path) for path in expected_images if path not in by_image]
    if missing:
        raise ValueError(
            f"Validation records do not cover {len(missing)} suite images: {missing[:10]}"
        )
    return [by_image[path] for path in expected_images]


def _write_suite_image_metrics(
    path: Path, rows: list[Any], records: list[dict[str, Any]]
) -> None:
    if len(rows) != len(records):
        raise ValueError(
            f"Instance metric rows ({len(rows)}) do not match records ({len(records)})"
        )
    payloads = []
    for row, record in zip(rows, records, strict=True):
        payloads.append(
            json.dumps(
                {
                    "patient_id": row.patient_id,
                    "jaw": row.jaw,
                    "file_name": row.file_name,
                    "domain": record.get("domain"),
                    "case_id": record.get("case_id"),
                    "phi": int(record["phi"]),
                    "theta": int(record["theta"]),
                    "canonical_slot": record.get("canonical_slot"),
                    "validation_origin": record.get("validation_origin"),
                    "tp": row.tp,
                    "fp": row.fp,
                    "fn": row.fn,
                    "wrong_class": row.wrong_class,
                    "matched_iou_sum": row.matched_iou_sum,
                    "matched_iou_count": row.matched_iou_count,
                    "per_class_tp": dict(row.per_class_tp),
                    "per_class_fp": dict(row.per_class_fp),
                    "per_class_fn": dict(row.per_class_fn),
                    "error_reasons": dict(row.error_reasons),
                },
                sort_keys=True,
            )
        )
    path.write_text("\n".join(payloads) + ("\n" if payloads else ""), encoding="utf-8")


def _load_classes(data_yaml: Path) -> dict[int, str]:
    payload = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    names = payload.get("names")
    if isinstance(names, list):
        return {index: str(value) for index, value in enumerate(names)}
    if isinstance(names, dict):
        return {int(key): str(value) for key, value in names.items()}
    raise ValueError(f"Missing class names in {data_yaml}")


def _validation_image_count(data_yaml: Path) -> int:
    return len(_validation_image_paths(data_yaml))


def _validation_image_paths(data_yaml: Path) -> list[Path]:
    payload = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    value = payload.get("val")
    if not value:
        raise ValueError(f"Missing val source in {data_yaml}")
    path = Path(str(value))
    if not path.is_absolute():
        root = Path(str(payload.get("path", data_yaml.parent)))
        if not root.is_absolute():
            root = (data_yaml.parent / root).resolve()
        path = root / path
    path = path.resolve()
    if path.is_file():
        images = []
        for line in path.read_text(encoding="utf-8").splitlines():
            value = line.strip()
            if not value:
                continue
            image = Path(value)
            images.append((path.parent / image).resolve() if not image.is_absolute() else image.resolve())
        return images
    if path.is_dir():
        suffixes = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
        return sorted(item.resolve() for item in path.rglob("*") if item.suffix.lower() in suffixes)
    raise FileNotFoundError(path)


def _checkpoint_sort_key(path: Path) -> tuple[int, int, str]:
    fixed = {"best": 0, "last": 1}
    if path.stem in fixed:
        return fixed[path.stem], -1, path.name
    match = re.fullmatch(r"epoch(\d+)", path.stem)
    return (2, int(match.group(1)), path.name) if match else (3, -1, path.name)


def _validate_unique_ids(rows: list[dict[str, Any]], label: str) -> None:
    ids = [str(row["id"]) for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Expanded {label} IDs are not unique")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

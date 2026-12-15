from __future__ import annotations

import json
import multiprocessing
import random
import re
import shutil
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, TextIO

import cv2
import numpy as np
import yaml
from PIL import Image

from .image_io import convert_to_rgb


BACKGROUND_RGB = (0, 0, 0)
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


class PrepareLogger:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file: TextIO = self.path.open("w", encoding="utf-8")
        self._last_progress_len = 0

    def close(self) -> None:
        self._finish_progress_line()
        self._file.close()

    def log(self, message: str, *, console: bool = False) -> None:
        self._finish_progress_line()
        self._file.write(message + "\n")
        self._file.flush()
        if console:
            print(message)

    def progress(self, *, split: str, index: int, total: int, file_name: str) -> None:
        if total <= 0:
            return
        width = 24
        done = int(width * index / total)
        bar = "#" * done + "-" * (width - done)
        message = f"Preparing {split}: [{bar}] {index}/{total} {file_name}"
        padding = " " * max(0, self._last_progress_len - len(message))
        print("\r" + message + padding, end="", flush=True)
        self._last_progress_len = len(message)
        self._file.write(message + "\n")
        self._file.flush()

    def _finish_progress_line(self) -> None:
        if self._last_progress_len:
            print()
            self._last_progress_len = 0


@dataclass(frozen=True)
class ToothInstance:
    fdi: int
    class_id: int
    color: tuple[int, int, int]
    polygon: list[tuple[float, float]]
    mask_area_px: int
    kept_contour_area_px: float
    discarded_fragments: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class CaseView:
    case_name: str
    split_group: str
    case_id: str
    jaw: str
    file_name_hm: str
    file_name_gt: str
    phi: float
    theta: float
    width: int | None
    height: int | None
    case_dir: Path
    source_json: str

    @property
    def is_augmented(self) -> bool:
        return not (_is_zero_angle(self.phi) and _is_zero_angle(self.theta))

    @property
    def angle_key(self) -> tuple[float, float]:
        return (_angle_key(self.phi), _angle_key(self.theta))


@dataclass(frozen=True)
class PreparedViewResult:
    record: CaseView
    output_file_name: str
    width: int
    height: int
    instances: list[ToothInstance]
    discarded_stats: dict[str, Any]


_SPLIT_WORKER_CONTEXT: dict[str, Any] | None = None


def build_fdi_to_class(config: dict[str, Any]) -> dict[int, int]:
    names_raw = config.get("classes", {}).get("names", {})
    name_to_id = {str(v): int(k) for k, v in names_raw.items()}
    fdi_map = config.get("classes", {}).get("fdi_map", {})
    out: dict[int, int] = {}
    for class_name, fdis in fdi_map.items():
        if class_name not in name_to_id:
            raise ValueError(f"fdi_map class is not in classes.names: {class_name}")
        class_id = name_to_id[class_name]
        for fdi in fdis:
            fdi_i = int(fdi)
            if fdi_i in out:
                raise ValueError(f"FDI {fdi_i} is mapped more than once")
            out[fdi_i] = class_id
    return out


def prepare_yolo_dataset(config: dict[str, Any]) -> dict[str, Any]:
    data_cfg = config["data"]
    out_dir = Path(data_cfg["yolo_dataset_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = PrepareLogger(out_dir / "prepare_log.txt")
    cases_root = Path(data_cfg["cases_root"])
    try:
        logger.log("Tooth YOLO prepare started.", console=True)
        logger.log(f"cases_root: {cases_root}")
        logger.log(f"yolo_dataset_dir: {out_dir}")
        resume = bool(config.get("prepare", {}).get("resume", False))
        logger.log(f"resume: {resume}", console=True)
        fdi_to_class = build_fdi_to_class(config)
        class_names = normalize_class_names(config["classes"]["names"])
        legend = load_legend(data_cfg["legend_path"], fdi_to_class)
        views = load_case_views(
            cases_root=cases_root,
            pattern=str(data_cfg.get("case_json_name_pattern", "*.json")),
            split_group_mode=str(data_cfg.get("split_group_mode", "case_name")),
            input_image_field=str(data_cfg.get("input_image_field", "file_name_hm")),
            default_phi=data_cfg.get("default_phi"),
            default_theta=data_cfg.get("default_theta"),
        )
        if not views:
            raise ValueError(f"No case views loaded from {cases_root}")

        all_loaded_views = list(views)
        base_case_names_before_revision_filter = sorted({v.case_name for v in views if not v.is_augmented})
        selected_case_names, dropped_revision_case_names = select_primary_case_names(base_case_names_before_revision_filter)
        dropped_revision_case_name_set = set(dropped_revision_case_names)
        dropped_revision_views = sum(1 for v in all_loaded_views if v.case_name in dropped_revision_case_name_set)
        if dropped_revision_case_name_set:
            views = [v for v in views if v.case_name not in dropped_revision_case_name_set]
            logger.log(
                "Dropped non-primary case revisions before split: "
                f"{len(dropped_revision_case_names)} cases, {dropped_revision_views} views, "
                "policy=lowest numeric suffix",
                console=True,
            )

        views, dropped_duplicate_case_ids, dropped_duplicate_case_id_views = drop_duplicate_case_ids(views)
        if dropped_duplicate_case_ids:
            logger.log(
                "Dropped duplicate case_id variants before split: "
                f"{len(dropped_duplicate_case_ids)} case names, {dropped_duplicate_case_id_views} views, "
                "policy=lowest numeric case_id per case_name",
                console=True,
            )

        base_split_groups = sorted({v.split_group for v in views if not v.is_augmented})
        if not base_split_groups:
            raise ValueError("No base views found. Expected at least one phi=0, theta=0 view.")
        augmented_without_base = sorted({v.split_group for v in views if v.is_augmented} - set(base_split_groups))
        if augmented_without_base:
            raise ValueError(
                "Augmented views must inherit a base split group with a phi=0, theta=0 view: "
                + ", ".join(augmented_without_base[:20])
            )

        train_case_names, val_case_names = split_case_ids(
            base_split_groups,
            val_fraction=float(data_cfg.get("val_fraction", 0.15)),
            fixed_val_cases=data_cfg.get("fixed_val_cases"),
            seed=int(config.get("train", {}).get("seed", 42)),
        )

        train_records, skipped_train = select_views(
            [v for v in views if v.split_group in train_case_names],
            policy=str(data_cfg.get("train_view_policy", "all_views")),
            angles=data_cfg.get("train_angles"),
            split="train",
        )
        val_records, skipped_val = select_views(
            [v for v in views if v.split_group in val_case_names],
            policy=str(data_cfg.get("val_view_policy", "all_views")),
            angles=data_cfg.get("val_angles"),
            split="val",
        )
        logger.log(
            f"Loaded {len(views)} views from {len(base_split_groups)} split groups. "
            f"train_images={len(train_records)}, val_images={len(val_records)}",
            console=True,
        )
        write_metadata = bool(config.get("prepare", {}).get("write_metadata", True))
        workers = int(config.get("prepare", {}).get("workers", 1))
        if workers < 1:
            raise ValueError(f"prepare.workers must be >= 1, got {workers}")
        logger.log(f"write_metadata: {write_metadata}", console=True)
        logger.log(f"prepare workers: {workers}", console=True)

        discarded_stats = empty_discarded_fragment_stats()
        for split, records in (("train", train_records), ("val", val_records)):
            split_discarded_stats = write_split(
                records,
                split=split,
                out_dir=out_dir,
                legend=legend,
                fdi_to_class=fdi_to_class,
                input_config=config.get("input", {}),
                mask_config=config.get("mask_to_polygon", {}),
                logger=logger,
                resume=resume,
                write_metadata=write_metadata,
                workers=workers,
            )
            merge_discarded_fragment_stats(discarded_stats, split_discarded_stats)
        write_data_yaml(out_dir, class_names)
        split_path = write_split_manifest(
            out_dir=out_dir,
            train_case_names=train_case_names,
            val_case_names=val_case_names,
            train_records=train_records,
            val_records=val_records,
            skipped_train=skipped_train,
            skipped_val=skipped_val,
            data_cfg=data_cfg,
            dropped_revision_case_names=dropped_revision_case_names,
            dropped_revision_views=dropped_revision_views,
            dropped_duplicate_case_ids=dropped_duplicate_case_ids,
            dropped_duplicate_case_id_views=dropped_duplicate_case_id_views,
        )

        summary = {
            "train_images": len(train_records),
            "val_images": len(val_records),
            "train_cases": len(train_case_names),
            "val_cases": len(val_case_names),
            "train_base_views": sum(1 for v in train_records if not v.is_augmented),
            "train_aug_views": sum(1 for v in train_records if v.is_augmented),
            "val_base_views": sum(1 for v in val_records if not v.is_augmented),
            "val_aug_views": sum(1 for v in val_records if v.is_augmented),
            "skipped_train_views": len(skipped_train),
            "skipped_val_views": len(skipped_val),
            "skipped_train_views_by_angle": count_by_angle(skipped_train),
            "skipped_val_views_by_angle": count_by_angle(skipped_val),
            "views_by_phi_theta": count_by_angle(views),
            "case_revision_policy": "keep_lowest_numeric_suffix_per_family",
            "cases_before_revision_filter": len(base_case_names_before_revision_filter),
            "dropped_revision_cases": len(dropped_revision_case_names),
            "dropped_revision_views": dropped_revision_views,
            "case_id_duplicate_policy": "keep_lowest_numeric_case_id_per_case_name",
            "dropped_duplicate_case_id_case_names": len(dropped_duplicate_case_ids),
            "dropped_duplicate_case_id_views": dropped_duplicate_case_id_views,
            "out_dir": str(out_dir),
            "log_path": str(logger.path),
            "split_path": str(split_path),
            "resume": resume,
            "write_metadata": write_metadata,
            "workers": workers,
            "reused_views": discarded_stats["reused_views"],
            "written_views": discarded_stats["written_views"],
            "discarded_fragments_count": discarded_stats["count"],
            "discarded_fragments_area_px_total": discarded_stats["area_px_total"],
            "discarded_fragments_by_reason": discarded_stats["by_reason"],
        }
        summary_path = out_dir / "prepare_summary.json"
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        logger.log(f"Wrote split manifest: {split_path}", console=True)
        logger.log(f"Wrote summary: {summary_path}", console=True)
        logger.log(f"Wrote log: {logger.path}", console=True)
        return summary
    finally:
        logger.close()


def load_legend(path: str | Path, fdi_to_class: dict[int, int]) -> dict[tuple[str, tuple[int, int, int]], int]:
    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get("legend") if isinstance(payload, dict) else payload
    if not isinstance(rows, list):
        raise ValueError(f"legend must contain a list or a 'legend' list: {path}")

    legend: dict[tuple[str, tuple[int, int, int]], int] = {}
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"legend[{index}] must be an object")
        jaw = _required_str(row, "jaw", path).lower()
        color = _parse_rgb(row.get("color"), f"legend[{index}].color")
        fdi = _parse_int(row.get("fdi"), f"legend[{index}].fdi")
        key = (jaw, color)
        previous = legend.get(key)
        if previous is not None and previous != fdi:
            raise ValueError(
                f"legend: color {list(color)} is mapped to both FDI {previous} and FDI {fdi} "
                f"for jaw={jaw}"
            )
        if fdi not in fdi_to_class:
            raise ValueError(
                f"FDI {fdi} (color {list(color)}, jaw={jaw}) is not present in classes.fdi_map. "
                "Check config."
            )
        legend[key] = fdi
    return legend


def load_case_views(
    cases_root: Path,
    pattern: str,
    split_group_mode: str = "case_name",
    input_image_field: str = "file_name_hm",
    default_phi: Any = None,
    default_theta: Any = None,
) -> list[CaseView]:
    if not cases_root.exists():
        raise FileNotFoundError(f"cases_root does not exist: {cases_root}")
    views: list[CaseView] = []
    for json_path in sorted(cases_root.rglob(pattern)):
        if json_path.name == "legend.json":
            continue
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        items = payload.get("images") if isinstance(payload, dict) else None
        if not isinstance(items, list):
            raise ValueError(f"Case JSON must contain images list: {json_path}")
        for item in items:
            views.append(
                parse_case_view(
                    item,
                    json_path,
                    split_group_mode=split_group_mode,
                    input_image_field=input_image_field,
                    default_phi=default_phi,
                    default_theta=default_theta,
                )
            )
    return views


def parse_case_view(
    item: Any,
    source: Path,
    *,
    split_group_mode: str = "case_name",
    input_image_field: str = "file_name_hm",
    default_phi: Any = None,
    default_theta: Any = None,
) -> CaseView:
    if not isinstance(item, dict):
        raise ValueError(f"Case image item must be an object: {source}")
    if not input_image_field:
        raise ValueError("data.input_image_field must not be empty")
    phi = _parse_float_or_default(item, "phi", default_phi, source)
    theta = _parse_float_or_default(item, "theta", default_theta, source)
    case_name = _required_str(item, "case_name", source)
    return CaseView(
        case_name=case_name,
        split_group=split_group_from_case_name(case_name, split_group_mode),
        case_id=_required_str(item, "case_id", source),
        jaw=_required_str(item, "jaw", source).lower(),
        file_name_hm=_required_str(item, input_image_field, source),
        file_name_gt=_required_str(item, "file_name_gt", source),
        phi=phi,
        theta=theta,
        width=_optional_int(item.get("width"), "width", str(source)),
        height=_optional_int(item.get("height"), "height", str(source)),
        case_dir=source.parent,
        source_json=str(source),
    )


def split_group_from_case_name(case_name: str, mode: str = "case_name") -> str:
    mode = str(mode).lower()
    if mode == "case_name":
        return case_name
    if mode == "secondary_patient_prefix":
        return strip_secondary_jaw_marker(case_name)
    if mode == "secondary_patient_id":
        return secondary_patient_id(case_name)
    raise ValueError(
        "Unsupported data.split_group_mode: "
        f"{mode!r}. Supported: case_name, secondary_patient_prefix, secondary_patient_id"
    )


def strip_secondary_jaw_marker(case_name: str) -> str:
    value = str(case_name).strip()
    value = re.sub(r"-(?:upperjaw|lowerjaw)$", "", value, flags=re.IGNORECASE)
    value = re.sub(r"\s+(?:upperjawscan|lowerjawscan)$", "", value, flags=re.IGNORECASE)
    return value.strip()


def secondary_patient_id(case_name: str) -> str:
    value = strip_secondary_jaw_marker(case_name)
    match = re.match(r"^((?:[A-Za-z]{2})?\d+)", value)
    if match:
        return match.group(1).upper()
    fallback = value.casefold()
    if not fallback:
        raise ValueError(f"Cannot derive Secondary patient ID from empty case_name: {case_name!r}")
    return fallback


def select_views(
    views: list[CaseView],
    *,
    policy: str,
    angles: Any,
    split: str,
) -> tuple[list[CaseView], list[CaseView]]:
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


def select_primary_case_names(case_names: list[str]) -> tuple[set[str], list[str]]:
    selected_by_family: dict[str, str] = {}
    for case_name in sorted(case_names):
        family, revision = case_family_and_revision(case_name)
        current = selected_by_family.get(family)
        if current is None:
            selected_by_family[family] = case_name
            continue
        _current_family, current_revision = case_family_and_revision(current)
        if (revision, case_name) < (current_revision, current):
            selected_by_family[family] = case_name

    selected = set(selected_by_family.values())
    dropped = sorted(case_name for case_name in case_names if case_name not in selected)
    return selected, dropped


def drop_duplicate_case_ids(views: list[CaseView]) -> tuple[list[CaseView], list[str], int]:
    case_ids_by_case_name: dict[str, set[str]] = {}
    for view in views:
        if not view.is_augmented:
            case_ids_by_case_name.setdefault(view.case_name, set()).add(view.case_id)

    selected_case_id_by_case_name: dict[str, str] = {}
    dropped_case_names: list[str] = []
    for case_name, case_ids in sorted(case_ids_by_case_name.items()):
        if len(case_ids) <= 1:
            continue
        selected_case_id_by_case_name[case_name] = sorted(case_ids, key=case_id_sort_key)[0]
        dropped_case_names.append(case_name)

    if not selected_case_id_by_case_name:
        return views, [], 0

    filtered: list[CaseView] = []
    dropped_views = 0
    for view in views:
        selected_case_id = selected_case_id_by_case_name.get(view.case_name)
        if selected_case_id is not None and view.case_id != selected_case_id:
            dropped_views += 1
            continue
        filtered.append(view)
    return filtered, dropped_case_names, dropped_views


def case_family_and_revision(case_name: str) -> tuple[str, int]:
    family, sep, suffix = case_name.rpartition("_")
    if sep and suffix.isdigit():
        return family, int(suffix)
    return case_name, 0


def case_id_sort_key(case_id: str) -> tuple[int, int | str]:
    text = str(case_id)
    if text.isdigit():
        return (0, int(text))
    return (1, text)


def parse_angle_set(value: Any, split: str) -> set[tuple[float, float]]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{split}_angles must be a non-empty list when {split}_view_policy=selected_angles")
    out: set[tuple[float, float]] = set()
    for index, item in enumerate(value):
        if not isinstance(item, dict):
            raise ValueError(f"{split}_angles[{index}] must be an object with phi/theta")
        out.add((_angle_key(_parse_float_required(item, "phi", f"{split}_angles[{index}]")), _angle_key(_parse_float_required(item, "theta", f"{split}_angles[{index}]"))))
    return out


def split_case_ids(
    case_ids: list[str],
    *,
    val_fraction: float,
    fixed_val_cases: str | list[str] | None,
    seed: int,
) -> tuple[set[str], set[str]]:
    all_cases = set(case_ids)
    if fixed_val_cases:
        if isinstance(fixed_val_cases, list):
            val_cases = {str(x).strip() for x in fixed_val_cases if str(x).strip()}
        else:
            fixed_path = Path(fixed_val_cases)
            val_cases = {
                line.strip()
                for line in fixed_path.read_text(encoding="utf-8").splitlines()
                if line.strip() and not line.strip().startswith("#")
            }
        missing = sorted(val_cases - all_cases)
        if missing:
            raise ValueError("fixed_val_cases contains unknown case names: " + ", ".join(missing[:20]))
        return all_cases - val_cases, val_cases

    shuffled = list(case_ids)
    random.Random(seed).shuffle(shuffled)
    if len(shuffled) <= 1:
        val_count = 0
    else:
        val_count = max(1, int(round(len(shuffled) * val_fraction)))
        val_count = min(val_count, len(shuffled) - 1)
    val_cases = set(shuffled[:val_count])
    return set(shuffled[val_count:]), val_cases


def write_split(
    records: list[CaseView],
    *,
    split: str,
    out_dir: Path,
    legend: dict[tuple[str, tuple[int, int, int]], int],
    fdi_to_class: dict[int, int],
    input_config: dict[str, Any],
    mask_config: dict[str, Any],
    logger: PrepareLogger,
    resume: bool = False,
    write_metadata: bool = True,
    workers: int = 1,
) -> dict[str, Any]:
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")
    image_out = out_dir / "images" / split
    label_out = out_dir / "labels" / split
    metadata_out = out_dir / "metadata" / split
    for path in (image_out, label_out):
        if path.exists() and not resume:
            shutil.rmtree(path)
        path.mkdir(parents=True, exist_ok=True)
    if metadata_out.exists():
        shutil.rmtree(metadata_out)
    if write_metadata:
        metadata_out.mkdir(parents=True, exist_ok=True)

    _check_output_name_collisions(records, split)
    expected_stems = {Path(record.file_name_hm).stem for record in records}
    if resume:
        cleanup_stale_split_outputs(image_out, label_out, expected_stems)
    discarded_stats = empty_discarded_fragment_stats()
    metadata_by_case: dict[str, dict[str, Any]] = {}

    worker_context = {
        "image_out": image_out,
        "label_out": label_out,
        "legend": legend,
        "fdi_to_class": fdi_to_class,
        "input_config": input_config,
        "mask_config": mask_config,
        "resume": resume,
        "write_metadata": write_metadata,
    }
    if workers == 1:
        results: Iterator[PreparedViewResult] = (
            _prepare_split_view(record, worker_context) for record in records
        )
    else:
        results = _iter_parallel_split_results(records, worker_context, workers)

    total = len(records)
    for index, result in enumerate(results, start=1):
        record = result.record
        logger.progress(split=split, index=index, total=total, file_name=record.file_name_hm)
        merge_discarded_fragment_stats(discarded_stats, result.discarded_stats)
        if not write_metadata:
            continue
        case_metadata = metadata_by_case.setdefault(
            record.case_name,
            {
                "case_name": record.case_name,
                "split_group": record.split_group,
                "split": split,
                "case_ids": [],
                "views": [],
            },
        )
        if record.case_id not in case_metadata["case_ids"]:
            case_metadata["case_ids"].append(record.case_id)
        case_metadata["views"].append({
            "file_name": result.output_file_name,
            "source_hm": record.file_name_hm,
            "source_gt": record.file_name_gt,
            "split_group": record.split_group,
            "jaw": record.jaw,
            "phi": record.phi,
            "theta": record.theta,
            "is_augmented": record.is_augmented,
            "width": result.width,
            "height": result.height,
            "instances": [
                {
                    "fdi": inst.fdi,
                    "class_id": inst.class_id,
                    "color": list(inst.color),
                    "mask_area_px": inst.mask_area_px,
                    "polygon_points": len(inst.polygon),
                }
                for inst in result.instances
            ],
        })

    for case_name, metadata in sorted(metadata_by_case.items()):
        metadata["case_ids"] = sorted(metadata["case_ids"])
        metadata["views"].sort(key=lambda item: (str(item["jaw"]), float(item["phi"]), float(item["theta"]), str(item["file_name"])))
        (metadata_out / f"{case_name}.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return discarded_stats


def _init_split_worker(context: dict[str, Any]) -> None:
    global _SPLIT_WORKER_CONTEXT
    _SPLIT_WORKER_CONTEXT = context
    # OpenCV's own thread pool would otherwise multiply the requested process count.
    cv2.setNumThreads(1)


def _prepare_split_view_in_worker(record: CaseView) -> PreparedViewResult:
    if _SPLIT_WORKER_CONTEXT is None:
        raise RuntimeError("Split worker context was not initialized")
    return _prepare_split_view(record, _SPLIT_WORKER_CONTEXT)


def _iter_parallel_split_results(
    records: list[CaseView],
    context: dict[str, Any],
    workers: int,
) -> Iterator[PreparedViewResult]:
    # Keep the queue bounded: this dataset can contain hundreds of thousands of views.
    record_iter = iter(records)
    max_pending = max(workers * 4, workers)
    executor = ProcessPoolExecutor(
        max_workers=workers,
        # OpenCV may have created threads before the pool starts.
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_init_split_worker,
        initargs=(context,),
    )
    pending: set[Future[PreparedViewResult]] = set()
    try:
        for _ in range(max_pending):
            try:
                record = next(record_iter)
            except StopIteration:
                break
            pending.add(executor.submit(_prepare_split_view_in_worker, record))

        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                yield future.result()
                try:
                    record = next(record_iter)
                except StopIteration:
                    continue
                pending.add(executor.submit(_prepare_split_view_in_worker, record))
    except BaseException:
        for future in pending:
            future.cancel()
        executor.shutdown(wait=True, cancel_futures=True)
        raise
    else:
        executor.shutdown(wait=True)


def _prepare_split_view(record: CaseView, context: dict[str, Any]) -> PreparedViewResult:
    image_out = Path(context["image_out"])
    label_out = Path(context["label_out"])
    legend = context["legend"]
    fdi_to_class = context["fdi_to_class"]
    input_config = context["input_config"]
    mask_config = context["mask_config"]
    resume = bool(context["resume"])
    write_metadata = bool(context["write_metadata"])

    hm_path = record.case_dir / record.file_name_hm
    gt_path = record.case_dir / record.file_name_gt
    if not hm_path.exists():
        raise FileNotFoundError(f"HM image not found: {hm_path}")

    with Image.open(hm_path) as hm_image:
        hm_size = hm_image.size
    output_id = Path(record.file_name_hm).stem
    dst = image_out / f"{output_id}.png"
    label_path = label_out / f"{output_id}.txt"
    can_reuse = resume and dst.exists() and label_path.exists()
    instances: list[ToothInstance] = []
    view_stats = empty_discarded_fragment_stats()

    if can_reuse:
        view_stats["reused_views"] += 1
        with Image.open(dst) as output_image:
            width, height = output_image.size
        if (width, height) != hm_size:
            raise ValueError(
                f"{record.file_name_hm}: existing resumed image size {(width, height)} "
                f"does not match source size {hm_size}"
            )
        if write_metadata:
            if not gt_path.exists():
                raise FileNotFoundError(f"GT image not found: {gt_path}")
            gt_rgb = load_gt_rgb(gt_path)
            gt_size = (int(gt_rgb.shape[1]), int(gt_rgb.shape[0]))
            validate_sizes(record, hm_size, gt_size)
            instances = extract_instances_from_gt(
                gt_rgb,
                record=record,
                legend=legend,
                fdi_to_class=fdi_to_class,
                mask_config=mask_config,
            )
    else:
        if not gt_path.exists():
            raise FileNotFoundError(f"GT image not found: {gt_path}")
        gt_rgb = load_gt_rgb(gt_path)
        gt_size = (int(gt_rgb.shape[1]), int(gt_rgb.shape[0]))
        validate_sizes(record, hm_size, gt_size)
        instances = extract_instances_from_gt(
            gt_rgb,
            record=record,
            legend=legend,
            fdi_to_class=fdi_to_class,
            mask_config=mask_config,
        )
        view_stats["written_views"] += 1
        width, height = convert_to_rgb(hm_path, dst, input_config)
        if (width, height) != hm_size:
            raise ValueError(
                f"{record.file_name_hm}: converted image size changed from {hm_size} to {(width, height)}"
            )
        label_lines = [instance_to_yolo_line(instance, width, height) for instance in instances]
        label_path.write_text(
            "\n".join(label_lines) + ("\n" if label_lines else ""),
            encoding="utf-8",
        )

    for instance in instances:
        add_discarded_fragments(view_stats, instance.discarded_fragments)
    return PreparedViewResult(
        record=record,
        output_file_name=dst.name,
        width=width,
        height=height,
        instances=instances,
        discarded_stats=view_stats,
    )


def load_gt_rgb(path: Path) -> np.ndarray:
    arr = np.asarray(Image.open(path))
    if arr.ndim == 3 and arr.shape[2] == 4:
        return arr[..., :3].astype(np.uint8, copy=False)
    if arr.ndim == 3 and arr.shape[2] == 3:
        return arr.astype(np.uint8, copy=False)
    raise ValueError(f"Unsupported GT image shape for {path}: {arr.shape}. Expected RGB or RGBA.")


def validate_sizes(record: CaseView, hm_size: tuple[int, int], gt_size: tuple[int, int]) -> None:
    if hm_size != gt_size:
        raise ValueError(f"{record.case_name} {record.file_name_hm}: hm.size={hm_size}, gt.size={gt_size}")
    if record.width is not None and record.height is not None:
        expected = (record.width, record.height)
        if hm_size != expected:
            raise ValueError(f"{record.case_name} {record.file_name_hm}: json size={expected}, image size={hm_size}")


def extract_instances_from_gt(
    gt_rgb: np.ndarray,
    *,
    record: CaseView,
    legend: dict[tuple[str, tuple[int, int, int]], int],
    fdi_to_class: dict[int, int],
    mask_config: dict[str, Any],
) -> list[ToothInstance]:
    unique_colors, counts = np.unique(gt_rgb.reshape(-1, 3), axis=0, return_counts=True)
    color_counts = {
        tuple(int(x) for x in color.tolist()): int(count)
        for color, count in zip(unique_colors, counts, strict=True)
    }
    gt_colors = {color for color in color_counts if color != BACKGROUND_RGB}
    legend_colors = {color for jaw, color in legend if jaw == record.jaw}
    unknown = sorted(gt_colors - legend_colors)
    unknown_policy = str(mask_config.get("unknown_color_policy", "error")).lower()
    if unknown_policy != "error":
        raise ValueError(f"Unsupported unknown_color_policy: {unknown_policy}")
    if unknown:
        details = ", ".join(f"{list(color)}: {color_counts[color]} pixels" for color in unknown[:20])
        raise ValueError(f"Unknown GT colors for {record.case_name} {record.file_name_gt} jaw={record.jaw}: {details}")

    instances: list[ToothInstance] = []
    min_area = float(mask_config.get("min_area_px", 20))
    for color in sorted(gt_colors, key=lambda c: legend[(record.jaw, c)]):
        if color_counts[color] < min_area:
            continue
        fdi = legend[(record.jaw, color)]
        if fdi not in fdi_to_class:
            raise ValueError(
                f"FDI {fdi} (color {list(color)}, jaw={record.jaw}) is not present in classes.fdi_map. "
                "Check config."
            )
        mask = np.all(gt_rgb == np.array(color, dtype=np.uint8), axis=-1)
        instance = mask_to_instance(mask, color=color, fdi=fdi, class_id=fdi_to_class[fdi], mask_config=mask_config)
        if instance is not None:
            instances.append(instance)
    return instances


def mask_to_instance(
    mask: np.ndarray,
    *,
    color: tuple[int, int, int],
    fdi: int,
    class_id: int,
    mask_config: dict[str, Any],
) -> ToothInstance | None:
    mask_area = int(mask.sum())
    work = mask.astype(np.uint8) * 255
    policy = str(mask_config.get("multi_contour_policy", "largest")).lower()
    if policy != "largest":
        raise ValueError(f"Unsupported multi_contour_policy: {policy}")
    kernel_size = int(mask_config.get("morph_close_kernel", 0) or 0)
    if kernel_size > 0:
        kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
        work = cv2.morphologyEx(work, cv2.MORPH_CLOSE, kernel)

    contours, _hierarchy = cv2.findContours(work, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = float(mask_config.get("min_area_px", 20))
    contour_items = [{"contour": c, "area_px": float(cv2.contourArea(c))} for c in contours]
    valid = [item for item in contour_items if item["area_px"] >= min_area]
    if not valid:
        return None
    valid.sort(key=lambda item: item["area_px"], reverse=True)
    kept = valid[0]
    discarded: list[dict[str, Any]] = []
    for item in contour_items:
        if item is kept:
            continue
        reason = "below_min_area" if item["area_px"] < min_area else "non_largest"
        discarded.append({"area_px": item["area_px"], "reason": reason})

    epsilon = float(mask_config.get("epsilon_px", 1.0))
    approx = cv2.approxPolyDP(kept["contour"], epsilon, True)
    points = [(float(p[0][0]), float(p[0][1])) for p in approx.tolist()]
    if len(points) < 3:
        points = [(float(p[0][0]), float(p[0][1])) for p in kept["contour"].tolist()]
    if len(points) < 3:
        raise ValueError(f"Contour for FDI {fdi}, color {list(color)} has fewer than 3 points")

    return ToothInstance(
        fdi=fdi,
        class_id=class_id,
        color=color,
        polygon=points,
        mask_area_px=mask_area,
        kept_contour_area_px=float(kept["area_px"]),
        discarded_fragments=discarded,
    )


def empty_discarded_fragment_stats() -> dict[str, Any]:
    return {"count": 0, "area_px_total": 0.0, "by_reason": {}, "reused_views": 0, "written_views": 0}


def add_discarded_fragments(stats: dict[str, Any], fragments: list[dict[str, Any]]) -> None:
    for fragment in fragments:
        reason = str(fragment.get("reason", "unknown"))
        area = float(fragment.get("area_px", 0.0))
        stats["count"] += 1
        stats["area_px_total"] += area
        reason_stats = stats["by_reason"].setdefault(reason, {"count": 0, "area_px_total": 0.0})
        reason_stats["count"] += 1
        reason_stats["area_px_total"] += area


def merge_discarded_fragment_stats(target: dict[str, Any], source: dict[str, Any]) -> None:
    target["count"] += int(source.get("count", 0))
    target["area_px_total"] += float(source.get("area_px_total", 0.0))
    target["reused_views"] += int(source.get("reused_views", 0))
    target["written_views"] += int(source.get("written_views", 0))
    for reason, source_reason_stats in source.get("by_reason", {}).items():
        target_reason_stats = target["by_reason"].setdefault(reason, {"count": 0, "area_px_total": 0.0})
        target_reason_stats["count"] += int(source_reason_stats.get("count", 0))
        target_reason_stats["area_px_total"] += float(source_reason_stats.get("area_px_total", 0.0))


def count_fragments_by_reason(fragments: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for fragment in fragments:
        reason = str(fragment.get("reason", "unknown"))
        counts[reason] = counts.get(reason, 0) + 1
    return counts


def _check_output_name_collisions(records: list[CaseView], split: str) -> None:
    stems: dict[str, str] = {}
    for record in records:
        stem = Path(record.file_name_hm).stem
        previous = stems.get(stem)
        if previous is not None:
            raise ValueError(f"{split}: output hm stem collision for {stem!r}: {previous!r} and {record.file_name_hm!r}")
        stems[stem] = record.file_name_hm


def cleanup_stale_split_outputs(image_out: Path, label_out: Path, expected_stems: set[str]) -> None:
    for image_path in image_out.iterdir():
        if image_path.is_file() and image_path.suffix.lower() in IMAGE_SUFFIXES and image_path.stem not in expected_stems:
            image_path.unlink()
    for label_path in label_out.glob("*.txt"):
        if label_path.stem not in expected_stems:
            label_path.unlink()


def instance_to_yolo_line(instance: ToothInstance, width: int, height: int) -> str:
    values: list[str] = [str(instance.class_id)]
    for x, y in instance.polygon:
        values.append(_fmt_norm(x / width))
        values.append(_fmt_norm(y / height))
    return " ".join(values)


def write_data_yaml(out_dir: Path, class_names: dict[int, str]) -> None:
    payload = {
        "path": str(out_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "nc": len(class_names),
        "names": {int(k): v for k, v in sorted(class_names.items())},
    }
    with (out_dir / "data.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=False, allow_unicode=True)


def write_split_manifest(
    *,
    out_dir: Path,
    train_case_names: set[str],
    val_case_names: set[str],
    train_records: list[CaseView],
    val_records: list[CaseView],
    skipped_train: list[CaseView],
    skipped_val: list[CaseView],
    data_cfg: dict[str, Any],
    dropped_revision_case_names: list[str],
    dropped_revision_views: int,
    dropped_duplicate_case_ids: list[str],
    dropped_duplicate_case_id_views: int,
) -> Path:
    payload = {
        "split_group_key": "case_name" if data_cfg.get("split_group_mode", "case_name") == "case_name" else "split_group",
        "split_group_mode": data_cfg.get("split_group_mode", "case_name"),
        "case_revision_policy": "keep_lowest_numeric_suffix_per_family",
        "case_id_duplicate_policy": "keep_lowest_numeric_case_id_per_case_name",
        "train_split_groups": sorted(train_case_names),
        "val_split_groups": sorted(val_case_names),
        "test_split_groups": [],
        "train_case_names": sorted(train_case_names),
        "val_case_names": sorted(val_case_names),
        "test_case_names": [],
        "dropped_duplicate_case_id_case_names": dropped_duplicate_case_ids,
        "train_view_policy": data_cfg.get("train_view_policy", "all_views"),
        "train_angles": data_cfg.get("train_angles"),
        "val_view_policy": data_cfg.get("val_view_policy", "all_views"),
        "val_angles": data_cfg.get("val_angles"),
        "counts": {
            "train_cases": len(train_case_names),
            "val_cases": len(val_case_names),
            "test_cases": 0,
            "train_split_groups": len(train_case_names),
            "val_split_groups": len(val_case_names),
            "train_views": len(train_records),
            "val_views": len(val_records),
            "test_views": 0,
            "skipped_train_views": len(skipped_train),
            "skipped_val_views": len(skipped_val),
            "dropped_revision_cases": len(dropped_revision_case_names),
            "dropped_revision_views": dropped_revision_views,
            "dropped_duplicate_case_id_case_names": len(dropped_duplicate_case_ids),
            "dropped_duplicate_case_id_views": dropped_duplicate_case_id_views,
        },
        "train_views_by_angle": count_by_angle(train_records),
        "val_views_by_angle": count_by_angle(val_records),
        "skipped_train_views_by_angle": count_by_angle(skipped_train),
        "skipped_val_views_by_angle": count_by_angle(skipped_val),
    }
    path = out_dir / "train_val_test_split.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def normalize_class_names(raw: dict[Any, Any]) -> dict[int, str]:
    return {int(k): str(v) for k, v in raw.items()}


def count_by_angle(views: list[CaseView]) -> dict[str, int]:
    out: dict[str, int] = {}
    for view in views:
        key = f"{_format_angle(view.phi)},{_format_angle(view.theta)}"
        out[key] = out.get(key, 0) + 1
    return dict(sorted(out.items()))


def _required_str(item: dict[str, Any], key: str, source: Any) -> str:
    value = item.get(key)
    if value is None or str(value).strip() == "":
        raise ValueError(f"Missing required field {key!r}: {source}")
    return str(value)


def _parse_float_required(item: dict[str, Any], key: str, source: Any) -> float:
    if key not in item:
        raise ValueError(f"Missing required field {key!r}: {source}")
    try:
        return float(item[key])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{source}: {key} must be a number") from exc


def _parse_float_or_default(item: dict[str, Any], key: str, default: Any, source: Any) -> float:
    if key in item:
        return _parse_float_required(item, key, source)
    if default is None:
        raise ValueError(f"Missing required field {key!r}: {source}")
    try:
        return float(default)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"data.default_{key} must be a number") from exc


def _parse_int(value: Any, field: str) -> int:
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be an integer") from exc


def _optional_int(value: Any, field: str, file_name: str) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{file_name}: {field} must be an integer") from exc


def _parse_rgb(value: Any, field: str) -> tuple[int, int, int]:
    if not isinstance(value, list | tuple) or len(value) != 3:
        raise ValueError(f"{field} must be [R, G, B]")
    rgb = tuple(_parse_int(x, field) for x in value)
    if any(x < 0 or x > 255 for x in rgb):
        raise ValueError(f"{field} values must be in [0, 255]: {list(rgb)}")
    return rgb  # type: ignore[return-value]


def _angle_key(value: float) -> float:
    rounded = round(float(value), 6)
    return 0.0 if _is_zero_angle(rounded) else rounded


def _is_zero_angle(value: float) -> bool:
    return abs(float(value)) < 1e-9


def _format_angle(value: float) -> str:
    value = _angle_key(value)
    if float(value).is_integer():
        return str(int(value))
    return str(value)


def _fmt_norm(value: float) -> str:
    value = min(1.0, max(0.0, float(value)))
    return f"{value:.6f}"

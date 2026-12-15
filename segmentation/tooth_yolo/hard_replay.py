from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


SECONDARY_NAME = re.compile(
    r"^occlusal_(?P<case_id>\d+)_(?P<jaw>Upper|Lower)_hm_(?P<phi>\d+)_(?P<theta>\d+)\.[^.]+$"
)


@dataclass(frozen=True)
class JawRecord:
    case_id: str
    jaw: str
    patient_id: str
    views: tuple[Path, ...]
    base_label: Path
    total_instances: int
    target_instances: int
    min_target_area: float
    edge_targets: int
    score: float


def prepare_hard_replay(config_path: str | Path) -> dict[str, Any]:
    config_path = Path(config_path).resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    source = config["source"]
    settings = config.get("selection") or {}
    secondary_root = Path(source["secondary_dataset_root"]).resolve()
    if not secondary_root.is_dir():
        raise FileNotFoundError(f"Secondary dataset directory does not exist: {secondary_root}")
    output = Path(config["output_dir"]).resolve()
    output.mkdir(parents=True, exist_ok=True)
    lists_dir = output / "lists"
    data_dir = output / "data"
    lists_dir.mkdir(exist_ok=True)
    data_dir.mkdir(exist_ok=True)

    source_yaml = Path(source["data_yaml"]).resolve()
    payload = yaml.safe_load(source_yaml.read_text(encoding="utf-8")) or {}
    train_list = Path(str(payload["train"])).resolve()
    val_list = Path(str(payload["val"])).resolve()
    all_train = [Path(line.strip()).resolve() for line in train_list.read_text(encoding="utf-8").splitlines() if line.strip()]
    identities = _identity_map(Path(source["identity_manifest"]).resolve())
    jaws = _load_jaws(all_train, identities, settings, secondary_root)
    if not jaws:
        raise ValueError("No corrected Secondary train jaws found")
    expected_train_images = int(source.get("expected_train_images", len(all_train)))
    expected_jaws = int(source.get("expected_secondary_train_jaws", len(jaws)))
    if len(all_train) != expected_train_images:
        raise ValueError(f"Source train image count changed: {len(all_train)} != {expected_train_images}")
    if len(jaws) != expected_jaws:
        raise ValueError(f"Secondary train jaw count changed: {len(jaws)} != {expected_jaws}")
    split_manifest = Path(source["split_manifest"]).resolve()
    _validate_train_assignments(jaws, split_manifest)

    fraction = float(settings.get("hard_jaw_fraction", 0.30))
    if not 0 < fraction < 1:
        raise ValueError("selection.hard_jaw_fraction must be in (0, 1)")
    selected_count = max(1, round(len(jaws) * fraction))
    hard = sorted(jaws, key=lambda item: (-item.score, _stable_key(item, int(settings.get("seed", 42)))))[:selected_count]
    control = _matched_control_sample(jaws, hard, int(settings.get("seed", 42)))

    hard_extra = _replay_paths(hard, settings)
    control_extra = _replay_paths(control, settings)
    if len(hard_extra) != len(control_extra):
        raise RuntimeError("Control and hard replay budgets differ")

    control_list = lists_dir / "train_control_replay_budget.txt"
    hard_list = lists_dir / "train_hard_replay.txt"
    _write_list(control_list, all_train + control_extra)
    _write_list(hard_list, all_train + hard_extra)
    _write_data_yaml(data_dir / "train_control_replay_budget.yaml", control_list, val_list, payload)
    _write_data_yaml(data_dir / "train_hard_replay.yaml", hard_list, val_list, payload)
    _write_scores(output / "hard_replay_scores.csv", jaws, set(hard), set(control))

    summary = {
        "schema_version": 1,
        "config_path": str(config_path),
        "source_data_yaml": str(source_yaml),
        "source_train_sha256": _sha256(train_list),
        "split_manifest": str(split_manifest),
        "split_manifest_sha256": _sha256(split_manifest),
        "source_train_images": len(all_train),
        "secondary_train_jaws": len(jaws),
        "selected_jaws": selected_count,
        "replay_images": len(hard_extra),
        "total_images_per_arm": len(all_train) + len(hard_extra),
        "hard_train_list": str(hard_list),
        "control_train_list": str(control_list),
        "hard_patient_ids": sorted({item.patient_id for item in hard}),
        "control_patient_ids": sorted({item.patient_id for item in control}),
        "hard_case_jaws": [f"{item.case_id}:{item.jaw}" for item in hard],
        "control_case_jaws": [f"{item.case_id}:{item.jaw}" for item in control],
    }
    (output / "replay_manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _identity_map(path: Path) -> dict[str, str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    records = payload.get("records") or payload.get("cases") or []
    result = {}
    for record in records:
        case_id = str(record["case_id"])
        result[case_id] = str(record.get("split_group") or f"secondary_unmapped:{case_id}")
    return result


def _validate_train_assignments(jaws: list[JawRecord], path: Path) -> None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    assignments = payload.get("split", {}).get("case_assignments", {})
    if not assignments:
        raise ValueError(f"Missing split.case_assignments in {path}")
    invalid = sorted({item.case_id for item in jaws if assignments.get(item.case_id) != "train"})
    if invalid:
        raise ValueError(f"Replay candidates contain {len(invalid)} non-train cases: {invalid[:10]}")


def _load_jaws(
    paths: list[Path], identities: dict[str, str], settings: dict[str, Any], secondary_root: Path
) -> list[JawRecord]:
    grouped: dict[tuple[str, str], list[tuple[int, int, Path]]] = defaultdict(list)
    for path in paths:
        match = SECONDARY_NAME.match(path.name)
        if not match or not path.resolve().is_relative_to(secondary_root):
            continue
        grouped[(match["case_id"], match["jaw"].lower())].append(
            (int(match["phi"]), int(match["theta"]), path)
        )
    expected_views = int(settings.get("expected_views_per_jaw", 7))
    partial_threshold = int(settings.get("partial_arch_max_instances", 11))
    small_area = float(settings.get("small_target_area_fraction", 0.0030))
    edge_margin = float(settings.get("edge_margin_fraction", 0.03))
    target_classes = {int(value) for value in settings.get("target_classes", [0, 1])}
    result = []
    for (case_id, jaw), views in grouped.items():
        if len(views) != expected_views:
            raise ValueError(f"{case_id}:{jaw} has {len(views)} train views, expected {expected_views}")
        base = next((path for phi, theta, path in views if phi == 0 and theta == 0), None)
        if base is None:
            raise ValueError(f"{case_id}:{jaw} has no base view")
        instances = _read_label(_label_for_image(base), edge_margin)
        targets = [item for item in instances if item[0] in target_classes]
        min_area = min((item[1] for item in targets), default=1.0)
        edge_targets = sum(item[2] for item in targets)
        partial = max(0, partial_threshold + 1 - len(instances))
        small = sum(item[1] <= small_area for item in targets)
        score = 3.0 * small + 2.0 * edge_targets + 1.5 * partial + max(0.0, small_area - min_area) / small_area
        result.append(
            JawRecord(
                case_id=case_id,
                jaw=jaw,
                patient_id=identities.get(case_id, f"secondary_unmapped:{case_id}"),
                views=tuple(path for _phi, _theta, path in sorted(views)),
                base_label=_label_for_image(base),
                total_instances=len(instances),
                target_instances=len(targets),
                min_target_area=min_area,
                edge_targets=edge_targets,
                score=score,
            )
        )
    return result


def _read_label(path: Path, edge_margin: float) -> list[tuple[int, float, bool]]:
    output = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        tokens = line.split()
        if len(tokens) < 7 or (len(tokens) - 1) % 2:
            raise ValueError(f"Malformed polygon: {path}:{line_number}")
        class_id = int(float(tokens[0]))
        coords = [float(value) for value in tokens[1:]]
        xs, ys = coords[0::2], coords[1::2]
        area = abs(sum(xs[i] * ys[(i + 1) % len(xs)] - xs[(i + 1) % len(xs)] * ys[i] for i in range(len(xs)))) / 2.0
        edge = (
            min(xs) <= edge_margin
            or max(xs) >= 1 - edge_margin
            or min(ys) <= edge_margin
            or max(ys) >= 1 - edge_margin
        )
        output.append((class_id, area, edge))
    return output


def _matched_control_sample(jaws: list[JawRecord], hard: list[JawRecord], seed: int) -> list[JawRecord]:
    hard_set = set(hard)
    available = [item for item in jaws if item not in hard_set]
    buckets: dict[tuple[str, bool], list[JawRecord]] = defaultdict(list)
    requested = Counter((item.jaw, item.patient_id.startswith("secondary_unmapped:")) for item in hard)
    for item in available:
        buckets[(item.jaw, item.patient_id.startswith("secondary_unmapped:"))].append(item)
    selected = []
    for key, count in sorted(requested.items()):
        candidates = sorted(buckets[key], key=lambda item: _stable_key(item, seed + 1))
        if len(candidates) < count:
            raise ValueError(f"Not enough control jaws in stratum {key}: {len(candidates)} < {count}")
        selected.extend(candidates[:count])
    return selected


def _replay_paths(jaws: list[JawRecord], settings: dict[str, Any]) -> list[Path]:
    extra_angles = {int(value) for value in settings.get("extra_theta", [252, 288])}
    output = []
    for item in jaws:
        output.extend(item.views)
        output.extend(path for path in item.views if _theta(path) in extra_angles)
    return output


def _theta(path: Path) -> int:
    match = SECONDARY_NAME.match(path.name)
    if match is None:
        raise ValueError(path)
    return int(match["theta"])


def _label_for_image(path: Path) -> Path:
    parts = list(path.parts)
    try:
        index = parts.index("images")
    except ValueError as exc:
        raise ValueError(f"Image path has no images component: {path}") from exc
    parts[index] = "labels"
    label = Path(*parts).with_suffix(".txt")
    if not label.is_file():
        raise FileNotFoundError(label)
    return label


def _stable_key(item: JawRecord, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{item.patient_id}:{item.case_id}:{item.jaw}".encode()).hexdigest()


def _write_list(path: Path, images: list[Path]) -> None:
    path.write_text("\n".join(str(item) for item in images) + "\n", encoding="utf-8")


def _write_data_yaml(path: Path, train: Path, val: Path, source: dict[str, Any]) -> None:
    payload = {
        "path": str(Path(str(source.get("path", "."))).resolve()),
        "train": str(train),
        "val": str(val),
        "nc": int(source["nc"]),
        "names": source["names"],
    }
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def _write_scores(path: Path, jaws: list[JawRecord], hard: set[JawRecord], control: set[JawRecord]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["case_id", "jaw", "patient_id", "total_instances", "target_instances", "min_target_area", "edge_targets", "score", "selected_hard", "selected_control"])
        writer.writeheader()
        for item in sorted(jaws, key=lambda value: (-value.score, value.case_id, value.jaw)):
            writer.writerow({
                "case_id": item.case_id,
                "jaw": item.jaw,
                "patient_id": item.patient_id,
                "total_instances": item.total_instances,
                "target_instances": item.target_instances,
                "min_target_area": item.min_target_area,
                "edge_targets": item.edge_targets,
                "score": item.score,
                "selected_hard": item in hard,
                "selected_control": item in control,
            })


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()

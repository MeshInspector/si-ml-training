from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml


OLD_CLASS_NAMES = {
    0: "molar",
    1: "premolar",
    2: "canine",
    3: "central_upper_incisor",
    4: "other_incisor",
}

NEW_CLASS_NAMES = {
    0: "molar",
    1: "premolar",
    2: "canine",
    3: "upper_central_incisor",
    4: "upper_lateral_incisor",
    5: "lower_incisor",
}

NEW_FDI_MAP = {
    "molar": [16, 17, 18, 26, 27, 28, 36, 37, 38, 46, 47, 48],
    "premolar": [14, 15, 24, 25, 34, 35, 44, 45],
    "canine": [13, 23, 33, 43],
    "upper_central_incisor": [11, 21],
    "upper_lateral_incisor": [12, 22],
    "lower_incisor": [31, 32, 41, 42],
}

FDI_TO_NEW_CLASS = {
    fdi: class_id
    for class_id, class_name in NEW_CLASS_NAMES.items()
    for fdi in NEW_FDI_MAP[class_name]
}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Remap a prepared 5-class tooth YOLO dataset to the 6-class incisor taxonomy."
    )
    parser.add_argument("--source", required=True, help="Source prepared YOLO dataset folder.")
    parser.add_argument("--output", required=True, help="Output folder for the remapped dataset.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete output folder first if it already exists.",
    )
    parser.add_argument(
        "--symlink-images",
        action="store_true",
        help="Symlink images/ instead of copying it. labels/ and metadata/ are always newly written.",
    )
    args = parser.parse_args()

    summary = remap_dataset(
        source=Path(args.source),
        output=Path(args.output),
        overwrite=args.overwrite,
        symlink_images=args.symlink_images,
    )
    print(
        "Remap complete: "
        f"labels={summary['processed_labels']}, "
        f"instances={summary['processed_instances']}, "
        f"source={summary['source']}, "
        f"output={summary['output']}"
    )
    print(f"Summary: {summary['summary_path']}")
    return 0


def remap_dataset(
    *,
    source: Path,
    output: Path,
    overwrite: bool = False,
    symlink_images: bool = False,
) -> dict[str, Any]:
    source = source.resolve()
    output = output.resolve()
    validate_source_dataset(source)
    prepare_output_dir(output, overwrite=overwrite)

    copy_or_link_images(source / "images", output / "images", symlink=symlink_images)
    copy_optional_file(source / "train_val_test_split.json", output / "train_val_test_split.json")
    copy_optional_file(source / "prepare_summary.json", output / "source_prepare_summary.json")

    processed_label_paths: set[Path] = set()
    split_counts: dict[str, Counter[str]] = defaultdict(Counter)
    split_instance_counts: dict[str, int] = defaultdict(int)
    processed_labels = 0

    for split in discover_splits(source):
        metadata_in = source / "metadata" / split
        metadata_out = output / "metadata" / split
        labels_in = source / "labels" / split
        labels_out = output / "labels" / split
        metadata_out.mkdir(parents=True, exist_ok=True)
        labels_out.mkdir(parents=True, exist_ok=True)

        for metadata_path in sorted(metadata_in.glob("*.json")):
            payload = read_json(metadata_path)
            if payload.get("split") not in {None, split}:
                raise ValueError(f"{metadata_path}: split={payload.get('split')!r}, expected {split!r}")
            for view in payload.get("views", []):
                file_name = require_str(view, "file_name", metadata_path)
                label_path = labels_in / f"{Path(file_name).stem}.txt"
                if not label_path.exists():
                    raise FileNotFoundError(f"Missing label for metadata view {file_name}: {label_path}")

                lines = read_label_lines(label_path)
                instances = view.get("instances")
                if not isinstance(instances, list):
                    raise ValueError(f"{metadata_path}: view {file_name} has no instances list")
                if len(lines) != len(instances):
                    raise ValueError(
                        f"{label_path}: label lines ({len(lines)}) != metadata instances ({len(instances)})"
                    )

                remapped_lines: list[str] = []
                for index, (line, instance) in enumerate(zip(lines, instances, strict=True), start=1):
                    tokens = line.split()
                    if len(tokens) < 7:
                        raise ValueError(f"{label_path}:{index}: expected YOLO polygon line, got {len(tokens)} tokens")
                    old_class_id = parse_int_token(tokens[0], label_path, index)
                    metadata_class_id = int(instance["class_id"])
                    if old_class_id != metadata_class_id:
                        raise ValueError(
                            f"{label_path}:{index}: label class_id={old_class_id} "
                            f"!= metadata class_id={metadata_class_id}"
                        )

                    polygon_points = (len(tokens) - 1) / 2
                    if polygon_points != int(polygon_points):
                        raise ValueError(f"{label_path}:{index}: polygon coordinate count must be even")
                    expected_points = int(instance["polygon_points"])
                    if int(polygon_points) != expected_points:
                        raise ValueError(
                            f"{label_path}:{index}: polygon_points={int(polygon_points)} "
                            f"!= metadata polygon_points={expected_points}"
                        )

                    fdi = int(instance["fdi"])
                    if fdi not in FDI_TO_NEW_CLASS:
                        raise ValueError(f"{label_path}:{index}: FDI {fdi} is not in the new FDI map")
                    new_class_id = FDI_TO_NEW_CLASS[fdi]
                    new_class_name = NEW_CLASS_NAMES[new_class_id]

                    instance["old_class_id"] = old_class_id
                    instance["old_class_name"] = OLD_CLASS_NAMES.get(old_class_id, str(old_class_id))
                    instance["class_id"] = new_class_id
                    instance["class_name"] = new_class_name
                    remapped_lines.append(" ".join([str(new_class_id), *tokens[1:]]))
                    split_counts[split][new_class_name] += 1
                    split_instance_counts[split] += 1

                (labels_out / label_path.name).write_text("\n".join(remapped_lines) + ("\n" if remapped_lines else ""), encoding="utf-8")
                processed_label_paths.add(label_path.resolve())
                processed_labels += 1

            (metadata_out / metadata_path.name).write_text(
                json.dumps(payload, indent=2),
                encoding="utf-8",
            )

    validate_no_unprocessed_labels(source, processed_label_paths)
    write_data_yaml(output)
    summary = write_summary(
        source=source,
        output=output,
        symlink_images=symlink_images,
        processed_labels=processed_labels,
        split_counts=split_counts,
        split_instance_counts=split_instance_counts,
    )
    return summary


def validate_source_dataset(source: Path) -> None:
    required = ["images", "labels", "metadata", "data.yaml"]
    for name in required:
        path = source / name
        if not path.exists():
            raise FileNotFoundError(f"Source dataset is missing {name}: {path}")


def prepare_output_dir(output: Path, *, overwrite: bool) -> None:
    if output.exists():
        if not overwrite:
            raise FileExistsError(f"Output already exists: {output}. Pass --overwrite to replace it.")
        shutil.rmtree(output)
    output.mkdir(parents=True)


def copy_or_link_images(source: Path, output: Path, *, symlink: bool) -> None:
    if symlink:
        output.symlink_to(source.resolve(), target_is_directory=True)
    else:
        shutil.copytree(source, output)


def copy_optional_file(source: Path, output: Path) -> None:
    if source.exists():
        shutil.copy2(source, output)


def discover_splits(source: Path) -> list[str]:
    metadata_root = source / "metadata"
    splits = sorted(p.name for p in metadata_root.iterdir() if p.is_dir())
    if not splits:
        raise ValueError(f"No metadata splits found in {metadata_root}")
    return splits


def read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: expected JSON object")
    return payload


def require_str(payload: dict[str, Any], key: str, source_path: Path) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{source_path}: missing string field {key!r}")
    return value


def read_label_lines(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def parse_int_token(value: str, path: Path, line_number: int) -> int:
    try:
        return int(float(value))
    except ValueError as exc:
        raise ValueError(f"{path}:{line_number}: invalid class id {value!r}") from exc


def validate_no_unprocessed_labels(source: Path, processed_label_paths: set[Path]) -> None:
    all_labels = {
        path.resolve()
        for split_dir in (source / "labels").iterdir()
        if split_dir.is_dir()
        for path in split_dir.glob("*.txt")
    }
    missing = sorted(all_labels - processed_label_paths)
    if missing:
        sample = ", ".join(str(path) for path in missing[:5])
        raise ValueError(f"{len(missing)} label files were not represented in metadata. Examples: {sample}")


def write_data_yaml(output: Path) -> None:
    payload = {
        "path": str(output.resolve()),
        "train": "images/train",
        "val": "images/val",
        "nc": len(NEW_CLASS_NAMES),
        "names": NEW_CLASS_NAMES,
    }
    (output / "data.yaml").write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def write_summary(
    *,
    source: Path,
    output: Path,
    symlink_images: bool,
    processed_labels: int,
    split_counts: dict[str, Counter[str]],
    split_instance_counts: dict[str, int],
) -> dict[str, Any]:
    summary_path = output / "remap_5cls_to_6cls_summary.json"
    counts_by_split = {
        split: {NEW_CLASS_NAMES[class_id]: counts.get(NEW_CLASS_NAMES[class_id], 0) for class_id in NEW_CLASS_NAMES}
        for split, counts in sorted(split_counts.items())
    }
    summary = {
        "source": str(source),
        "output": str(output),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_taxonomy": OLD_CLASS_NAMES,
        "target_taxonomy": NEW_CLASS_NAMES,
        "target_fdi_map": NEW_FDI_MAP,
        "images_mode": "symlink" if symlink_images else "copy",
        "processed_labels": processed_labels,
        "processed_instances": int(sum(split_instance_counts.values())),
        "counts_by_split": counts_by_split,
        "summary_path": str(summary_path),
        "cache_files_copied": False,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    raise SystemExit(main())

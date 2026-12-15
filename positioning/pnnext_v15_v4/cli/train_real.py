from __future__ import annotations

import argparse
import json
import random
import signal
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence

import torch

if __package__ is None or __package__ == "":
    import sys

    # Allow direct execution:
    # `python pnnext_v15_v4/cli/train_real.py`
    workspace_root = Path(__file__).resolve().parents[2]
    if str(workspace_root) not in sys.path:
        sys.path.insert(0, str(workspace_root))

    from pnnext_v15_v4.engine.config import ModuleConfig, TrainingConfig
    from pnnext_v15_v4.data.datasets import (
        build_training_dataloaders,
        discover_case_records,
        discover_precomputed_records,
    )
    from pnnext_v15_v4.modeling.model import PNPPToothTransformer
    from pnnext_v15_v4.engine.train import fit
else:
    from ..engine.config import ModuleConfig, TrainingConfig
    from ..data.datasets import (
        build_training_dataloaders,
        discover_case_records,
        discover_precomputed_records,
    )
    from ..modeling.model import PNPPToothTransformer
    from ..engine.train import fit


def _default_config_path() -> Path:
    """Resolve default YAML path: `config/default_train.yaml`."""
    return Path(__file__).resolve().parent.parent / "config" / "default_train.yaml"


def _install_termination_handlers() -> None:
    """
    Install graceful termination handlers for CLI training.

    Why:
    - In Linux, `kill <pid>` sends SIGTERM by default.
    - We convert SIGTERM/SIGHUP into `KeyboardInterrupt` so `fit(...)`
      can run its `finally` block and write `summary.json`.

    Notes:
    - `kill -9` (SIGKILL) is never catchable and will always terminate immediately.
    - On platforms where a signal is unavailable, handler registration is skipped.
    """

    def _handle_stop(signum, _frame) -> None:
        sig_name = str(signum)
        try:
            sig_name = signal.Signals(signum).name
        except Exception:
            pass
        print(f"[train] received {sig_name}, stopping gracefully...")
        raise KeyboardInterrupt

    for sig_name in ("SIGTERM", "SIGHUP"):
        sig = getattr(signal, sig_name, None)
        if sig is None:
            continue
        if sig_name == "SIGHUP" and signal.getsignal(sig) == signal.SIG_IGN:
            continue  # Preserve the protection inherited from nohup.
        try:
            signal.signal(sig, _handle_stop)
        except Exception:
            # Some environments do not allow overriding handlers.
            pass


def _normalize_case_id(value: str) -> str:
    """Normalize case id into stable `a/b/c` form."""
    return str(value).replace("\\", "/").strip().strip("/")


def _dedup_keep_order(values: Iterable[str]) -> list[str]:
    """Deduplicate case ids while preserving first-seen order."""
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        norm = _normalize_case_id(value)
        if not norm or norm in seen:
            continue
        seen.add(norm)
        out.append(norm)
    return out


def _resolve_optional_path(
    path_value: Optional[str], module_dir: Path
) -> Optional[Path]:
    """Resolve optional path relative to module dir when not absolute."""
    if path_value is None:
        return None
    raw = str(path_value).strip()
    if not raw:
        return None
    path = Path(raw)
    if not path.is_absolute():
        path = (module_dir / path).resolve()
    return path


def _load_case_split_file(path: Path) -> Dict[str, list[str]]:
    """
    Load external split file (`training_case_split.json` or legacy `case_split.json`).

    Required keys:
    - `train_case_ids`: list[str]
    - `val_case_ids`: list[str] (can be empty)
    """
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Split file must contain JSON object: {path}")

    train_case_ids_raw = payload.get("train_case_ids", [])
    val_case_ids_raw = payload.get("val_case_ids", [])
    if not isinstance(train_case_ids_raw, list) or not isinstance(
        val_case_ids_raw, list
    ):
        raise ValueError(
            "Split file must contain list fields: train_case_ids, val_case_ids. "
            f"Got types train={type(train_case_ids_raw)}, val={type(val_case_ids_raw)}"
        )

    train_case_ids = _dedup_keep_order(str(v) for v in train_case_ids_raw)
    val_case_ids = _dedup_keep_order(str(v) for v in val_case_ids_raw)
    if len(train_case_ids) == 0:
        raise ValueError(f"External split has empty train_case_ids: {path}")

    overlap = sorted(set(train_case_ids).intersection(set(val_case_ids)))
    if overlap:
        preview = ", ".join(overlap[:10])
        suffix = " ..." if len(overlap) > 10 else ""
        raise ValueError(
            f"External split has case ids present in both train and val ({len(overlap)}): "
            f"{preview}{suffix}"
        )

    return {
        "train_case_ids": train_case_ids,
        "val_case_ids": val_case_ids,
    }


def _resolve_data_root(path_value: str, module_dir: Path) -> Path:
    """Resolve data root path relative to module dir when needed."""
    path = Path(path_value)
    if not path.is_absolute():
        path = (module_dir / path).resolve()
    return path


def _discover_available_case_ids(
    cfg: ModuleConfig, module_dir: Path
) -> tuple[set[str], str]:
    """
    Discover all available supervised case ids for strict split validation.

    Discovery is independent of dataset.case_ids/max_cases from config because
    external split is expected to control train/val membership explicitly.
    """
    if cfg.dataset.source == "precomputed":
        precomputed_root = _resolve_data_root(cfg.dataset.precomputed_root, module_dir)
        records = discover_precomputed_records(
            precomputed_root=precomputed_root,
            revision_filename=cfg.dataset.revision_filename,
            case_ids=None,
            max_cases=None,
        )
        data_root = str(precomputed_root)
    else:
        data_root_path = _resolve_data_root(cfg.dataset.data_root, module_dir)
        records = discover_case_records(
            data_root=data_root_path,
            xyz_dir_name=cfg.dataset.xyz_dir_name,
            xyz_location_mode=cfg.dataset.xyz_location_mode,
            revisions_dir_name=cfg.dataset.revisions_dir_name,
            revision_location_mode=cfg.dataset.revision_location_mode,
            revision_filename=cfg.dataset.revision_filename,
            use_tooth_directions=cfg.dataset.use_tooth_directions,
            tooth_directions_dir_name=cfg.dataset.tooth_directions_dir_name,
            tooth_directions_location_mode=cfg.dataset.tooth_directions_location_mode,
            tooth_directions_filename=cfg.dataset.tooth_directions_filename,
            tooth_directions_required=cfg.dataset.tooth_directions_required,
            recursive_case_search=cfg.dataset.recursive_case_search,
            case_ids=None,
            max_cases=None,
        )
        data_root = str(data_root_path)

    available = {_normalize_case_id(rec.case_id) for rec in records}
    return available, data_root


def _prepare_external_case_split(cfg: ModuleConfig, module_dir: Path) -> Dict[str, Any]:
    """
    Load and validate external case split against discovered dataset cases.

    Returns mapping with filtered train/val case ids and metadata for logging.
    """
    split_path = _resolve_optional_path(cfg.training.case_split_path, module_dir)
    if split_path is None:
        raise ValueError(
            "training.use_case_split=true requires non-empty training.case_split_path"
        )
    if not split_path.exists():
        raise FileNotFoundError(f"External split file not found: {split_path}")

    split_payload = _load_case_split_file(split_path)
    available, resolved_data_root = _discover_available_case_ids(cfg, module_dir)
    strict = bool(cfg.training.case_split_strict)

    train_case_ids = list(split_payload["train_case_ids"])
    val_case_ids = list(split_payload["val_case_ids"])
    missing_train = [cid for cid in train_case_ids if cid not in available]
    missing_val = [cid for cid in val_case_ids if cid not in available]

    if strict and (missing_train or missing_val):
        missing_preview = _dedup_keep_order(missing_train + missing_val)
        preview = ", ".join(missing_preview[:15])
        suffix = " ..." if len(missing_preview) > 15 else ""
        raise ValueError(
            "External split contains case ids that are not available in dataset "
            f"(strict mode enabled): {preview}{suffix}"
        )

    if (not strict) and (missing_train or missing_val):
        print(
            "[train] warning: external split contains unavailable case ids; "
            "they will be skipped because training.case_split_strict=false"
        )
        if missing_train:
            print(f"[train] warning: skipped missing train ids: {len(missing_train)}")
        if missing_val:
            print(f"[train] warning: skipped missing val ids: {len(missing_val)}")

    train_case_ids = [cid for cid in train_case_ids if cid in available]
    val_case_ids = [cid for cid in val_case_ids if cid in available]
    if len(train_case_ids) == 0:
        raise ValueError(
            "External split produced empty train_case_ids after validation/filtering. "
            "Check training.case_split_path and dataset root."
        )

    overlap = sorted(set(train_case_ids).intersection(set(val_case_ids)))
    if overlap:
        preview = ", ".join(overlap[:10])
        suffix = " ..." if len(overlap) > 10 else ""
        raise ValueError(
            f"Validated external split still has train/val overlap ({len(overlap)}): {preview}{suffix}"
        )

    return {
        "train_case_ids": train_case_ids,
        "val_case_ids": val_case_ids,
        "split_source": "external",
        "case_split_path": str(split_path),
        "data_root": resolved_data_root,
        "case_id_base": "relative_to_data_root",
    }


def _build_loaders_from_external_split(
    cfg: ModuleConfig,
    module_dir: Path,
    train_case_ids: Sequence[str],
    val_case_ids: Sequence[str],
):
    """Build train/val dataloaders from explicit external split lists."""
    train_dataset_cfg = replace(
        cfg.dataset,
        case_ids=list(train_case_ids),
        max_cases=None,
        val_fraction=0.0,
    )
    train_cfg = replace(cfg, dataset=train_dataset_cfg)
    train_loader, _, train_info = build_training_dataloaders(
        module_cfg=train_cfg,
        base_dir=module_dir,
        is_training=True,
    )

    val_loader = None
    if len(val_case_ids) > 0:
        val_dataset_cfg = replace(
            cfg.dataset,
            case_ids=list(val_case_ids),
            max_cases=None,
            val_fraction=0.0,
            shuffle_train=False,
            drop_last_train=False,
            use_case_hardness_sampler=False,
            use_target_pose_augmentation=False,
            target_aug_probability=0.0,
            use_locked_teeth_augmentation=False,
            locked_aug_probability=0.0,
        )
        val_cfg = replace(cfg, dataset=val_dataset_cfg)
        val_loader, _, _ = build_training_dataloaders(
            module_cfg=val_cfg,
            base_dir=module_dir,
            is_training=False,
        )

    data_info = dict(train_info)
    data_info["total_cases"] = int(len(train_case_ids) + len(val_case_ids))
    data_info["train_cases"] = int(len(train_case_ids))
    data_info["val_cases"] = int(len(val_case_ids))
    return train_loader, val_loader, data_info


def main() -> None:
    """
    Real-data training entrypoint.

    This script always trains from parsed Reference folders using Dataset/DataLoader
    (`xyz_obs` inputs + selected `revision*.json` targets).
    """
    parser = argparse.ArgumentParser(description="PNPP real-data training")
    parser.add_argument(
        "--config",
        type=str,
        default=str(_default_config_path()),
        help="Path to YAML config",
    )
    args = parser.parse_args()
    _install_termination_handlers()

    cfg = ModuleConfig.from_yaml(args.config)

    torch.manual_seed(cfg.runtime.seed)
    random.seed(cfg.runtime.seed)

    model = PNPPToothTransformer(**cfg.model_kwargs())
    train_cfg = TrainingConfig(**cfg.training_kwargs())
    module_dir = Path(__file__).resolve().parent.parent

    split_case_ids: Dict[str, Any]
    if train_cfg.use_case_split:
        external_split = _prepare_external_case_split(cfg=cfg, module_dir=module_dir)
        train_loader, val_loader, data_info = _build_loaders_from_external_split(
            cfg=cfg,
            module_dir=module_dir,
            train_case_ids=external_split["train_case_ids"],
            val_case_ids=external_split["val_case_ids"],
        )
        split_case_ids = dict(external_split)
        print(f"[data] external split enabled: {external_split['case_split_path']}")
    else:
        train_loader, val_loader, data_info = build_training_dataloaders(
            module_cfg=cfg,
            base_dir=module_dir,
            is_training=True,
        )
        split_case_ids = {
            "train_case_ids": [],
            "val_case_ids": [],
            "split_source": "internal",
            "data_root": str(data_info.get("data_root", "")),
            "case_id_base": "relative_to_data_root",
        }

    print("[data] real dataset mode enabled")
    print(f"[data] root={data_info['data_root']}")
    print(f"[data] source={data_info.get('source', 'raw')}")
    if data_info.get("source", "raw") == "precomputed":
        print(f"[data] preprocess_hash={data_info.get('preprocess_hash')}")
    print(
        f"[data] cases total={data_info['total_cases']} "
        f"train={data_info['train_cases']} val={data_info['val_cases']}"
    )
    print(f"[data] revision target={data_info['revision_filename']}")
    print(
        "[data] directions "
        f"enabled={data_info.get('use_tooth_directions', False)} "
        f"file={data_info.get('tooth_directions_filename', '')}"
    )
    if data_info.get("use_tooth_directions", False):
        aliases = data_info.get("direction_aliases", {})
        print(
            "[data] direction aliases "
            f"tooth={aliases.get('tooth', [])} "
            f"occlusal={aliases.get('occlusal', [])} "
            f"buccal={aliases.get('buccal', [])}"
        )

    train_case_ids = _dedup_keep_order(
        getattr(rec, "case_id", "")
        for rec in getattr(train_loader.dataset, "records", [])
    )
    val_case_ids: list[str] = []
    if val_loader is not None:
        val_case_ids = _dedup_keep_order(
            getattr(rec, "case_id", "")
            for rec in getattr(val_loader.dataset, "records", [])
        )
    split_case_ids["train_case_ids"] = train_case_ids
    split_case_ids["val_case_ids"] = val_case_ids

    result = fit(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        train_cfg=train_cfg,
        loss_kwargs=cfg.loss_kwargs(),
        config_snapshot={
            "config_path": str(args.config),
            "preprocessing": cfg.preprocessing_kwargs(),
            "model": cfg.model_kwargs(),
            "loss": cfg.loss_kwargs(),
            "runtime": dict(cfg.runtime.__dict__),
            "dataset": cfg.dataset_kwargs(),
            "training": cfg.training_kwargs(),
            "data_info": data_info,
        },
        split_case_ids=split_case_ids,
    )

    print("Training finished.")
    print("Started at:", result.get("start_at"))
    print("Stop reason:", result.get("stop_reason"))
    print("Stopped epoch:", result.get("stopped_epoch"))
    print("Total training time:", result.get("total_training_time_human"))
    print("Avg epoch time:", result.get("avg_epoch_time_human"))
    print("Best val loss:", result["best_val_loss"])
    print("Best val epoch:", result.get("best_val_epoch"))
    print("Best checkpoint:", result["best_checkpoint"])
    print("Last checkpoint:", result["last_checkpoint"])
    print("Run dir:", result["run_dir"])
    print("Config snapshot:", result["config_snapshot_json"])
    print("Epoch metrics JSONL:", result["epoch_metrics_jsonl"])
    print("Epoch metrics CSV:", result["epoch_metrics_csv"])
    print("Summary JSON:", result["summary_json"])
    print("Case split JSON:", result.get("case_split_json"))
    print("Training case split JSON:", result.get("training_case_split_json"))


if __name__ == "__main__":
    main()


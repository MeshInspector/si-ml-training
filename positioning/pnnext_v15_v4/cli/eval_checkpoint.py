from __future__ import annotations

import argparse
import json
import random
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

import torch
import torch.nn.functional as F

if __package__ is None or __package__ == "":
    import sys

    # Allow direct execution:
    # `python pnnext_v15_v4/cli/eval_checkpoint.py`
    workspace_root = Path(__file__).resolve().parents[2]
    if str(workspace_root) not in sys.path:
        sys.path.insert(0, str(workspace_root))

    from pnnext_v15_v4.engine.config import (
        DatasetConfig,
        LossConfig,
        ModelConfig,
        ModuleConfig,
        PrecomputeConfig,
        PreprocessingConfig,
        RuntimeConfig,
        TrainingConfig,
    )
    from pnnext_v15_v4.data.datasets import build_training_dataloaders
    from pnnext_v15_v4.modeling.model import PNPPToothTransformer
    from pnnext_v15_v4.data.preprocessing import reconstruct_final_centers_world
else:
    from ..engine.config import (
        DatasetConfig,
        LossConfig,
        ModelConfig,
        ModuleConfig,
        PrecomputeConfig,
        PreprocessingConfig,
        RuntimeConfig,
        TrainingConfig,
    )
    from ..data.datasets import build_training_dataloaders
    from ..modeling.model import PNPPToothTransformer
    from ..data.preprocessing import reconstruct_final_centers_world


def _default_config_path() -> Path:
    """Resolve default YAML path: `config/default_inference_with_gt.yaml`."""
    return (
        Path(__file__).resolve().parent.parent
        / "config"
        / "default_inference_with_gt.yaml"
    )


def _default_output_path(module_dir: Path, ckpt_path: Path, split_name: str) -> Path:
    """Build default output JSON path under `eval_outputs/` with timestamp."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return (
        module_dir / "eval_outputs" / f"eval_{ckpt_path.stem}_{split_name}_{stamp}.json"
    )


def _load_checkpoint(
    model: PNPPToothTransformer, checkpoint_path: Path, device: torch.device
) -> None:
    """
    Load model weights from checkpoint.

    Supports:
    - logger checkpoint dict with `model_state_dict`
    - legacy checkpoint dict with `model_state`
    - plain state_dict tensor map
    """
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    payload = torch.load(checkpoint_path, map_location=device)
    if isinstance(payload, dict):
        if "model_state_dict" in payload:
            state = payload["model_state_dict"]
        elif "model_state" in payload:
            state = payload["model_state"]
        else:
            state = payload
    else:
        state = payload
    model.load_state_dict(state, strict=True)


def _to_device(batch: Mapping[str, Any], device: torch.device) -> Dict[str, Any]:
    """Move tensor fields of batch mapping to target device."""
    out: Dict[str, Any] = {}
    for key, value in batch.items():
        out[key] = value.to(device) if torch.is_tensor(value) else value
    return out


def _unique_keep_order(values: Iterable[str]) -> List[str]:
    """Deduplicate values while preserving first appearance order."""
    out: List[str] = []
    seen: set[str] = set()
    for v in values:
        s = str(v)
        if s in seen:
            continue
        seen.add(s)
        out.append(s)
    return out


def _load_case_ids_from_split(case_split_path: Path, split_name: str) -> List[str]:
    """
    Load case ids from `case_split.json`.

    Args:
        case_split_path: Path to run `case_split.json`.
        split_name: One of `train|val|all`.
    """
    payload = json.loads(case_split_path.read_text(encoding="utf-8"))
    train_ids = [str(v) for v in payload.get("train_case_ids", [])]
    val_ids = [str(v) for v in payload.get("val_case_ids", [])]
    if split_name == "train":
        return _unique_keep_order(train_ids)
    if split_name == "val":
        return _unique_keep_order(val_ids)
    return _unique_keep_order(train_ids + val_ids)


def _module_config_from_snapshot_json(snapshot_path: Path) -> ModuleConfig:
    """
    Build ModuleConfig from run `config_snapshot.json`.

    Supports both logger layout variants:
    - top-level `config_snapshot` with section dictionaries
    - direct top-level section dictionaries.
    """
    payload = json.loads(snapshot_path.read_text(encoding="utf-8"))
    src = payload.get("config_snapshot", payload)
    if not isinstance(src, dict):
        raise ValueError(f"Invalid config snapshot payload in {snapshot_path}")

    preprocessing_data = dict(src.get("preprocessing", {}) or {})
    model_data = dict(src.get("model", {}) or {})
    loss_data = dict(src.get("loss", src.get("loss_kwargs", {})) or {})
    legacy_w_pointwise = None
    legacy_w_bite_tight = None
    if "w_pointwise" in loss_data:
        legacy_w_pointwise = float(loss_data.pop("w_pointwise"))
        if "use_pointwise" not in loss_data:
            loss_data["use_pointwise"] = bool(legacy_w_pointwise > 0.0)
    if "w_bite_tight" in loss_data:
        legacy_w_bite_tight = float(loss_data.pop("w_bite_tight"))
        if "use_bite_tight" not in loss_data:
            loss_data["use_bite_tight"] = bool(legacy_w_bite_tight > 0.0)
    runtime_data = dict(src.get("runtime", {}) or {})
    dataset_data = dict(src.get("dataset", {}) or {})
    training_data = dict(src.get("training", src.get("training_config", {})) or {})
    if (
        legacy_w_pointwise is not None
        and "pointwise_target_weight" not in training_data
    ):
        training_data["pointwise_target_weight"] = float(legacy_w_pointwise)
    if (
        legacy_w_bite_tight is not None
        and "bite_tight_target_weight" not in training_data
    ):
        training_data["bite_tight_target_weight"] = float(legacy_w_bite_tight)
    precompute_data = dict(src.get("precompute", {}) or {})

    for dims_key in ("rot_head_hidden_dims", "trans_head_hidden_dims"):
        if (
            dims_key in model_data
            and model_data[dims_key] is not None
            and not isinstance(model_data[dims_key], tuple)
        ):
            model_data[dims_key] = tuple(model_data[dims_key])

    return ModuleConfig(
        preprocessing=PreprocessingConfig(**preprocessing_data),
        model=ModelConfig(**model_data),
        loss=LossConfig(**loss_data),
        runtime=RuntimeConfig(**runtime_data),
        dataset=DatasetConfig(**dataset_data),
        training=TrainingConfig(**training_data),
        precompute=PrecomputeConfig(**precompute_data),
    )


def _rotation_error_deg(pred_q: torch.Tensor, target_q: torch.Tensor) -> torch.Tensor:
    """Compute per-tooth quaternion geodesic error in degrees."""
    pred_q = F.normalize(pred_q, dim=-1, eps=1e-8)
    target_q = F.normalize(target_q, dim=-1, eps=1e-8)
    dot = torch.sum(pred_q * target_q, dim=-1).abs().clamp(max=1.0)
    return 2.0 * torch.acos(dot) * (180.0 / torch.pi)


def _target_rotation_from_identity_deg(target_q: torch.Tensor) -> torch.Tensor:
    """Compute target rotation angle from identity quaternion in degrees."""
    target_q = F.normalize(target_q, dim=-1, eps=1e-8)
    # identity quaternion is [1, 0, 0, 0], so dot is absolute w component.
    w_abs = target_q[..., 0].abs().clamp(max=1.0)
    return 2.0 * torch.acos(w_abs) * (180.0 / torch.pi)


def _summary_stats(values: torch.Tensor) -> Dict[str, float]:
    """Build scalar summary stats for 1D tensor."""
    if values.numel() == 0:
        nan = float("nan")
        return {"mean": nan, "median": nan, "p90": nan, "max": nan}
    vals = values.detach().float().cpu()
    return {
        "mean": float(vals.mean().item()),
        "median": float(vals.median().item()),
        "p90": float(torch.quantile(vals, 0.9).item()),
        "max": float(vals.max().item()),
    }


def _concat_or_empty(chunks: List[torch.Tensor]) -> torch.Tensor:
    """Concatenate list of 1D tensors or return empty tensor."""
    if len(chunks) == 0:
        return torch.empty((0,), dtype=torch.float32)
    return torch.cat(chunks, dim=0)


def _safe_improvement(model_mean: float, baseline_mean: float) -> Dict[str, float]:
    """Compute absolute/relative improvement over identity baseline."""
    if not (
        torch.isfinite(torch.tensor(model_mean))
        and torch.isfinite(torch.tensor(baseline_mean))
    ):
        return {"absolute": float("nan"), "relative_pct": float("nan")}
    absolute = baseline_mean - model_mean
    if baseline_mean == 0.0:
        rel = float("nan")
    else:
        rel = 100.0 * absolute / baseline_mean
    return {"absolute": float(absolute), "relative_pct": float(rel)}


def main() -> None:
    """
    Evaluate one checkpoint on a fixed case set and report mm/deg metrics.

    Typical usage:
    - load val case ids from `case_split.json`
    - run model inference on these cases
    - compare model errors to identity baseline (`q=I`, `delta_t=0`)
    """
    parser = argparse.ArgumentParser(
        description="Evaluate PNPP checkpoint on fixed cases"
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(_default_config_path()),
        help="Path to YAML config",
    )
    parser.add_argument(
        "--config-snapshot",
        type=str,
        default=None,
        help="Optional run config_snapshot.json. If provided, model/data/training sections are loaded from it.",
    )
    parser.add_argument(
        "--checkpoint", type=str, required=True, help="Path to model checkpoint (.pt)"
    )
    parser.add_argument(
        "--case-split",
        type=str,
        default=None,
        help="Optional path to case_split.json from a training run",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="val",
        choices=["train", "val", "all"],
        help="Which split to take from --case-split",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Optional dataloader batch size override",
    )
    parser.add_argument(
        "--max-cases",
        type=int,
        default=None,
        help="Optional cap when --case-split is not used",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Optional device override (cpu|cuda|cuda:0)",
    )
    parser.add_argument(
        "--identity-shift-mm-threshold",
        type=float,
        default=1.0,
        help="Non-identity threshold for target center shift in mm",
    )
    parser.add_argument(
        "--identity-rot-deg-threshold",
        type=float,
        default=5.0,
        help="Non-identity threshold for target rotation in degrees",
    )
    parser.add_argument("--output", type=str, default=None, help="Output JSON path")
    parser.add_argument(
        "--single-batch", action="store_true", help="Process only first batch (debug)"
    )
    args = parser.parse_args()

    if args.config_snapshot is not None:
        cfg = _module_config_from_snapshot_json(Path(args.config_snapshot))
    else:
        cfg = ModuleConfig.from_yaml(args.config)
    torch.manual_seed(cfg.runtime.seed)
    random.seed(cfg.runtime.seed)

    selected_case_ids: Optional[List[str]] = None
    if args.case_split is not None:
        split_path = Path(args.case_split)
        if not split_path.exists():
            raise FileNotFoundError(f"case_split file not found: {split_path}")
        selected_case_ids = _load_case_ids_from_split(split_path, args.split)
        if len(selected_case_ids) == 0:
            raise RuntimeError(
                f"No case ids found in split={args.split} from {split_path}"
            )

    eval_batch_size = (
        cfg.dataset.batch_size if args.batch_size is None else int(args.batch_size)
    )
    if eval_batch_size <= 0:
        raise ValueError(f"batch-size must be > 0, got {eval_batch_size}")

    dataset_cfg = replace(
        cfg.dataset,
        case_ids=(
            selected_case_ids if selected_case_ids is not None else cfg.dataset.case_ids
        ),
        max_cases=(None if selected_case_ids is not None else args.max_cases),
        val_fraction=0.0,
        batch_size=eval_batch_size,
        shuffle_train=False,
        drop_last_train=False,
        use_target_pose_augmentation=False,
        target_aug_probability=0.0,
        use_locked_teeth_augmentation=False,
        locked_aug_probability=0.0,
    )
    training_cfg = replace(cfg.training, device=(args.device or cfg.training.device))
    eval_cfg = replace(cfg, dataset=dataset_cfg, training=training_cfg)

    module_dir = Path(__file__).resolve().parent.parent
    loader, _, info = build_training_dataloaders(
        module_cfg=eval_cfg, base_dir=module_dir
    )
    print("[eval] mode=with_gt")
    print(f"[eval] root={info['data_root']}")
    print(f"[eval] source={info.get('source', 'raw')}")
    print(f"[eval] cases={info['train_cases']}")
    print(f"[eval] revision={info['revision_filename']}")
    if selected_case_ids is not None:
        print(
            f"[eval] split_source={args.case_split} split={args.split} selected={len(selected_case_ids)}"
        )

    device = torch.device(eval_cfg.training.device)
    model = PNPPToothTransformer(**eval_cfg.model_kwargs()).to(device)
    ckpt_path = Path(args.checkpoint)
    try:
        _load_checkpoint(model, ckpt_path, device=device)
    except RuntimeError as exc:
        raise RuntimeError(
            f"{exc}\n\nCheckpoint/model mismatch. Use matching YAML or pass --config-snapshot "
            "from the checkpoint run (train_logs/<run_id>/config_snapshot.json)."
        ) from exc
    model.eval()
    print(f"[eval] checkpoint={ckpt_path}")
    print(f"[eval] device={device}")

    model_center_all: List[torch.Tensor] = []
    model_rot_all: List[torch.Tensor] = []
    base_center_all: List[torch.Tensor] = []
    base_rot_all: List[torch.Tensor] = []
    model_center_non_id: List[torch.Tensor] = []
    model_rot_non_id: List[torch.Tensor] = []
    base_center_non_id: List[torch.Tensor] = []
    base_rot_non_id: List[torch.Tensor] = []
    processed_batches = 0

    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            if args.single_batch and batch_idx > 0:
                break
            processed_batches += 1

            batch = _to_device(batch, device)
            centers_world_in = (
                batch["centers"] * batch["normalization_scale_xyz"].view(-1, 1, 3)
                + batch["normalization_shift"].view(-1, 1, 3)
            )
            out = model(
                sampled_centered_pcds=batch["sampled_centered_pcds"],
                centers=batch["centers"],
                tooth_mask=batch["tooth_mask"],
                centers_world=centers_world_in,
                tooth_ids=batch["tooth_ids"],
                jaw_ids=batch["jaw_ids"],
                occlusal_dirs=batch.get("occlusal_dirs", None),
                buccal_dirs=batch.get("buccal_dirs", None),
                locked_teeth_mask=batch.get("locked_teeth_mask", None),
            )

            effective_mask = batch["tooth_mask"].bool()
            if "target_tooth_mask" in batch:
                effective_mask = effective_mask & batch["target_tooth_mask"].bool()

            pred_q = out["rotations"]
            target_q = batch["target_q"]
            rot_err_deg = _rotation_error_deg(pred_q, target_q)

            pred_center_world = reconstruct_final_centers_world(
                delta_centers=out["translations"],
                input_centers=batch["centers"],
                normalization_scale_xyz=batch["normalization_scale_xyz"],
                normalization_shift=batch["normalization_shift"],
            )
            target_center_world = reconstruct_final_centers_world(
                delta_centers=batch["target_t"],
                input_centers=batch["centers"],
                normalization_scale_xyz=batch["normalization_scale_xyz"],
                normalization_shift=batch["normalization_shift"],
            )
            center_in_world = batch["centers"] * batch["normalization_scale_xyz"].view(
                -1, 1, 3
            ) + batch["normalization_shift"].view(-1, 1, 3)

            center_err_mm = torch.linalg.vector_norm(
                pred_center_world - target_center_world, dim=-1
            )
            target_shift_mm = torch.linalg.vector_norm(
                target_center_world - center_in_world, dim=-1
            )
            target_rot_from_identity_deg = _target_rotation_from_identity_deg(target_q)

            non_identity_mask = effective_mask & (
                (target_shift_mm >= float(args.identity_shift_mm_threshold))
                | (
                    target_rot_from_identity_deg
                    >= float(args.identity_rot_deg_threshold)
                )
            )

            # Identity baseline:
            # - predicted center = input center => error equals target shift
            # - predicted rotation = identity => error equals target angle from identity
            baseline_center_err_mm = target_shift_mm
            baseline_rot_err_deg = target_rot_from_identity_deg

            model_center_all.append(center_err_mm[effective_mask].detach().cpu())
            model_rot_all.append(rot_err_deg[effective_mask].detach().cpu())
            base_center_all.append(
                baseline_center_err_mm[effective_mask].detach().cpu()
            )
            base_rot_all.append(baseline_rot_err_deg[effective_mask].detach().cpu())

            model_center_non_id.append(center_err_mm[non_identity_mask].detach().cpu())
            model_rot_non_id.append(rot_err_deg[non_identity_mask].detach().cpu())
            base_center_non_id.append(
                baseline_center_err_mm[non_identity_mask].detach().cpu()
            )
            base_rot_non_id.append(
                baseline_rot_err_deg[non_identity_mask].detach().cpu()
            )

    m_center_all = _concat_or_empty(model_center_all)
    m_rot_all = _concat_or_empty(model_rot_all)
    b_center_all = _concat_or_empty(base_center_all)
    b_rot_all = _concat_or_empty(base_rot_all)
    m_center_non = _concat_or_empty(model_center_non_id)
    m_rot_non = _concat_or_empty(model_rot_non_id)
    b_center_non = _concat_or_empty(base_center_non_id)
    b_rot_non = _concat_or_empty(base_rot_non_id)

    model_all = {
        "tooth_count": int(m_center_all.numel()),
        "center_err_mm": _summary_stats(m_center_all),
        "rot_err_deg": _summary_stats(m_rot_all),
    }
    baseline_all = {
        "tooth_count": int(b_center_all.numel()),
        "center_err_mm": _summary_stats(b_center_all),
        "rot_err_deg": _summary_stats(b_rot_all),
    }
    model_non = {
        "tooth_count": int(m_center_non.numel()),
        "center_err_mm": _summary_stats(m_center_non),
        "rot_err_deg": _summary_stats(m_rot_non),
    }
    baseline_non = {
        "tooth_count": int(b_center_non.numel()),
        "center_err_mm": _summary_stats(b_center_non),
        "rot_err_deg": _summary_stats(b_rot_non),
    }

    improvements = {
        "all": {
            "center_err_mm_mean_vs_identity": _safe_improvement(
                model_all["center_err_mm"]["mean"],
                baseline_all["center_err_mm"]["mean"],
            ),
            "rot_err_deg_mean_vs_identity": _safe_improvement(
                model_all["rot_err_deg"]["mean"], baseline_all["rot_err_deg"]["mean"]
            ),
        },
        "non_identity": {
            "center_err_mm_mean_vs_identity": _safe_improvement(
                model_non["center_err_mm"]["mean"],
                baseline_non["center_err_mm"]["mean"],
            ),
            "rot_err_deg_mean_vs_identity": _safe_improvement(
                model_non["rot_err_deg"]["mean"], baseline_non["rot_err_deg"]["mean"]
            ),
        },
    }

    payload = {
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "config_path": str(args.config),
        "checkpoint": str(ckpt_path),
        "device": str(device),
        "data": {
            "root": info["data_root"],
            "source": info.get("source", "raw"),
            "revision_filename": info["revision_filename"],
            "evaluated_cases": int(info["train_cases"]),
            "case_split_path": str(args.case_split) if args.case_split else None,
            "split": str(args.split) if args.case_split else "config_case_ids_or_all",
            "selected_case_count": (
                int(len(selected_case_ids)) if selected_case_ids is not None else None
            ),
            "processed_batches": int(processed_batches),
        },
        "thresholds": {
            "identity_shift_mm_threshold": float(args.identity_shift_mm_threshold),
            "identity_rot_deg_threshold": float(args.identity_rot_deg_threshold),
            "non_identity_rule": "target_shift_mm >= threshold OR target_rot_deg >= threshold",
        },
        "model_metrics": {"all_teeth": model_all, "non_identity_teeth": model_non},
        "identity_baseline_metrics": {
            "all_teeth": baseline_all,
            "non_identity_teeth": baseline_non,
        },
        "improvements_vs_identity": improvements,
    }

    output_path = (
        Path(args.output)
        if args.output is not None
        else _default_output_path(
            module_dir=module_dir,
            ckpt_path=ckpt_path,
            split_name=(args.split if args.case_split else "config"),
        )
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("[eval] done")
    print(f"[eval] output={output_path}")
    print(
        "[eval] model(all): center_mm_mean="
        f"{model_all['center_err_mm']['mean']:.6f} rot_deg_mean={model_all['rot_err_deg']['mean']:.6f}"
    )
    print(
        "[eval] identity(all): center_mm_mean="
        f"{baseline_all['center_err_mm']['mean']:.6f} rot_deg_mean={baseline_all['rot_err_deg']['mean']:.6f}"
    )
    print(
        "[eval] model(non_identity): center_mm_mean="
        f"{model_non['center_err_mm']['mean']:.6f} rot_deg_mean={model_non['rot_err_deg']['mean']:.6f}"
    )
    print(
        "[eval] identity(non_identity): center_mm_mean="
        f"{baseline_non['center_err_mm']['mean']:.6f} rot_deg_mean={baseline_non['rot_err_deg']['mean']:.6f}"
    )


if __name__ == "__main__":
    main()


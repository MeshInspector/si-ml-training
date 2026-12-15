from __future__ import annotations

import argparse
import itertools
import json
import random
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, MutableMapping, Optional, Sequence

import torch
from pytorch3d.transforms import quaternion_apply

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover - fallback when tqdm is not installed

    def tqdm(iterable, *args, **kwargs):  # type: ignore[override]
        return iterable


if __package__ is None or __package__ == "":
    import sys

    # Allow direct execution:
    # `python pnnext_v9/cli/inference_with_gt.py`
    workspace_root = Path(__file__).resolve().parents[2]
    if str(workspace_root) not in sys.path:
        sys.path.insert(0, str(workspace_root))

    from pnnext_v9.engine.config import ModuleConfig
    from pnnext_v9.engine.inference_runtime import (
        apply_case_split_selection,
        rebuild_cfg_from_snapshot,
        resolve_checkpoint_path,
        resolve_snapshot_path,
    )
    from pnnext_v9.data.datasets import build_training_dataloaders
    from pnnext_v9.modeling.losses import combined_qt_loss
    from pnnext_v9.modeling.model import PNPPToothTransformer
    from pnnext_v9.data.preprocessing import reconstruct_final_centers_world
    from pnnext_v9.data.revision_export import (
        build_revision_payload_from_quaternions,
        save_revision_payload,
    )
else:
    from ..engine.config import ModuleConfig
    from ..engine.inference_runtime import (
        apply_case_split_selection,
        rebuild_cfg_from_snapshot,
        resolve_checkpoint_path,
        resolve_snapshot_path,
    )
    from ..data.datasets import build_training_dataloaders
    from ..modeling.losses import combined_qt_loss
    from ..modeling.model import PNPPToothTransformer
    from ..data.preprocessing import reconstruct_final_centers_world
    from ..data.revision_export import (
        build_revision_payload_from_quaternions,
        save_revision_payload,
    )

_LOSS_MATH_KEYS = {
    "w_rot",
    "w_trans",
    "w_collision",
    "w_bite_tight",
    "w_pointwise",
    "rot_mode",
    "trans_mode",
    "collision_margin",
    "collision_max_points_per_tooth",
    "use_bite_tight",
    "bite_eps_mm",
    "bite_c_min_mm",
    "bite_candidate_m",
    "bite_top_k_pairs",
    "bite_pair_nn_k",
    "bite_max_points_per_tooth",
    "use_social_six_weighting",
    "social_six_mul",
    "social_six_apply_to_rot",
    "social_six_apply_to_trans",
    "social_six_tooth_ids_upper",
    "social_six_tooth_ids_lower",
    "social_six_fallback_to_slots_if_no_labels",
    "normalize_effective_term_weights_mean_one",
    "use_occlusal_projection_overlap",
    "w_occlusal_projection_overlap",
    "use_occlusal_distance_uniformity",
    "w_occlusal_distance_uniformity",
    "occlusal_projection_tau_mm",
    "occlusal_candidate_m",
    "occlusal_pair_nn_k",
    "occlusal_max_points_per_tooth",
    "use_anterior_axis_alignment",
    "w_anterior_axis_alignment",
    "anterior_tooth_ids_upper",
    "anterior_tooth_ids_lower",
}


def _loss_math_kwargs(loss_kwargs: Mapping[str, Any]) -> Dict[str, Any]:
    """
    Keep only mathematical kwargs accepted by `combined_qt_loss(...)`.
    """
    out: Dict[str, Any] = {}
    for key, value in loss_kwargs.items():
        if key in _LOSS_MATH_KEYS:
            out[key] = value
    return out


def _default_config_path() -> Path:
    """Resolve default YAML path: `config/default_inference_with_gt.yaml`."""
    return (
        Path(__file__).resolve().parent.parent
        / "config"
        / "default_inference_with_gt.yaml"
    )


def _default_output_dir(module_dir: Path, prefix: str) -> Path:
    """Build default output directory under `inference_outputs/` with timestamp."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return module_dir / "inference_outputs" / f"{prefix}_{stamp}"


def _load_checkpoint_if_any(
    model: PNPPToothTransformer, checkpoint_path: Optional[str], device: torch.device
) -> None:
    """
    Load model weights if checkpoint path is provided.

    Supports:
    - plain state_dict `.pt`
    - checkpoint dict with `model_state_dict` (train logger format)
    - checkpoint dict with legacy `model_state`

    Args:
        model: Model instance to load weights into.
        checkpoint_path: Optional checkpoint path. If `None`, loading is skipped.
        device: Target device for checkpoint deserialization.

    Raises:
        FileNotFoundError: If the provided checkpoint path does not exist.
    """
    if not checkpoint_path:
        return
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    payload = torch.load(path, map_location=device)
    if isinstance(payload, dict):
        if "model_state_dict" in payload:
            state = payload["model_state_dict"]
        elif "model_state" in payload:
            state = payload["model_state"]
        else:
            # Allow passing plain state_dict serialized as a dict of tensor params.
            state = payload
    else:
        state = payload
    model.load_state_dict(state, strict=True)
    print(f"[ckpt] loaded: {path}")


def _transform_points(
    points: torch.Tensor, quat: torch.Tensor, centers_out: torch.Tensor
) -> torch.Tensor:
    """
    Apply per-tooth rigid transform to centered clouds.

    Args:
        points: Centered source clouds `(B, T, P, 3)` or `(B, P, 3)` depending
            on calling site after slicing.
        quat: Quaternions `(B, T, 4)` or `(B, 4)` in `(w, x, y, z)`.
        centers_out: Final tooth centers `(B, T, 3)` or `(B, 3)`.

    Returns:
        Transformed point tensor with the same batch/point structure as `points`.
    """
    q = torch.nn.functional.normalize(quat, dim=-1, eps=1e-8)
    return quaternion_apply(q.unsqueeze(-2), points) + centers_out.unsqueeze(-2)


def _to_device(batch: Mapping[str, Any], device: torch.device) -> Dict[str, Any]:
    """
    Move tensor values in batch to target device.

    Args:
        batch: Batch mapping with tensors and optional metadata fields.
        device: Target runtime device.

    Returns:
        New dictionary with tensors moved and metadata preserved as-is.
    """
    out: Dict[str, Any] = {}
    for key, value in batch.items():
        out[key] = value.to(device) if torch.is_tensor(value) else value
    return out


def _collect_model_cross_jaw_stats(model: torch.nn.Module) -> Dict[str, float]:
    """
    Collect scalar cross-jaw diagnostics exposed by model (if implemented).

    Expected keys:
    - `alpha_gate_*`
    - `bias_alpha_*`
    """
    getter = getattr(model, "get_cross_jaw_diagnostics", None)
    if not callable(getter):
        return {}
    try:
        raw = getter()
    except Exception:
        return {}
    out: Dict[str, float] = {}
    if isinstance(raw, Mapping):
        for key, value in raw.items():
            try:
                out[str(key)] = float(value)
            except (TypeError, ValueError):
                continue
    return out


def _as_case_list(
    value: Any, batch_size: int, prefix: str, start_idx: int
) -> List[str]:
    """
    Resolve per-sample case ids from collated batch metadata.

    If metadata is missing, fallback ids are generated.

    Args:
        value: Metadata field that may already contain case ids.
        batch_size: Number of samples in current batch.
        prefix: Prefix for synthetic fallback ids.
        start_idx: Running sample offset for deterministic fallback ids.

    Returns:
        List of `batch_size` case ids.
    """
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        out = [str(v) for v in value]
        if len(out) == batch_size:
            return out
    return [f"{prefix}_{start_idx + i:06d}" for i in range(batch_size)]


def _as_rev_list(value: Any, batch_size: int, fallback: str) -> List[str]:
    """
    Resolve per-sample revision names from batch metadata.

    Args:
        value: Metadata field that may contain revision names.
        batch_size: Number of samples in current batch.
        fallback: Fallback revision name when metadata is missing.

    Returns:
        List of `batch_size` revision names.
    """
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        out = [str(v) for v in value]
        if len(out) == batch_size:
            return out
    return [fallback for _ in range(batch_size)]


def _sanitize_case_path(case_id: str) -> Path:
    """
    Convert case id into safe relative path for output JSON.

    Keeps nested case ids like `EXAMPLE/v2`.
    """
    parts = [p for p in case_id.replace("\\", "/").split("/") if p]
    cleaned = [p.replace(":", "_") for p in parts]
    if not cleaned:
        cleaned = ["unknown_case"]
    return Path(*cleaned).with_suffix(".json")


def _save_json(path: Path, payload: Mapping[str, Any]) -> None:
    """
    Write JSON payload with stable UTF-8 formatting.

    Args:
        path: Destination JSON path.
        payload: Serializable mapping to write.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def _case_loss(
    batch: Mapping[str, Any],
    index: int,
    pred_q: torch.Tensor,
    pred_t: torch.Tensor,
    loss_kwargs: Mapping[str, Any],
) -> Dict[str, float]:
    """
    Compute loss metrics for a single case from a collated batch.

    Loss is mixed-space:
    - base rot/trans/pointwise/collision terms use normalized-space tensors;
    - bite_tight branch (when enabled) uses world-space geometry inputs.

    Args:
        batch: Collated batch mapping.
        index: Sample index inside batch.
        pred_q: Predicted quaternion tensor for one case `(1, T, 4)`.
        pred_t: Predicted delta-center tensor for one case `(1, T, 3)`.
        loss_kwargs: Arguments forwarded to `combined_qt_loss(...)`.

    Returns:
        Plain-Python dictionary of scalar losses for one case.
    """
    src = batch["sampled_centered_pcds"][index : index + 1]
    tgt_q = batch["target_q"][index : index + 1]
    tgt_t = batch["target_t"][index : index + 1]
    centers_in = batch["centers"][index : index + 1]
    pred_center_out = centers_in + pred_t
    tgt_center_out = centers_in + tgt_t
    pred_pts = _transform_points(src, pred_q, pred_center_out)
    tgt_pts = _transform_points(src, tgt_q, tgt_center_out)
    kwargs = _loss_math_kwargs(loss_kwargs)
    bite_active = bool(kwargs.get("use_bite_tight", False)) and (
        float(kwargs.get("w_bite_tight", 0.0)) > 0.0
    )
    occlusal_active = bool(kwargs.get("use_occlusal_projection_overlap", False)) or bool(
        kwargs.get("use_occlusal_distance_uniformity", False)
    )
    anterior_active = bool(kwargs.get("use_anterior_axis_alignment", False))
    pred_pts_world = None
    tgt_pts_world = None
    target_centers_world = None
    if bite_active or occlusal_active or anterior_active:
        scale_xyz = batch["normalization_scale_xyz"][index : index + 1]
        shift_xyz = batch["normalization_shift"][index : index + 1]
        scale = scale_xyz.view(-1, 1, 1, 3)
        shift = shift_xyz.view(-1, 1, 1, 3)
        pred_pts_world = pred_pts * scale + shift
        tgt_pts_world = tgt_pts * scale + shift
        target_centers_world = reconstruct_final_centers_world(
            delta_centers=tgt_t,
            input_centers=centers_in,
            normalization_scale_xyz=scale_xyz,
            normalization_shift=shift_xyz,
        )
    loss_dict = combined_qt_loss(
        pred_q=pred_q,
        pred_t=pred_t,
        target_q=tgt_q,
        target_t=tgt_t,
        pred_points=pred_pts,
        target_points=tgt_pts,
        pred_points_world=pred_pts_world,
        target_points_world=tgt_pts_world,
        target_centers_world=target_centers_world,
        jaw_ids=(
            batch["jaw_ids"][index : index + 1]
            if ("jaw_ids" in batch and torch.is_tensor(batch["jaw_ids"]))
            else None
        ),
        tooth_mask=batch["tooth_mask"][index : index + 1],
        target_tooth_mask=(
            batch["target_tooth_mask"][index : index + 1]
            if "target_tooth_mask" in batch
            else None
        ),
        tooth_label_ids=(
            batch["tooth_label_ids"][index : index + 1]
            if (
                "tooth_label_ids" in batch and torch.is_tensor(batch["tooth_label_ids"])
            )
            else None
        ),
        occlusal_dirs=(
            batch["occlusal_dirs"][index : index + 1]
            if ("occlusal_dirs" in batch and torch.is_tensor(batch["occlusal_dirs"]))
            else None
        ),
        **kwargs,
    )
    return {k: float(v.detach().cpu()) for k, v in loss_dict.items()}


def _mean_metrics(
    sum_metrics: Mapping[str, float], count_metrics: Mapping[str, int]
) -> Dict[str, float]:
    """
    Convert accumulated metric sums into means.

    Args:
        sum_metrics: Mapping `metric_name -> accumulated sum`.
        count_metrics: Mapping `metric_name -> number of contributing cases`.

    Returns:
        Mapping `metric_name -> mean value`.
    """
    out: Dict[str, float] = {}
    for key, val in sum_metrics.items():
        denom = int(count_metrics.get(key, 0))
        if denom <= 0:
            continue
        out[key] = float(val / float(denom))
    return out


def main() -> None:
    """
    Inference + GT evaluation entrypoint.

    This script:
    1) loads real-data batches with revision targets,
    2) runs model forward for all batches (or one with `--single-batch`),
    3) computes and aggregates configured losses across processed cases,
    4) writes case-wise prediction/evaluation JSON files.

    Export contract:
    - predictions are written as final centers in selected `output_space`
    - targets are exported with the same final-center semantics
    - per-case losses are always computed in normalized model space
    """
    parser = argparse.ArgumentParser(
        description="PNPP inference with GT (loss evaluation)"
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(_default_config_path()),
        help="Path to YAML config",
    )
    parser.add_argument(
        "--checkpoint", type=str, default=None, help="Optional model checkpoint (.pt)"
    )
    parser.add_argument(
        "--single-batch",
        action="store_true",
        help="Process only first dataloader batch (debug/demo mode).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory for case-wise evaluation export (default: auto timestamped folder).",
    )
    args = parser.parse_args()

    module_dir = Path(__file__).resolve().parent.parent
    base_cfg = ModuleConfig.from_yaml(args.config)
    snapshot_meta: Optional[Dict[str, Any]] = None
    if bool(base_cfg.runtime.use_train_snapshot):
        snapshot_path = resolve_snapshot_path(base_cfg, module_dir=module_dir)
        if snapshot_path is None:
            raise ValueError(
                "runtime.use_train_snapshot=true requires either "
                "runtime.train_run_id or runtime.config_snapshot_path."
            )
        cfg, snapshot_meta = rebuild_cfg_from_snapshot(
            base_cfg, snapshot_path=snapshot_path
        )
        print(f"[cfg] using train snapshot: {snapshot_path}")
        ignored = (
            snapshot_meta.get("ignored_snapshot_keys", {}) if snapshot_meta else {}
        )
        ignored_flat = [f"{k}:{','.join(v)}" for k, v in ignored.items() if v]
        if ignored_flat:
            print(f"[cfg] ignored unknown snapshot keys -> {' | '.join(ignored_flat)}")
    else:
        cfg = base_cfg
        if base_cfg.runtime.config_snapshot_path or base_cfg.runtime.train_run_id:
            print(
                "[cfg] snapshot fields are set but runtime.use_train_snapshot=false -> ignored"
            )

    cfg, case_split_meta = apply_case_split_selection(cfg, module_dir=module_dir)
    if case_split_meta is not None:
        print(
            "[data] case_split enabled: "
            f"subset={case_split_meta['case_split_subset']} "
            f"selected={case_split_meta['selected_case_count']} "
            f"path={case_split_meta['case_split_path']}"
        )

    torch.manual_seed(cfg.runtime.seed)
    random.seed(cfg.runtime.seed)

    output_space = str(cfg.runtime.output_space).strip().lower()
    if output_space not in {"normalized", "world"}:
        raise ValueError(
            f"Unsupported runtime.output_space: {cfg.runtime.output_space}. Use normalized|world"
        )
    export_revision_json = bool(cfg.runtime.export_revision_json)
    export_target_revision_json = bool(cfg.runtime.export_target_revision_json)

    device = torch.device(cfg.training.device)
    model = PNPPToothTransformer(**cfg.model_kwargs()).to(device)
    checkpoint_path, checkpoint_meta = resolve_checkpoint_path(
        cfg=cfg,
        module_dir=module_dir,
        cli_checkpoint=args.checkpoint,
    )
    _load_checkpoint_if_any(
        model,
        str(checkpoint_path) if checkpoint_path is not None else None,
        device=device,
    )
    if checkpoint_path is None:
        print(
            "[ckpt] no checkpoint provided/resolved -> using randomly initialized weights"
        )
    model.eval()
    model_cross_jaw_stats = _collect_model_cross_jaw_stats(model)

    output_dir = (
        Path(args.output_dir)
        if args.output_dir is not None
        else _default_output_dir(module_dir, "inference_with_gt")
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    case_json_dir = output_dir / str(cfg.runtime.case_json_subdir)
    case_json_dir.mkdir(parents=True, exist_ok=True)
    pred_revision_json_base_dir = output_dir / str(cfg.runtime.revision_json_subdir)
    target_revision_json_base_dir = output_dir / str(
        cfg.runtime.target_revision_json_subdir
    )

    eval_loss_kwargs = cfg.loss_kwargs()
    if bool(eval_loss_kwargs.get("use_pointwise", False)):
        target_pw = cfg.training.pointwise_target_weight
        eval_loss_kwargs["w_pointwise"] = 0.0 if target_pw is None else float(target_pw)
    else:
        eval_loss_kwargs["w_pointwise"] = 0.0
    if bool(eval_loss_kwargs.get("use_bite_tight", False)):
        target_bite = cfg.training.bite_tight_target_weight
        if target_bite is None or float(target_bite) <= 0.0:
            raise ValueError(
                "loss.use_bite_tight=true requires training.bite_tight_target_weight > 0 "
                "after config/snapshot resolution."
            )
        eval_loss_kwargs["w_bite_tight"] = float(target_bite)
    else:
        eval_loss_kwargs["w_bite_tight"] = 0.0

    train_loader, _, info = build_training_dataloaders(
        module_cfg=cfg, base_dir=module_dir
    )
    print("[data] mode=real_with_gt")
    print(f"[data] root={info['data_root']}")
    print(f"[data] source={info.get('source', 'raw')}")
    if info.get("source", "raw") == "precomputed":
        print(f"[data] preprocess_hash={info.get('preprocess_hash')}")
    print(f"[data] revision={info['revision_filename']}")
    print(f"[data] total_cases={info['total_cases']}")
    print(
        "[data] directions "
        f"enabled={info.get('use_tooth_directions', False)} "
        f"file={info.get('tooth_directions_filename', '')}"
    )
    if info.get("use_tooth_directions", False):
        aliases = info.get("direction_aliases", {})
        print(
            "[data] direction aliases "
            f"tooth={aliases.get('tooth', [])} "
            f"occlusal={aliases.get('occlusal', [])} "
            f"buccal={aliases.get('buccal', [])}"
        )

    revision_filename_for_export = str(info.get("revision_filename", "")).strip()
    if not revision_filename_for_export:
        revision_filename_for_export = str(cfg.dataset.revision_filename or "").strip()
    if not revision_filename_for_export:
        revision_filename_for_export = "revision1.json"
    revision_stem = Path(revision_filename_for_export).stem
    pred_revision_json_dir = pred_revision_json_base_dir / revision_stem
    target_revision_json_dir = target_revision_json_base_dir / revision_stem
    if export_revision_json:
        pred_revision_json_dir.mkdir(parents=True, exist_ok=True)
    if export_target_revision_json:
        target_revision_json_dir.mkdir(parents=True, exist_ok=True)

    print(f"[infer] output_space={output_space}")
    print(f"[infer] output_dir={output_dir}")
    print(f"[infer] case_json_dir={case_json_dir}")
    if export_revision_json:
        print(f"[infer] export_revision_json=true -> {pred_revision_json_dir}")
    if export_target_revision_json:
        print(f"[infer] export_target_revision_json=true -> {target_revision_json_dir}")
    if args.single_batch:
        print("[infer] single_batch=true")

    sum_metrics: MutableMapping[str, float] = {}
    count_metrics: MutableMapping[str, int] = {}
    sum_forward_metrics: MutableMapping[str, float] = {}
    count_forward_metrics: MutableMapping[str, int] = {}
    exported_cases = 0
    processed_batches = 0
    batch_iter = (
        itertools.islice(train_loader, 1) if args.single_batch else train_loader
    )
    progress_total = (
        1
        if args.single_batch
        else (len(train_loader) if hasattr(train_loader, "__len__") else None)
    )
    with torch.no_grad():
        for batch_idx, batch in enumerate(
            tqdm(batch_iter, total=progress_total, desc="infer_with_gt", unit="batch")
        ):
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
            )

            pred_t_world = None
            target_t_world = None
            if (
                output_space == "world"
                or export_revision_json
                or export_target_revision_json
            ):
                pred_t_world = reconstruct_final_centers_world(
                    delta_centers=out["translations"],
                    input_centers=batch["centers"],
                    normalization_scale_xyz=batch["normalization_scale_xyz"],
                    normalization_shift=batch["normalization_shift"],
                )
                target_t_world = reconstruct_final_centers_world(
                    delta_centers=batch["target_t"],
                    input_centers=batch["centers"],
                    normalization_scale_xyz=batch["normalization_scale_xyz"],
                    normalization_shift=batch["normalization_shift"],
                )
            if output_space == "world":
                pred_t_out = pred_t_world
                target_t_out = target_t_world
            else:
                pred_t_out = batch["centers"] + out["translations"]
                target_t_out = batch["centers"] + batch["target_t"]

            bsz = int(out["rotations"].shape[0])
            if "cross_jaw_contribution" in out:
                cj = out["cross_jaw_contribution"]
                cj_val = (
                    float(cj.detach().cpu()) if torch.is_tensor(cj) else float(cj)
                )
                # Weight by batch size for case-level comparable averaging.
                sum_forward_metrics["cross_jaw_contribution"] = float(
                    sum_forward_metrics.get("cross_jaw_contribution", 0.0)
                    + cj_val * float(bsz)
                )
                count_forward_metrics["cross_jaw_contribution"] = int(
                    count_forward_metrics.get("cross_jaw_contribution", 0) + int(bsz)
                )
            case_ids = _as_case_list(
                value=batch.get("case_id", None),
                batch_size=bsz,
                prefix="case",
                start_idx=exported_cases,
            )
            rev_names = _as_rev_list(
                value=batch.get("revision_name", None),
                batch_size=bsz,
                fallback=str(info["revision_filename"]),
            )

            for i in range(bsz):
                case_id = case_ids[i]
                pred_q_i = out["rotations"][i : i + 1]
                pred_t_i = out["translations"][i : i + 1]
                case_losses = _case_loss(
                    batch=batch,
                    index=i,
                    pred_q=pred_q_i,
                    pred_t=pred_t_i,
                    loss_kwargs=eval_loss_kwargs,
                )
                for key, val in case_losses.items():
                    sum_metrics[key] = float(sum_metrics.get(key, 0.0) + val)
                    count_metrics[key] = int(count_metrics.get(key, 0) + 1)

                payload: Dict[str, Any] = {
                    "case_id": case_id,
                    "revision_name": rev_names[i],
                    "output_space": output_space,
                    "rotations_wxyz_pred": out["rotations"][i].detach().cpu().tolist(),
                    "translations_pred": pred_t_out[i].detach().cpu().tolist(),
                    "rotations_wxyz_target": batch["target_q"][i]
                    .detach()
                    .cpu()
                    .tolist(),
                    "translations_target": target_t_out[i].detach().cpu().tolist(),
                    "tooth_mask": batch["tooth_mask"][i].detach().cpu().tolist(),
                    "target_tooth_mask": batch["target_tooth_mask"][i]
                    .detach()
                    .cpu()
                    .tolist(),
                    "tooth_ids": batch["tooth_ids"][i].detach().cpu().tolist(),
                    "normalization_scale_xyz": batch["normalization_scale_xyz"][i]
                    .detach()
                    .cpu()
                    .tolist(),
                    "normalization_shift": batch["normalization_shift"][i]
                    .detach()
                    .cpu()
                    .tolist(),
                    "losses": case_losses,
                }
                if "tooth_label_ids" in batch and torch.is_tensor(
                    batch["tooth_label_ids"]
                ):
                    payload["tooth_label_ids"] = (
                        batch["tooth_label_ids"][i].detach().cpu().tolist()
                    )
                if "jaw_ids" in batch and torch.is_tensor(batch["jaw_ids"]):
                    payload["jaw_ids"] = batch["jaw_ids"][i].detach().cpu().tolist()

                out_path = case_json_dir / _sanitize_case_path(case_id)
                _save_json(out_path, payload)
                if export_revision_json or export_target_revision_json:
                    tooth_label_ids_i = (
                        batch["tooth_label_ids"][i].detach().cpu()
                        if "tooth_label_ids" in batch
                        and torch.is_tensor(batch["tooth_label_ids"])
                        else batch["tooth_ids"][i].detach().cpu()
                    )
                    export_mask_i = batch["tooth_mask"][i].detach().cpu().bool()
                    if "target_tooth_mask" in batch and torch.is_tensor(
                        batch["target_tooth_mask"]
                    ):
                        export_mask_i = (
                            export_mask_i
                            & batch["target_tooth_mask"][i].detach().cpu().bool()
                        )
                    if export_revision_json:
                        pred_revision_payload = build_revision_payload_from_quaternions(
                            rotations_wxyz=out["rotations"][i].detach().cpu(),
                            final_centers_world=pred_t_world[i].detach().cpu(),
                            input_centers=batch["centers"][i].detach().cpu(),
                            normalization_scale_xyz=batch["normalization_scale_xyz"][i]
                            .detach()
                            .cpu(),
                            normalization_shift=batch["normalization_shift"][i]
                            .detach()
                            .cpu(),
                            tooth_mask=export_mask_i,
                            tooth_label_ids=tooth_label_ids_i,
                        )
                        save_revision_payload(
                            pred_revision_json_dir / _sanitize_case_path(case_id),
                            pred_revision_payload,
                        )
                    if export_target_revision_json:
                        target_revision_payload = (
                            build_revision_payload_from_quaternions(
                                rotations_wxyz=batch["target_q"][i].detach().cpu(),
                                final_centers_world=target_t_world[i].detach().cpu(),
                                input_centers=batch["centers"][i].detach().cpu(),
                                normalization_scale_xyz=batch[
                                    "normalization_scale_xyz"
                                ][i]
                                .detach()
                                .cpu(),
                                normalization_shift=batch["normalization_shift"][i]
                                .detach()
                                .cpu(),
                                tooth_mask=export_mask_i,
                                tooth_label_ids=tooth_label_ids_i,
                            )
                        )
                        save_revision_payload(
                            target_revision_json_dir / _sanitize_case_path(case_id),
                            target_revision_payload,
                        )
                exported_cases += 1

    mean_losses = _mean_metrics(sum_metrics, count_metrics)
    mean_forward_metrics = _mean_metrics(sum_forward_metrics, count_forward_metrics)
    bite_cpred_cases = int(count_metrics.get("bite_c_pred_mean", 0))
    if bool(eval_loss_kwargs.get("use_bite_tight", False)):
        mean_losses["bite_c_pred_mean_coverage"] = float(
            bite_cpred_cases / max(int(exported_cases), 1)
        )
    print(
        f"[done] processed_batches={processed_batches} exported_cases={exported_cases}"
    )
    print(f"[done] mean_losses={mean_losses}")
    if len(mean_forward_metrics) > 0:
        print(f"[done] mean_model_forward_metrics={mean_forward_metrics}")
    if len(model_cross_jaw_stats) > 0:
        print(f"[done] model_cross_jaw_diagnostics={model_cross_jaw_stats}")

    summary = {
        "mode": "real_with_gt",
        "output_space": output_space,
        "export_revision_json": bool(export_revision_json),
        "revision_json_dir": (
            str(pred_revision_json_dir) if export_revision_json else None
        ),
        "export_target_revision_json": bool(export_target_revision_json),
        "target_revision_json_dir": (
            str(target_revision_json_dir) if export_target_revision_json else None
        ),
        "single_batch": bool(args.single_batch),
        "processed_batches": int(processed_batches),
        "exported_cases": int(exported_cases),
        "output_dir": str(output_dir),
        "case_json_dir": str(case_json_dir),
        "mean_losses": mean_losses,
        "mean_model_forward_metrics": mean_forward_metrics,
        "model_cross_jaw_diagnostics": model_cross_jaw_stats,
        "bite_c_pred_mean_cases": int(bite_cpred_cases),
        "bite_c_pred_mean_case_coverage": (
            float(bite_cpred_cases / max(int(exported_cases), 1))
            if bool(eval_loss_kwargs.get("use_bite_tight", False))
            else None
        ),
        "use_train_snapshot": bool(cfg.runtime.use_train_snapshot),
        "snapshot_meta": snapshot_meta,
        "checkpoint_meta": checkpoint_meta,
        "case_split_meta": case_split_meta,
    }
    _save_json(output_dir / "summary.json", summary)
    print(f"[done] summary={output_dir / 'summary.json'}")


if __name__ == "__main__":
    main()


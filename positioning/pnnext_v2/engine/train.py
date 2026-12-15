from __future__ import annotations

import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, MutableMapping, Optional

import torch
from torch import nn
from pytorch3d.transforms import quaternion_apply

from .config import TrainingConfig
from .logger import RunLogger
from ..modeling.losses import combined_qt_loss


def _to_device(batch: Mapping[str, Any], device: torch.device) -> Dict[str, Any]:
    """
    Move tensor fields of a batch mapping to a target device.

    This helper keeps non-tensor fields unchanged (for example `case_id`,
    `revision_name`, python numbers, lists), which allows dataloader metadata to
    pass through training/evaluation loops without extra filtering logic.

    Args:
        batch: Batch dictionary from dataloader/collate. Values may be tensors
            or arbitrary python objects.
        device: Target device where tensor values should be moved.

    Returns:
        New dictionary with the same keys as `batch`:
        - tensor values moved via `value.to(device)`
        - non-tensor values copied as-is (same object reference).
    """
    out: Dict[str, Any] = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            out[key] = value.to(device)
        else:
            out[key] = value
    return out


def _apply_aug_jitter(
    batch: Dict[str, Any],
    use_aug_jitter: bool,
    sigma: float,
    clip: float,
    p_apply: float,
) -> None:
    """
    Apply train-time Gaussian jitter to `sampled_centered_pcds` in-place.

    Jitter policy:
    - active only when `use_aug_jitter=True`;
    - affects only input points (`sampled_centered_pcds`);
    - noise per coordinate: `N(0, sigma)`, then clamp to `[-clip, clip]`;
    - per-sample Bernoulli gate with probability `p_apply`.
    - if `tooth_mask` is present, jitter is applied only to valid teeth.

    Args:
        batch: Device-mapped mutable batch dictionary.
        use_aug_jitter: Global switch from training config.
        sigma: Gaussian std in normalized coordinates.
        clip: Per-coordinate clamp in normalized coordinates.
        p_apply: Per-sample probability to enable jitter.
    """
    if not bool(use_aug_jitter):
        return
    if float(p_apply) <= 0.0:
        return

    x = batch.get("sampled_centered_pcds", None)
    if x is None or (not torch.is_tensor(x)):
        return
    if x.ndim != 4:
        return

    noise = torch.randn_like(x) * float(sigma)
    noise = torch.clamp(noise, min=-float(clip), max=float(clip))

    bsz = int(x.shape[0])
    if float(p_apply) >= 1.0:
        sample_gate = torch.ones((bsz, 1, 1, 1), dtype=x.dtype, device=x.device)
    else:
        sample_gate = (torch.rand((bsz, 1, 1, 1), device=x.device) < float(p_apply)).to(
            dtype=x.dtype
        )

    tooth_gate = torch.ones(
        (bsz, int(x.shape[1]), 1, 1), dtype=x.dtype, device=x.device
    )
    tooth_mask = batch.get("tooth_mask", None)
    if tooth_mask is not None and torch.is_tensor(tooth_mask):
        if (
            tooth_mask.ndim == 2
            and tooth_mask.shape[0] == bsz
            and tooth_mask.shape[1] == int(x.shape[1])
        ):
            tooth_gate = (
                tooth_mask.to(device=x.device, dtype=x.dtype)
                .unsqueeze(-1)
                .unsqueeze(-1)
            )

    batch["sampled_centered_pcds"] = x + noise * sample_gate * tooth_gate


def _apply_center_jitter(
    batch: Dict[str, Any],
    use_center_jitter: bool,
    sigma_mm: float,
    clip_mm: float,
    p_apply: float,
) -> None:
    """
    Apply train-time Gaussian jitter to `centers` in mm-first semantics.

    Policy:
    - active only when `use_center_jitter=True`;
    - noise is sampled in world-space millimeters, then converted to normalized
      space via `eps_norm = eps_mm / normalization_scale_xyz`;
    - per-sample Bernoulli gate with probability `p_apply`;
    - applied only to valid teeth by `tooth_mask`.

    Delta-center supervision consistency:
    - centers are shifted: `centers <- centers + eps_norm`
    - target deltas are corrected: `target_t <- target_t - eps_norm`
    so `center_out = centers + target_t` stays unchanged for valid teeth.

    Args:
        batch: Device-mapped mutable batch dictionary.
        use_center_jitter: Global center-jitter switch.
        sigma_mm: Gaussian std in mm.
        clip_mm: Per-coordinate clamp in mm.
        p_apply: Per-sample probability to enable center jitter.
    """
    if not bool(use_center_jitter):
        return
    if float(p_apply) <= 0.0:
        return

    centers = batch.get("centers", None)
    target_t = batch.get("target_t", None)
    scale_xyz = batch.get("normalization_scale_xyz", None)
    if centers is None or target_t is None or scale_xyz is None:
        return
    if (
        (not torch.is_tensor(centers))
        or (not torch.is_tensor(target_t))
        or (not torch.is_tensor(scale_xyz))
    ):
        return
    if centers.ndim != 3 or target_t.ndim != 3 or centers.shape != target_t.shape:
        return

    bsz, num_teeth, _ = centers.shape
    noise_mm = torch.randn_like(centers) * float(sigma_mm)
    noise_mm = torch.clamp(noise_mm, min=-float(clip_mm), max=float(clip_mm))

    if float(p_apply) >= 1.0:
        sample_gate = torch.ones(
            (bsz, 1, 1), dtype=centers.dtype, device=centers.device
        )
    else:
        sample_gate = (
            torch.rand((bsz, 1, 1), device=centers.device) < float(p_apply)
        ).to(dtype=centers.dtype)

    tooth_gate = torch.ones(
        (bsz, num_teeth, 1), dtype=centers.dtype, device=centers.device
    )
    tooth_mask = batch.get("tooth_mask", None)
    if tooth_mask is not None and torch.is_tensor(tooth_mask):
        if (
            tooth_mask.ndim == 2
            and tooth_mask.shape[0] == bsz
            and tooth_mask.shape[1] == num_teeth
        ):
            tooth_gate = tooth_mask.to(
                device=centers.device, dtype=centers.dtype
            ).unsqueeze(-1)

    scale = scale_xyz.to(device=centers.device, dtype=centers.dtype)
    if scale.ndim == 1 and scale.shape[0] == 3:
        scale = scale.view(1, 1, 3).expand(bsz, num_teeth, 3)
    elif scale.ndim == 2 and scale.shape[0] == bsz and scale.shape[1] == 3:
        scale = scale.unsqueeze(1).expand(bsz, num_teeth, 3)
    elif scale.ndim == 3 and scale.shape[0] == bsz and scale.shape[-1] == 3:
        if scale.shape[1] == 1:
            scale = scale.expand(bsz, num_teeth, 3)
        elif scale.shape[1] != num_teeth:
            return
    else:
        return
    scale = torch.clamp(scale, min=1e-8)

    eps_norm = (noise_mm * sample_gate * tooth_gate) / scale
    batch["centers"] = centers + eps_norm
    batch["target_t"] = target_t - eps_norm


def _build_runtime_metrics(
    device: torch.device, epoch_wall_time_sec: float, epoch_cpu_time_sec: float
) -> Dict[str, float]:
    """
    Build runtime/system metrics dictionary for one epoch log row.

    Always reports wall-clock and process CPU time.
    On CUDA device, also attempts to collect memory counters (current + peak).
    CUDA metric collection is intentionally best-effort: failures are ignored.

    Args:
        device: Active runtime device used by training loop.
        epoch_wall_time_sec: Wall-clock epoch duration in seconds.
        epoch_cpu_time_sec: Process CPU time consumed by epoch in seconds.

    Returns:
        Dictionary of scalar floats. Possible keys:
        - always: `epoch_wall_time_sec`, `epoch_cpu_time_sec`
        - CUDA only (if available): `cuda_mem_allocated_mb`,
          `cuda_mem_reserved_mb`, `cuda_max_mem_allocated_mb`,
          `cuda_max_mem_reserved_mb`
    """
    metrics: Dict[str, float] = {
        "epoch_wall_time_sec": float(epoch_wall_time_sec),
        "epoch_cpu_time_sec": float(epoch_cpu_time_sec),
    }
    if device.type == "cuda" and torch.cuda.is_available():
        try:
            metrics["cuda_mem_allocated_mb"] = float(
                torch.cuda.memory_allocated(device) / (1024**2)
            )
            metrics["cuda_mem_reserved_mb"] = float(
                torch.cuda.memory_reserved(device) / (1024**2)
            )
            metrics["cuda_max_mem_allocated_mb"] = float(
                torch.cuda.max_memory_allocated(device) / (1024**2)
            )
            metrics["cuda_max_mem_reserved_mb"] = float(
                torch.cuda.max_memory_reserved(device) / (1024**2)
            )
        except Exception:
            pass
    return metrics


def _transform_points(
    points: torch.Tensor, quat: torch.Tensor, trans: torch.Tensor
) -> torch.Tensor:
    """
    Apply per-tooth rigid transforms to batched point clouds.

    Mathematical form per point:
    `p_out = R(q) * p_in + t`
    where quaternion `q` is normalized inside this function.

    Args:
        points: Source point clouds with shape `(B, T, P, 3)`.
        quat: Per-tooth quaternions with shape `(B, T, 4)` in `(w, x, y, z)`.
            May be non-unit; function normalizes before applying.
        trans: Per-tooth output centers with shape `(B, T, 3)`.

    Returns:
        Transformed clouds with the same shape `(B, T, P, 3)`.
    """
    # Use PyTorch3D quaternion primitive instead of custom matrix conversion.
    # quaternion_apply expects quaternions in (w, x, y, z) and broadcasts over points.
    q = torch.nn.functional.normalize(quat, dim=-1, eps=1e-8)
    rotated = quaternion_apply(q.unsqueeze(-2), points)
    return rotated + trans.unsqueeze(-2)


def _build_point_cloud_targets(
    batch: Mapping[str, torch.Tensor],
    pred_q: torch.Tensor,
    pred_t: torch.Tensor,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """
    Build point-cloud tensors for geometric loss terms (collision/pointwise).

    Strategy:
    - Source points are taken from `sampled_centered_pcds`.
    - Model translation head predicts center deltas.
    - Final centers are reconstructed as:
      `center_out = center_in + delta`.
    - `pred_points`/`target_points` are built via `R*x + center_out`.
    - If `target_points` exists in batch, use it.
      Otherwise synthesize target clouds by applying target `(q, t)` to source points.

    Args:
        batch: Batch mapping from dataloader/collate.
            Expected optional keys:
            - `sampled_centered_pcds` `(B, T, P, 3)` (required for this helper)
            - optional precomputed `target_points` `(B, T, P, 3)`
            - optional `centers` `(B, T, 3)` input centers in normalized space
            - optional `target_q` `(B, T, 4)` and `target_t` `(B, T, 3)` for
              synthesized target clouds.
        pred_q: Predicted quaternions `(B, T, 4)`.
        pred_t: Predicted center deltas `(B, T, 3)`.

    Returns:
        Tuple `(pred_points, target_points)` each with shape `(B, T, P, 3)`,
        or `(None, None)` when source point clouds are unavailable.

        Notes:
        - `pred_points` is always built when source points exist.
        - `target_points` may be `None` if neither direct `target_points` nor
          `(target_q,target_t)` are available.
    """
    source_points = batch.get("sampled_centered_pcds", None)
    centers = batch.get("centers", None)
    if source_points is None or centers is None:
        return None, None

    pred_center_out = centers + pred_t
    pred_points = _transform_points(source_points, pred_q, pred_center_out)
    target_points = batch.get("target_points", None)
    if target_points is None:
        target_q = batch.get("target_q", None)
        target_t = batch.get("target_t", None)
        if target_q is not None and target_t is not None:
            target_center_out = centers + target_t
            target_points = _transform_points(
                source_points, target_q, target_center_out
            )

    return pred_points, target_points


def compute_loss_dict(
    model: nn.Module,
    batch: Mapping[str, torch.Tensor],
    loss_kwargs: Mapping[str, Any],
) -> Dict[str, torch.Tensor]:
    """
    Run model forward and compute all configured loss components for one batch.

    Required batch keys:
    - `sampled_centered_pcds`: `(B, T, P, 3)`
    - `centers`: `(B, T, 3)`
    - `tooth_mask`: `(B, T)` input-side presence mask for model forward
    - `target_q`: `(B, T, 4)`
    - `target_t`: `(B, T, 3)` center delta targets in normalized space

    Optional batch keys:
    - `tooth_ids`: `(B, T)`
    - `jaw_ids`: `(B, T)`
    - `target_tooth_mask`: `(B, T)` target-side supervision mask.
      If provided, teeth missing in revision targets are excluded from loss,
      while still allowed to remain in model input context.
    - `target_points`: `(B, T, P, 3)` for pointwise supervision

    Args:
        model: Pose-regression model that returns dictionary with:
            - `rotations` `(B, T, 4)`
            - `translations` `(B, T, 3)`
        batch: Mini-batch tensor mapping from dataloader.
        loss_kwargs: Keyword args forwarded to `combined_qt_loss`, including
            scalar weights and mode flags.

    Returns:
        Dictionary containing:
        - all keys from `combined_qt_loss`
        - `pred_q`
        - `pred_t`

        Typical scalar keys from loss function:
        `loss_total`, `loss_rot`, `loss_trans`.
        Optional keys appear only when enabled and computable:
        `loss_collision`, `loss_pointwise`.
    """
    out = model(
        sampled_centered_pcds=batch["sampled_centered_pcds"],
        centers=batch["centers"],
        tooth_mask=batch["tooth_mask"],
        tooth_ids=batch.get("tooth_ids", None),
        jaw_ids=batch.get("jaw_ids", None),
        occlusal_dirs=batch.get("occlusal_dirs", None),
        buccal_dirs=batch.get("buccal_dirs", None),
    )

    pred_q = out["rotations"]
    pred_t = out["translations"]
    target_q = batch["target_q"]
    target_t = batch["target_t"]
    target_tooth_mask = batch.get("target_tooth_mask", None)

    pred_points = None
    target_points = None
    if (loss_kwargs.get("w_collision", 0.0) > 0.0) or (
        loss_kwargs.get("w_pointwise", 0.0) > 0.0
    ):
        pred_points, target_points = _build_point_cloud_targets(batch, pred_q, pred_t)

    loss_call_kwargs = dict(loss_kwargs)
    # `use_pointwise` is a training policy flag, not a mathematical loss argument.
    loss_call_kwargs.pop("use_pointwise", None)
    losses = combined_qt_loss(
        pred_q=pred_q,
        pred_t=pred_t,
        target_q=target_q,
        target_t=target_t,
        tooth_mask=batch["tooth_mask"],
        target_tooth_mask=target_tooth_mask,
        tooth_label_ids=batch.get("tooth_label_ids", None),
        pred_points=pred_points,
        target_points=target_points,
        **loss_call_kwargs,
    )
    losses["pred_q"] = pred_q
    losses["pred_t"] = pred_t
    return losses


def _aggregate_metrics(step_metrics: list[Mapping[str, float]]) -> Dict[str, float]:
    """
    Average scalar step metrics across an epoch.

    Args:
        step_metrics: List of per-step scalar dictionaries.
            Assumes comparable metric names across steps.

    Returns:
        Dictionary of per-key means.
        Empty dict if `step_metrics` is empty.

    Notes:
        Keys are taken from the first element. Missing keys in later steps are
        skipped for that key's mean.
    """
    if not step_metrics:
        return {}

    keys: list[str] = []
    seen: set[str] = set()
    for row in step_metrics:
        for key in row.keys():
            if key not in seen:
                seen.add(key)
                keys.append(key)

    out: Dict[str, float] = {}
    for key in keys:
        vals = [m[key] for m in step_metrics if key in m]
        out[key] = float(sum(vals) / max(len(vals), 1))
    return out


def _resolve_metric_mask(batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """
    Build the effective supervision mask used for derived epoch metrics.

    The metric mask mirrors training loss semantics:
    - `tooth_mask` says which teeth are present on the model input side
    - `target_tooth_mask` optionally says which teeth have valid GT supervision

    Args:
        batch: Mini-batch tensor mapping. Must contain `tooth_mask` and may
            contain `target_tooth_mask`.

    Returns:
        Boolean tensor `(B, T)` selecting teeth that should contribute to
        rotation/translation evaluation metrics.
    """
    mask = batch["tooth_mask"].bool()
    target_mask = batch.get("target_tooth_mask", None)
    if target_mask is not None:
        mask = mask & target_mask.bool()
    return mask


def _masked_mean_metric(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    Average per-tooth metric values over a boolean supervision mask.

    Args:
        values: Per-tooth metric tensor `(B, T)`.
        mask: Boolean mask `(B, T)` of valid teeth.

    Returns:
        Scalar tensor. If there are no valid teeth, returns `0.0`.
    """
    mask_f = mask.to(dtype=values.dtype)
    denom = torch.clamp(mask_f.sum(), min=1.0)
    return (values * mask_f).sum() / denom


def _compute_epoch_eval_metrics(
    batch: Mapping[str, torch.Tensor],
    pred_q: torch.Tensor,
    pred_t: torch.Tensor,
) -> Dict[str, float]:
    """
    Compute human-readable evaluation metrics for one batch.

    These metrics are not used for optimization. They are derived from the same
    predictions/targets already used by the loss and are logged for easier run
    comparison in physical units:
    - rotation error in degrees
    - center translation error in millimeters/world coordinates

    Args:
        batch: Mini-batch tensor mapping. Must contain `target_q`, `target_t`,
            `centers`, `normalization_scale_xyz`, `normalization_shift`,
            `tooth_mask`, and optionally `target_tooth_mask`.
        pred_q: Predicted quaternions `(B, T, 4)`.
        pred_t: Predicted center deltas `(B, T, 3)` in normalized space.

    Returns:
        Dictionary with scalar float metrics:
        - `rot_err_deg_mean`
        - `center_err_mm_mean`
    """
    mask = _resolve_metric_mask(batch)
    metrics: Dict[str, float] = {}

    pred_q_norm = torch.nn.functional.normalize(pred_q.detach(), dim=-1, eps=1e-8)
    target_q_norm = torch.nn.functional.normalize(
        batch["target_q"].detach(), dim=-1, eps=1e-8
    )
    dot = torch.sum(pred_q_norm * target_q_norm, dim=-1).abs().clamp(max=1.0)
    rot_err_deg = 2.0 * torch.acos(dot) * (180.0 / torch.pi)
    metrics["rot_err_deg_mean"] = float(
        _masked_mean_metric(rot_err_deg, mask).detach().cpu()
    )

    scale_xyz = batch.get("normalization_scale_xyz", None)
    shift_xyz = batch.get("normalization_shift", None)
    centers = batch.get("centers", None)
    target_t = batch.get("target_t", None)
    if (
        scale_xyz is not None
        and shift_xyz is not None
        and centers is not None
        and target_t is not None
    ):
        scale = scale_xyz.detach().view(-1, 1, 3)
        shift = shift_xyz.detach().view(-1, 1, 3)
        centers_norm = centers.detach()
        pred_center_world = (centers_norm + pred_t.detach()) * scale + shift
        target_center_world = (centers_norm + target_t.detach()) * scale + shift
        center_err_mm = torch.linalg.vector_norm(
            pred_center_world - target_center_world, dim=-1
        )
        metrics["center_err_mm_mean"] = float(
            _masked_mean_metric(center_err_mm, mask).detach().cpu()
        )

    return metrics


def _build_optimizer(
    model: nn.Module, train_cfg: TrainingConfig
) -> torch.optim.Optimizer:
    """
    Build optimizer instance from training config.

    Supported optimizers:
    - `adamw`
    - `adam`
    - `sgd`

    Args:
        model: Model whose parameters will be optimized.
        train_cfg: Training configuration with optimizer hyperparameters.

    Returns:
        Constructed `torch.optim.Optimizer`.

    Raises:
        ValueError: If optimizer name/hyperparameters are invalid.
    """
    name = str(train_cfg.optimizer_name).strip().lower()
    lr = float(train_cfg.learning_rate)
    weight_decay = float(train_cfg.weight_decay)
    if lr <= 0.0:
        raise ValueError(f"learning_rate must be > 0, got {lr}")
    if weight_decay < 0.0:
        raise ValueError(f"weight_decay must be >= 0, got {weight_decay}")

    momentum = float(train_cfg.optimizer_momentum)
    if momentum < 0.0:
        raise ValueError(f"optimizer_momentum must be >= 0, got {momentum}")
    nesterov = bool(train_cfg.optimizer_nesterov)

    params = model.parameters()
    if name == "adamw":
        return torch.optim.AdamW(
            params=params,
            lr=lr,
            weight_decay=weight_decay,
        )
    if name == "adam":
        return torch.optim.Adam(
            params=params,
            lr=lr,
            weight_decay=weight_decay,
        )
    if name == "sgd":
        if nesterov and momentum <= 0.0:
            raise ValueError(
                "optimizer_nesterov requires optimizer_momentum > 0 for SGD"
            )
        return torch.optim.SGD(
            params=params,
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            nesterov=nesterov,
        )
    raise ValueError(f"Unknown optimizer_name: {name}. Supported: adamw|adam|sgd")


def _build_scheduler(
    optimizer: torch.optim.Optimizer, train_cfg: TrainingConfig
) -> Optional[Any]:
    """
    Build optional LR scheduler from training config.

    Supported schedulers:
    - `none`: disabled
    - `plateau`: ReduceLROnPlateau on validation total loss
    - `cosine`: CosineAnnealingLR stepped every epoch
    - `step`: StepLR stepped every epoch
    """
    name = str(train_cfg.scheduler_name).strip().lower()
    if name == "none":
        return None

    if name == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer=optimizer,
            mode="min",
            factor=float(train_cfg.scheduler_factor),
            patience=int(train_cfg.scheduler_patience),
            min_lr=float(train_cfg.scheduler_min_lr),
        )

    if name == "cosine":
        t_max = (
            int(train_cfg.scheduler_t_max)
            if train_cfg.scheduler_t_max is not None
            else int(train_cfg.epochs)
        )
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer=optimizer,
            T_max=t_max,
            eta_min=float(train_cfg.scheduler_min_lr),
        )

    if name == "step":
        return torch.optim.lr_scheduler.StepLR(
            optimizer=optimizer,
            step_size=int(train_cfg.scheduler_step_size),
            gamma=float(train_cfg.scheduler_gamma),
        )

    raise ValueError(
        f"Unknown training.scheduler_name: {name}. Supported: none|plateau|cosine|step"
    )


def train_one_epoch(
    model: nn.Module,
    dataloader: Iterable[Mapping[str, torch.Tensor]],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    loss_kwargs: Mapping[str, Any],
    scaler: Optional[torch.cuda.amp.GradScaler] = None,
    use_amp: bool = False,
    grad_clip_norm: Optional[float] = None,
    log_every_n_steps: int = 10,
    use_aug_jitter: bool = False,
    aug_jitter_sigma: float = 0.0025,
    aug_jitter_clip: float = 0.06,
    aug_jitter_p_apply: float = 0.8,
    use_center_jitter: bool = False,
    center_jitter_sigma_mm: float = 0.25,
    center_jitter_clip_mm: float = 0.75,
    center_jitter_p_apply: float = 0.5,
) -> Dict[str, float]:
    """
    Execute one full training epoch (forward, backward, optimizer step).

    Args:
        model: Trainable model.
        dataloader: Iterable over batch dictionaries.
        optimizer: Torch optimizer.
        device: Target training device.
        loss_kwargs: Arguments for `combined_qt_loss`.
        scaler: Optional gradient scaler for AMP.
        use_amp: Enable autocast for CUDA.
        grad_clip_norm: Optional max grad norm clipping.
        log_every_n_steps: Progress print frequency in optimizer steps.
            Set `<=0` to disable per-step prints.
        use_aug_jitter: Enable train-only point jitter on `sampled_centered_pcds`.
        aug_jitter_sigma: Point-jitter Gaussian std in normalized units.
        aug_jitter_clip: Point-jitter clamp per coordinate in normalized units.
        aug_jitter_p_apply: Per-sample probability for point jitter.
        use_center_jitter: Enable train-only center jitter (mm-first).
        center_jitter_sigma_mm: Center-jitter Gaussian std in mm.
        center_jitter_clip_mm: Center-jitter clamp per coordinate in mm.
        center_jitter_p_apply: Per-sample probability for center jitter.

    Returns:
        Mean epoch metrics as plain floats.
        Base keys: `loss_total`, `loss_rot`, `loss_trans`.
        Additional human-readable diagnostics:
        - `rot_err_deg_mean`
        - `center_err_mm_mean`
        Optional keys (`loss_collision`, `loss_pointwise`) are present only
        when the corresponding branches were computed.

    Notes:
        - AMP is used only on CUDA (`use_amp and device.type == "cuda"`).
        - Gradient clipping is applied after unscale when AMP is active.
    """
    model.train()
    step_metrics: list[Dict[str, float]] = []

    for step, batch in enumerate(dataloader, start=1):
        batch = _to_device(batch, device)
        _apply_center_jitter(
            batch=batch,
            use_center_jitter=use_center_jitter,
            sigma_mm=center_jitter_sigma_mm,
            clip_mm=center_jitter_clip_mm,
            p_apply=center_jitter_p_apply,
        )
        _apply_aug_jitter(
            batch=batch,
            use_aug_jitter=use_aug_jitter,
            sigma=aug_jitter_sigma,
            clip=aug_jitter_clip,
            p_apply=aug_jitter_p_apply,
        )
        optimizer.zero_grad(set_to_none=True)

        # AMP (Automatic Mixed Precision) is enabled only on CUDA.
        # In AMP mode, many ops run in float16/bfloat16 for speed/memory,
        # while numerically sensitive ops stay in float32 automatically.
        use_cuda_amp = use_amp and device.type == "cuda"
        if use_cuda_amp:
            try:
                # Newer API (PyTorch 2.x): device-specific autocast context.
                autocast_ctx = torch.amp.autocast(device_type="cuda", enabled=True)
            except Exception:
                # Fallback for older torch versions.
                autocast_ctx = torch.cuda.amp.autocast(enabled=True)
        else:
            # No-op context: keeps one unified "with autocast_ctx:" code path
            # even when AMP is disabled (pure float32 execution).
            autocast_ctx = nullcontext()

        with autocast_ctx:
            loss_dict = compute_loss_dict(model, batch, loss_kwargs)
            loss = loss_dict["loss_total"]

        if scaler is not None and use_cuda_amp:
            # AMP path:
            # 1) scale(loss) prevents gradient underflow in float16
            # 2) backward on scaled loss accumulates scaled gradients
            scaler.scale(loss).backward()
            if grad_clip_norm is not None:
                # Grad clipping must be applied to real (unscaled) gradients.
                # unscale_ converts grads in optimizer params back to true scale.
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=grad_clip_norm
                )
            # step/update are GradScaler-aware equivalents of optimizer.step().
            # If inf/NaN grads are detected, scaler can skip step and reduce scale.
            scaler.step(optimizer)
            scaler.update()
        else:
            # Standard float32 path (no AMP/GradScaler).
            loss.backward()
            if grad_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=grad_clip_norm
                )
            optimizer.step()

        metric = {
            "loss_total": float(loss_dict["loss_total"].detach().cpu()),
            "loss_rot": float(loss_dict["loss_rot"].detach().cpu()),
            "loss_trans": float(loss_dict["loss_trans"].detach().cpu()),
        }
        metric.update(
            _compute_epoch_eval_metrics(
                batch=batch,
                pred_q=loss_dict["pred_q"],
                pred_t=loss_dict["pred_t"],
            )
        )
        if "loss_collision" in loss_dict:
            metric["loss_collision"] = float(loss_dict["loss_collision"].detach().cpu())
        if "loss_pointwise" in loss_dict:
            metric["loss_pointwise"] = float(loss_dict["loss_pointwise"].detach().cpu())
        step_metrics.append(metric)

        if log_every_n_steps > 0 and (step % log_every_n_steps == 0):
            msg = (
                f"[train] step={step} "
                f"loss={metric['loss_total']:.6f} "
                f"rot={metric['loss_rot']:.6f} "
                f"trans={metric['loss_trans']:.6f}"
            )
            if "loss_collision" in metric:
                msg += f" col={metric['loss_collision']:.6f}"
            if "loss_pointwise" in metric:
                msg += f" pw={metric['loss_pointwise']:.6f}"
            print(msg)

    return _aggregate_metrics(step_metrics)


def _resolve_pointwise_weight(
    epoch: int,
    warmup_start: int,
    warmup_epochs: int,
    target_weight: Optional[float],
) -> float:
    """
    Resolve effective pointwise-loss weight for the current epoch.

    Behavior:
    - Before `warmup_start`: weight is 0.
    - From `warmup_start`: linearly ramps to target across `warmup_epochs`.
    - After warmup: stays at target.
    - If `warmup_epochs <= 0`, target is applied immediately at `warmup_start`.

    Args:
        epoch: 1-based epoch index.
        warmup_start: First epoch when pointwise can become non-zero.
        warmup_epochs: Number of ramp epochs.
        target_weight: Optional explicit final pointwise weight.
            If `None`, pointwise loss is disabled.

    Returns:
        Effective `w_pointwise` for this epoch.

    Notes:
        Output is always non-negative and clamped by linear ramp progress.
    """
    start = max(1, int(warmup_start))
    ramp_epochs = max(0, int(warmup_epochs))
    target = 0.0 if target_weight is None else float(target_weight)

    if target <= 0.0:
        return 0.0
    if epoch < start:
        return 0.0
    if ramp_epochs <= 0:
        # `warmup_epochs <= 0` means "no warmup":
        # enable full target weight immediately at `warmup_start`.
        # Also acts as a safe fallback for invalid negative config values.
        return target

    progress = (epoch - start + 1) / float(ramp_epochs)
    progress = max(0.0, min(1.0, progress))
    return target * progress


@torch.no_grad()
def validate_one_epoch(
    model: nn.Module,
    dataloader: Iterable[Mapping[str, torch.Tensor]],
    device: torch.device,
    loss_kwargs: Mapping[str, Any],
) -> Dict[str, float]:
    """
    Run one full validation epoch without gradient updates.

    Args:
        model: Model to evaluate (`model.eval()` is applied internally).
        dataloader: Iterable over batch dictionaries.
        device: Target device.
        loss_kwargs: Arguments for `combined_qt_loss`.

    Returns:
        Mean validation metrics as floats.
        Base keys: `loss_total`, `loss_rot`, `loss_trans`.
        Additional human-readable diagnostics:
        - `rot_err_deg_mean`
        - `center_err_mm_mean`
        Optional keys (`loss_collision`, `loss_pointwise`) are present only
        when the corresponding branches were computed.

    Notes:
        Decorated with `@torch.no_grad()` to avoid autograd graph creation.
    """
    model.eval()
    step_metrics: list[Dict[str, float]] = []

    for batch in dataloader:
        batch = _to_device(batch, device)
        loss_dict = compute_loss_dict(model, batch, loss_kwargs)
        metric = {
            "loss_total": float(loss_dict["loss_total"].detach().cpu()),
            "loss_rot": float(loss_dict["loss_rot"].detach().cpu()),
            "loss_trans": float(loss_dict["loss_trans"].detach().cpu()),
        }
        metric.update(
            _compute_epoch_eval_metrics(
                batch=batch,
                pred_q=loss_dict["pred_q"],
                pred_t=loss_dict["pred_t"],
            )
        )
        if "loss_collision" in loss_dict:
            metric["loss_collision"] = float(loss_dict["loss_collision"].detach().cpu())
        if "loss_pointwise" in loss_dict:
            metric["loss_pointwise"] = float(loss_dict["loss_pointwise"].detach().cpu())
        step_metrics.append(metric)

    return _aggregate_metrics(step_metrics)


def fit(
    model: nn.Module,
    train_loader: Iterable[Mapping[str, torch.Tensor]],
    val_loader: Optional[Iterable[Mapping[str, torch.Tensor]]],
    train_cfg: TrainingConfig,
    loss_kwargs: Mapping[str, Any],
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    config_snapshot: Optional[Mapping[str, Any]] = None,
    split_case_ids: Optional[Mapping[str, Iterable[str]]] = None,
) -> Dict[str, Any]:
    """
    End-to-end multi-epoch training driver with validation, scheduling and logging.

    Args:
        model: Model instance.
        train_loader: Train dataloader/iterable.
        val_loader: Optional validation dataloader/iterable.
        train_cfg: Training-loop config.
        loss_kwargs: Arguments for `combined_qt_loss`.
        optimizer: Optional externally constructed optimizer.
            If omitted, optimizer is auto-created from `train_cfg`
            (`optimizer_name`, lr, weight decay, and optimizer-specific params).
        scheduler: Optional scheduler. If provided:
            - `ReduceLROnPlateau`: stepped by validation loss
            - otherwise stepped once per epoch
        config_snapshot: Optional full startup config dictionary to persist in run logs.
        split_case_ids: Optional explicit split mapping with keys:
            - `train_case_ids`: iterable of case ids in train split
            - `val_case_ids`: iterable of case ids in validation split
            If provided, values are saved into dedicated `case_split.json`.

    Returns:
        Dictionary with:
        - `history`: epoch-wise metrics
        - `best_val_loss`
        - `best_val_epoch`: epoch where best validation was achieved
        - `best_checkpoint` (path or None)
        - `last_checkpoint` (path or None)
        - `stop_reason`: one of `completed|early_stopping|keyboard_interrupt|exception`
        - `stopped_epoch`: last fully completed epoch
        - `run_dir` (path to file logs)
        - `epoch_metrics_jsonl`
        - `epoch_metrics_csv`
        - `config_snapshot_json`
        - `summary_json`

    Training flow per epoch:
    1. Resolve effective pointwise-loss weight (warmup schedule).
    2. Train one epoch (`train_one_epoch`).
    3. Optionally validate (`validate_one_epoch`) by configured period.
    4. Step scheduler (plateau-aware handling).
    5. Save `last` and/or `best` checkpoints according to config.
    6. Log epoch metrics and runtime/system stats through `RunLogger`.

    Notes:
        - `history["val"]` keeps epoch alignment; when validation is skipped for
          an epoch and `val_loader` exists, an empty dict is appended.
        - `best_val_loss` remains `inf` if no validation was ever executed.
    """
    device = torch.device(train_cfg.device)
    model = model.to(device)
    logger = RunLogger(
        train_cfg=train_cfg,
        model=model,
        device=device,
        loss_kwargs=loss_kwargs,
        config_snapshot=config_snapshot,
    )
    if split_case_ids is not None:
        train_case_ids = [str(v) for v in split_case_ids.get("train_case_ids", [])]
        val_case_ids = [str(v) for v in split_case_ids.get("val_case_ids", [])]
        logger.write_case_split(
            train_case_ids=train_case_ids,
            val_case_ids=val_case_ids,
            split_source=str(split_case_ids.get("split_source", "internal")),
            data_root=(
                str(split_case_ids.get("data_root"))
                if split_case_ids.get("data_root", None) is not None
                else None
            ),
            case_id_base=str(
                split_case_ids.get("case_id_base", "relative_to_data_root")
            ),
        )

    if optimizer is None:
        optimizer = _build_optimizer(model, train_cfg)
    if scheduler is None:
        scheduler = _build_scheduler(optimizer, train_cfg)
    if scheduler is None:
        print("[train] scheduler=none")
    else:
        print(f"[train] scheduler={scheduler.__class__.__name__}")

    # GradScaler is used together with CUDA AMP:
    # - scales loss before backward to reduce float16 gradient underflow risk
    # - dynamically adjusts scale when inf/NaN gradients are detected
    # - becomes effectively disabled when `enabled=False` (non-AMP path)
    use_cuda_amp = train_cfg.use_amp and device.type == "cuda"
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_cuda_amp)
    except Exception:
        scaler = torch.cuda.amp.GradScaler(enabled=use_cuda_amp)

    history: MutableMapping[str, list[Dict[str, float]]] = {"train": [], "val": []}
    best_val_loss = float("inf")
    best_val_epoch: Optional[int] = None
    best_ckpt_path: Optional[Path] = None
    last_ckpt_path: Optional[Path] = None
    use_pointwise = bool(loss_kwargs.get("use_pointwise", False))
    fit_t0 = time.perf_counter()
    epoch_wall_times_sec: list[float] = []
    early_stopping_wait = 0
    stop_reason = "completed"
    error_message: Optional[str] = None
    result: Optional[Dict[str, Any]] = None
    unexpected_exc: Optional[Exception] = None

    if train_cfg.early_stopping_patience < 1:
        raise ValueError(
            f"early_stopping_patience must be >= 1, got {train_cfg.early_stopping_patience}"
        )
    if use_pointwise and (
        train_cfg.pointwise_target_weight is None
        or float(train_cfg.pointwise_target_weight) <= 0.0
    ):
        raise ValueError(
            "loss.use_pointwise=true requires training.pointwise_target_weight > 0."
        )
    if (not use_pointwise) and (
        train_cfg.pointwise_target_weight is not None
        and float(train_cfg.pointwise_target_weight) > 0.0
    ):
        print(
            "[train] loss.use_pointwise=false -> ignoring training.pointwise_* settings "
            "(effective w_pointwise will stay 0)"
        )
    print(
        "[train] center_jitter: "
        f"enabled={bool(train_cfg.use_center_jitter)} "
        f"sigma_mm={float(train_cfg.center_jitter_sigma_mm):.4f} "
        f"clip_mm={float(train_cfg.center_jitter_clip_mm):.4f} "
        f"p_apply={float(train_cfg.center_jitter_p_apply):.3f} "
        "(delta-target correction: target_t <- target_t - eps_norm)"
    )

    try:
        for epoch in range(1, train_cfg.epochs + 1):
            epoch_loss_kwargs = dict(loss_kwargs)
            if use_pointwise:
                epoch_w_pointwise = _resolve_pointwise_weight(
                    epoch=epoch,
                    warmup_start=train_cfg.pointwise_warmup_start,
                    warmup_epochs=train_cfg.pointwise_warmup_epochs,
                    target_weight=train_cfg.pointwise_target_weight,
                )
            else:
                epoch_w_pointwise = 0.0
            epoch_loss_kwargs["w_pointwise"] = epoch_w_pointwise

            epoch_t0 = time.perf_counter()
            epoch_cpu_t0 = time.process_time()
            if device.type == "cuda" and torch.cuda.is_available():
                try:
                    torch.cuda.reset_peak_memory_stats(device)
                except Exception:
                    pass

            train_metrics = train_one_epoch(
                model=model,
                dataloader=train_loader,
                optimizer=optimizer,
                device=device,
                loss_kwargs=epoch_loss_kwargs,
                scaler=scaler,
                use_amp=train_cfg.use_amp,
                grad_clip_norm=train_cfg.grad_clip_norm,
                log_every_n_steps=train_cfg.log_every_n_steps,
                use_aug_jitter=train_cfg.use_aug_jitter,
                aug_jitter_sigma=train_cfg.aug_jitter_sigma,
                aug_jitter_clip=train_cfg.aug_jitter_clip,
                aug_jitter_p_apply=train_cfg.aug_jitter_p_apply,
                use_center_jitter=train_cfg.use_center_jitter,
                center_jitter_sigma_mm=train_cfg.center_jitter_sigma_mm,
                center_jitter_clip_mm=train_cfg.center_jitter_clip_mm,
                center_jitter_p_apply=train_cfg.center_jitter_p_apply,
            )
            train_metrics["w_pointwise_effective"] = float(epoch_w_pointwise)
            history["train"].append(train_metrics)

            train_msg = (
                f"[epoch {epoch:03d}] train "
                f"loss={train_metrics.get('loss_total', float('nan')):.6f} "
                f"rot={train_metrics.get('loss_rot', float('nan')):.6f} "
                f"trans={train_metrics.get('loss_trans', float('nan')):.6f}"
            )
            if "rot_err_deg_mean" in train_metrics:
                train_msg += f" rot_deg={train_metrics['rot_err_deg_mean']:.2f}"
            if "center_err_mm_mean" in train_metrics:
                train_msg += f" center_mm={train_metrics['center_err_mm_mean']:.3f}"
            if "loss_collision" in train_metrics:
                train_msg += f" col={train_metrics['loss_collision']:.6f}"
            if "loss_pointwise" in train_metrics:
                train_msg += f" pw={train_metrics['loss_pointwise']:.6f}"
            train_msg += f" w_pointwise={epoch_w_pointwise:.6f}"
            print(train_msg)

            val_metrics: Optional[Dict[str, float]] = None
            if (
                (val_loader is not None)
                and (train_cfg.validate_every_n_epochs > 0)
                and (epoch % train_cfg.validate_every_n_epochs == 0)
            ):
                val_metrics = validate_one_epoch(
                    model=model,
                    dataloader=val_loader,
                    device=device,
                    loss_kwargs=epoch_loss_kwargs,
                )
                val_metrics["w_pointwise_effective"] = float(epoch_w_pointwise)
                history["val"].append(val_metrics)
                val_msg = (
                    f"[epoch {epoch:03d}] valid "
                    f"loss={val_metrics.get('loss_total', float('nan')):.6f} "
                    f"rot={val_metrics.get('loss_rot', float('nan')):.6f} "
                    f"trans={val_metrics.get('loss_trans', float('nan')):.6f}"
                )
                if "rot_err_deg_mean" in val_metrics:
                    val_msg += f" rot_deg={val_metrics['rot_err_deg_mean']:.2f}"
                if "center_err_mm_mean" in val_metrics:
                    val_msg += f" center_mm={val_metrics['center_err_mm_mean']:.3f}"
                if "loss_collision" in val_metrics:
                    val_msg += f" col={val_metrics['loss_collision']:.6f}"
                if "loss_pointwise" in val_metrics:
                    val_msg += f" pw={val_metrics['loss_pointwise']:.6f}"
                print(val_msg)
            elif val_loader is not None:
                # Keep list lengths aligned with epochs.
                history["val"].append({})

            if scheduler is not None:
                if val_metrics is not None and hasattr(scheduler, "step"):
                    if scheduler.__class__.__name__.lower().startswith(
                        "reducelronplateau"
                    ):
                        scheduler.step(val_metrics["loss_total"])
                    else:
                        scheduler.step()
                elif hasattr(scheduler, "step"):
                    scheduler.step()

            if train_cfg.save_last:
                last_ckpt_path = logger.save_checkpoint(
                    name="last",
                    model=model,
                    optimizer=optimizer,
                    epoch=epoch,
                    best_val_loss=best_val_loss,
                    history=history,
                )

            if val_metrics is not None:
                val_loss = val_metrics["loss_total"]
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_val_epoch = epoch
                    early_stopping_wait = 0
                    if train_cfg.save_best:
                        best_ckpt_path = logger.save_checkpoint(
                            name="best",
                            model=model,
                            optimizer=optimizer,
                            epoch=epoch,
                            best_val_loss=best_val_loss,
                            history=history,
                        )
                else:
                    early_stopping_wait += 1
                    if train_cfg.early_stopping_enabled:
                        print(
                            f"[train] no val_loss_total improvement for "
                            f"{early_stopping_wait}/{train_cfg.early_stopping_patience} validation checks"
                        )

            epoch_wall_time_sec = time.perf_counter() - epoch_t0
            epoch_wall_times_sec.append(epoch_wall_time_sec)
            epoch_cpu_time_sec = time.process_time() - epoch_cpu_t0
            system_metrics = _build_runtime_metrics(
                device, epoch_wall_time_sec, epoch_cpu_time_sec
            )
            system_metrics["w_pointwise_effective"] = float(epoch_w_pointwise)
            lr = (
                float(optimizer.param_groups[0]["lr"])
                if len(optimizer.param_groups) > 0
                else float("nan")
            )
            epoch_time_human = logger._format_duration_human(epoch_wall_time_sec)
            print(f"[epoch {epoch:03d}] time={epoch_time_human}")
            logger.log_epoch(
                epoch=epoch,
                train_metrics=train_metrics,
                val_metrics=val_metrics,
                learning_rate=lr,
                system_metrics=system_metrics,
            )

            if (
                train_cfg.early_stopping_enabled
                and val_metrics is not None
                and early_stopping_wait >= train_cfg.early_stopping_patience
            ):
                stop_reason = "early_stopping"
                print(
                    f"[train] early stopping triggered at epoch {epoch:03d}: "
                    f"no val_loss_total improvement for {early_stopping_wait} validation checks"
                )
                break
    except KeyboardInterrupt:
        stop_reason = "keyboard_interrupt"
        print(
            "[train] interrupted by user (KeyboardInterrupt). Writing partial summary..."
        )
    except Exception as exc:
        stop_reason = "exception"
        error_message = repr(exc)
        unexpected_exc = exc
        print(
            f"[train] exception occurred: {error_message}. Writing summary before re-raise..."
        )
    finally:
        total_training_time_sec = time.perf_counter() - fit_t0
        avg_epoch_time_sec = (
            float(sum(epoch_wall_times_sec) / len(epoch_wall_times_sec))
            if len(epoch_wall_times_sec) > 0
            else 0.0
        )
        total_training_time_human = logger._format_duration_human(
            total_training_time_sec
        )
        avg_epoch_time_human = logger._format_duration_human(avg_epoch_time_sec)
        stopped_epoch = len(history["train"])
        print(
            f"[train] total_time={total_training_time_human} avg_epoch_time={avg_epoch_time_human}"
        )

        logger.write_summary(
            best_val_loss=best_val_loss,
            best_val_epoch=best_val_epoch,
            best_checkpoint=best_ckpt_path,
            last_checkpoint=last_ckpt_path,
            history=history,
            start_at=logger.started_at,
            total_training_time_sec=total_training_time_sec,
            avg_epoch_time_sec=avg_epoch_time_sec,
            stop_reason=stop_reason,
            stopped_epoch=stopped_epoch,
            error_message=error_message,
        )
        result = logger.build_result(
            history=history,
            best_val_loss=best_val_loss,
            best_val_epoch=best_val_epoch,
            best_checkpoint=best_ckpt_path,
            last_checkpoint=last_ckpt_path,
            start_at=logger.started_at,
            total_training_time_sec=total_training_time_sec,
            avg_epoch_time_sec=avg_epoch_time_sec,
            stop_reason=stop_reason,
            stopped_epoch=stopped_epoch,
            error_message=error_message,
        )

    if unexpected_exc is not None:
        raise unexpected_exc
    if result is None:
        raise RuntimeError("Internal error: missing training result after fit().")
    return result

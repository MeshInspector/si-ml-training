from __future__ import annotations

from typing import Dict, Sequence

import torch
import torch.nn.functional as F


def _masked_mean(
    values: torch.Tensor, mask: torch.Tensor, weights: torch.Tensor | None = None
) -> torch.Tensor:
    """
    Compute scalar mean of `values` over valid mask positions.

    Args:
        values: Tensor broadcastable to mask shape, typically `(B, T)`.
        mask: Boolean or numeric mask with valid entries marked as 1/True.
        weights: Optional per-element positive weights, broadcastable to
            `values` shape.

    Returns:
        Scalar tensor with average over valid elements.
        If no valid elements exist, denominator is clamped to 1 to avoid NaN.

    Notes:
        This helper is used by all loss terms so missing teeth are handled
        consistently across rotation, translation and pointwise objectives.
    """
    mask_f = mask.to(dtype=values.dtype)
    if weights is not None:
        weights_f = torch.broadcast_to(weights.to(dtype=values.dtype), values.shape)
        mask_f = mask_f * weights_f
    denom = torch.clamp(mask_f.sum(), min=1.0)
    return (values * mask_f).sum() / denom


def _resolve_loss_mask(
    tooth_mask: torch.Tensor, target_tooth_mask: torch.Tensor | None
) -> torch.Tensor:
    """
    Build the final supervision mask used by all loss terms.

    Why this function exists:
    - `tooth_mask` describes teeth available on model input side.
    - `target_tooth_mask` describes teeth that have valid supervision in revision/target.
    - For training stability we supervise only teeth that are valid in BOTH masks.

    This enables the common case:
    - tooth exists in input cloud
    - but is missing in one revision target
    In that case the tooth can still be present in model context, but its loss is excluded.

    Args:
        tooth_mask: Input-side presence mask `(B, T)`.
        target_tooth_mask: Optional target-side supervision mask `(B, T)`.

    Returns:
        Boolean mask `(B, T)` used for loss averaging.
    """
    input_mask = tooth_mask.bool()
    if target_tooth_mask is None:
        return input_mask
    return input_mask & target_tooth_mask.bool()


def quaternion_geodesic_loss(
    pred_q: torch.Tensor,
    target_q: torch.Tensor,
    tooth_mask: torch.Tensor,
    tooth_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Geodesic quaternion loss with missing-tooth masking.

    Per-tooth loss is angular distance in radians:
    `angle = 2 * acos(|<q_pred, q_target>|)`.
    Args:
        pred_q: Predicted quaternions `(B, T, 4)`.
        target_q: Target quaternions `(B, T, 4)`.
        tooth_mask: Presence mask `(B, T)`.

    Returns:
        Masked mean geodesic loss (scalar).

    Notes:
        Absolute dot product is used because `q` and `-q` represent the same
        rotation and should therefore produce zero angular error.
    """
    pred_q = F.normalize(pred_q, dim=-1, eps=1e-8)
    target_q = F.normalize(target_q, dim=-1, eps=1e-8)
    dot = torch.sum(pred_q * target_q, dim=-1).abs().clamp(-1.0 + 1e-7, 1.0 - 1e-7)
    angle = 2.0 * torch.acos(dot)
    return _masked_mean(angle, tooth_mask, tooth_weights)


def quaternion_cosine_square_loss(
    pred_q: torch.Tensor,
    target_q: torch.Tensor,
    tooth_mask: torch.Tensor,
    tooth_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Cosine-square quaternion loss:
    `loss = 1 - <q_pred, q_tgt>^2`.

    Args:
        pred_q: Predicted quaternions `(B, T, 4)`.
        target_q: Target quaternions `(B, T, 4)`.
        tooth_mask: Presence mask `(B, T)`.

    Returns:
        Masked mean cosine-square loss (scalar).
    """
    pred_q = F.normalize(pred_q, dim=-1, eps=1e-8)
    target_q = F.normalize(target_q, dim=-1, eps=1e-8)
    dot = torch.sum(pred_q * target_q, dim=-1)
    per_tooth = 1.0 - dot**2
    return _masked_mean(per_tooth, tooth_mask, tooth_weights)


def translation_l1_loss(
    pred_t: torch.Tensor,
    target_t: torch.Tensor,
    tooth_mask: torch.Tensor,
    tooth_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    L1 translation loss per tooth with missing-tooth masking.

    Args:
        pred_t: Predicted center deltas `(B, T, 3)`.
        target_t: Target center deltas `(B, T, 3)`.
        tooth_mask: Presence mask `(B, T)`.

    Returns:
        Masked mean L1 loss over teeth (scalar).
    """
    per_tooth = torch.abs(pred_t - target_t).mean(dim=-1)
    return _masked_mean(per_tooth, tooth_mask, tooth_weights)


def translation_l2_loss(
    pred_t: torch.Tensor,
    target_t: torch.Tensor,
    tooth_mask: torch.Tensor,
    tooth_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    L2 translation loss per tooth with missing-tooth masking.

    Args:
        pred_t: Predicted center deltas `(B, T, 3)`.
        target_t: Target center deltas `(B, T, 3)`.
        tooth_mask: Presence mask `(B, T)`.

    Returns:
        Masked mean Euclidean translation loss over teeth (scalar).

    Notes:
        This is Euclidean norm per tooth, not squared L2.
    """
    per_tooth = torch.sqrt(torch.sum((pred_t - target_t) ** 2, dim=-1) + 1e-8)
    return _masked_mean(per_tooth, tooth_mask, tooth_weights)


def _resolve_social_six_weights(
    tooth_mask: torch.Tensor,
    tooth_label_ids: torch.Tensor | None = None,
    social_six_mul: float = 3.0,
    social_six_tooth_ids_upper: Sequence[int] = (6, 7, 8, 9, 10, 11),
    social_six_tooth_ids_lower: Sequence[int] = (22, 23, 24, 25, 26, 27),
    social_six_fallback_to_slots_if_no_labels: bool = True,
) -> torch.Tensor | None:
    """
    Build per-tooth social-six weights tensor `(B, T)`.

    Preferred mode:
    - map by `tooth_label_ids` (anatomical ids).
    Fallback mode:
    - fixed slot ranges `[5:11]` and `[21:27]` (0-based), matching Zadora.
    """
    if float(social_six_mul) <= 1.0:
        return None

    bsz, num_teeth = tooth_mask.shape
    device = tooth_mask.device
    weights = tooth_mask.new_ones((bsz, num_teeth), dtype=torch.float32)
    social_mask = tooth_mask.new_zeros((bsz, num_teeth), dtype=torch.bool)

    used_label_ids = False
    if tooth_label_ids is not None and torch.is_tensor(tooth_label_ids):
        if tooth_label_ids.ndim == 2 and tooth_label_ids.shape == tooth_mask.shape:
            all_ids = list(social_six_tooth_ids_upper) + list(
                social_six_tooth_ids_lower
            )
            if len(all_ids) > 0:
                labels = tooth_label_ids.to(device=device)
                id_tensor = torch.as_tensor(all_ids, dtype=labels.dtype, device=device)
                social_mask = torch.isin(labels, id_tensor)
                used_label_ids = True

    if (not used_label_ids) and bool(social_six_fallback_to_slots_if_no_labels):
        if num_teeth > 5:
            social_mask[:, 5 : min(11, num_teeth)] = True
        if num_teeth > 21:
            social_mask[:, 21 : min(27, num_teeth)] = True

    if not bool(social_mask.any()):
        return None
    weights[social_mask] = float(social_six_mul)
    return weights


def pointwise_mse_loss(
    pred_points: torch.Tensor, target_points: torch.Tensor, tooth_mask: torch.Tensor
) -> torch.Tensor:
    """
    Point-wise MSE loss for per-tooth clouds.

    Args:
        pred_points: Predicted tooth clouds `(B, T, P, 3)`.
        target_points: Target tooth clouds `(B, T, P, 3)`.
        tooth_mask: Presence mask `(B, T)`.

    Returns:
        Masked mean pointwise MSE over teeth (scalar).

    Notes:
        Points are compared index-wise, so this term is meaningful only when
        source/target clouds share the same point ordering or are synthesized
        from the same input cloud via rigid transforms.
    """
    per_tooth = torch.mean((pred_points - target_points) ** 2, dim=(2, 3))  # (B, T)
    return _masked_mean(per_tooth, tooth_mask)


def _nearest_neighbor_dist(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """
    Compute one-way nearest-neighbor distances from `a` to `b`.

    Args:
        a: Source point clouds `(B, P, 3)`.
        b: Target point clouds `(B, P, 3)`.
    Returns:
        Distances tensor `(B, P)` where each source point has distance
        to its nearest target point.

    Notes:
        This is a one-way nearest-neighbor distance used by the collision term.
        The collision penalty makes it symmetric by evaluating `a -> b` and
        `b -> a` and averaging the results.
    """
    d = torch.cdist(a, b, p=2)  # (B, P, P)
    return d.min(dim=-1).values


def collision_loss(
    pred_points: torch.Tensor,
    tooth_mask: torch.Tensor,
    margin: float = 0.2,
    max_points_per_tooth: int = 256,
) -> torch.Tensor:
    """
    Intra-arch collision penalty based on nearest-neighbor point distances.

    Assumed tooth slots:
    - 0..15   : upper arch
    - 16..31  : lower arch

    Args:
        pred_points: Predicted final tooth clouds `(B, T, P, 3)`.
        tooth_mask: Tooth presence mask `(B, T)`.
        margin: Safety distance threshold; values below margin are penalized.
        max_points_per_tooth: Optional point cap for faster pairwise distances.

    Returns:
        Scalar collision penalty averaged over valid neighboring tooth pairs.

    Notes:
        The current implementation assumes fixed slot ordering:
        - upper arch slots first
        - lower arch slots second
        and penalizes only adjacent pairs inside each arch.
    """
    bsz, num_teeth, n_points, _ = pred_points.shape
    if num_teeth < 2:
        return pred_points.new_tensor(0.0)

    if (
        max_points_per_tooth is not None
        and max_points_per_tooth > 0
        and n_points > max_points_per_tooth
    ):
        idx = torch.randperm(n_points, device=pred_points.device)[:max_points_per_tooth]
        pts = pred_points[:, :, idx, :]
    else:
        pts = pred_points

    def _arch_loss(start: int, end: int) -> tuple[torch.Tensor, torch.Tensor]:
        arch = pts[:, start:end, :, :]  # (B, A, P, 3)
        arch_mask = tooth_mask[:, start:end]  # (B, A)

        total = pts.new_tensor(0.0)
        pair_count = pts.new_tensor(0.0)

        # Neighbor pairs only: i, i+1 in each arch.
        for i in range((end - start) - 1):
            valid_pair = arch_mask[:, i] & arch_mask[:, i + 1]  # (B,)
            if not valid_pair.any():
                continue

            a = arch[:, i, :, :]  # (B, P, 3)
            c = arch[:, i + 1, :, :]  # (B, P, 3)

            # Symmetric nearest-neighbor distance.
            d_ab = _nearest_neighbor_dist(a, c)
            d_ba = _nearest_neighbor_dist(c, a)
            d_sym = 0.5 * (d_ab + d_ba)  # (B, P)

            pen = F.relu(margin - d_sym) ** 2  # (B, P)
            per_batch = pen.mean(dim=1)  # (B,)
            total = total + per_batch[valid_pair].sum()
            pair_count = pair_count + valid_pair.float().sum()

        return total, pair_count

    upper_total, upper_pairs = _arch_loss(0, min(16, num_teeth))
    lower_total, lower_pairs = _arch_loss(16, min(32, num_teeth))

    total = upper_total + lower_total
    denom = torch.clamp(upper_pairs + lower_pairs, min=1.0)
    return total / denom


def combined_qt_loss(
    pred_q: torch.Tensor,
    pred_t: torch.Tensor,
    target_q: torch.Tensor,
    target_t: torch.Tensor,
    tooth_mask: torch.Tensor,
    target_tooth_mask: torch.Tensor | None = None,
    w_rot: float = 0.5,
    w_trans: float = 0.5,
    w_collision: float = 0.0,
    w_pointwise: float = 0.0,
    trans_mode: str = "l2",
    rot_mode: str = "geodesic",
    pred_points: torch.Tensor | None = None,
    target_points: torch.Tensor | None = None,
    collision_margin: float = 0.2,
    collision_max_points_per_tooth: int = 256,
    tooth_weights_rot: torch.Tensor | None = None,
    tooth_weights_trans: torch.Tensor | None = None,
    use_social_six_weighting: bool = False,
    social_six_mul: float = 3.0,
    social_six_apply_to_rot: bool = True,
    social_six_apply_to_trans: bool = True,
    social_six_tooth_ids_upper: Sequence[int] = (6, 7, 8, 9, 10, 11),
    social_six_tooth_ids_lower: Sequence[int] = (22, 23, 24, 25, 26, 27),
    social_six_fallback_to_slots_if_no_labels: bool = True,
    tooth_label_ids: torch.Tensor | None = None,
) -> Dict[str, torch.Tensor]:
    """
    Compute combined masked objective:
    `w_rot * rot + w_trans * trans + w_collision * collision + w_pointwise * pointwise`.

    Args:
        pred_q: Predicted quaternions `(B, T, 4)`.
        pred_t: Predicted center deltas `(B, T, 3)`.
        target_q: Target quaternions `(B, T, 4)`.
        target_t: Target center deltas `(B, T, 3)`.
        tooth_mask: Input-side presence mask `(B, T)`.
        target_tooth_mask: Optional target-side supervision mask `(B, T)`.
            When provided, effective loss mask is:
            `effective_mask = tooth_mask & target_tooth_mask`.
            This is used to ignore teeth that are missing in revision targets.
        w_rot: Weight for rotation loss.
        w_trans: Weight for translation loss.
        w_collision: Weight for collision loss.
        w_pointwise: Weight for pointwise loss.
        trans_mode: Translation metric, one of `{"l1", "l2"}`.
        rot_mode: Rotation metric, one of `{"geodesic", "cosine_square"}`.
        pred_points: Optional predicted point clouds `(B, T, P, 3)`.
        target_points: Optional target point clouds `(B, T, P, 3)`.
        collision_margin: Margin for collision penalty.
        collision_max_points_per_tooth: Point cap for collision computation.

    Returns:
        Dictionary of scalar tensors.

        Always present:
        - `loss_total`
        - `loss_rot`
        - `loss_trans`

        Present only when corresponding branch is actually computed:
        - `loss_collision` (requires `w_collision > 0` and `pred_points`)
        - `loss_pointwise` (requires `w_pointwise > 0` and both
          `pred_points` and `target_points`)

    Raises:
        ValueError: If `rot_mode` or `trans_mode` has unsupported value.

    Notes:
        Missing optional branches still contribute zero to `loss_total`, but
        their keys are omitted from the returned dictionary.
    """
    # Important behavior for incomplete revision targets:
    # - Keep model input mask as-is for forward pass context.
    # - Use stricter effective mask for supervision only.
    # This prevents penalizing teeth that exist on input but are absent in target revision.
    effective_mask = _resolve_loss_mask(
        tooth_mask=tooth_mask, target_tooth_mask=target_tooth_mask
    )

    rot_weights = tooth_weights_rot
    trans_weights = tooth_weights_trans
    if bool(use_social_six_weighting) and float(social_six_mul) > 1.0:
        social_weights = _resolve_social_six_weights(
            tooth_mask=effective_mask,
            tooth_label_ids=tooth_label_ids,
            social_six_mul=float(social_six_mul),
            social_six_tooth_ids_upper=social_six_tooth_ids_upper,
            social_six_tooth_ids_lower=social_six_tooth_ids_lower,
            social_six_fallback_to_slots_if_no_labels=bool(
                social_six_fallback_to_slots_if_no_labels
            ),
        )
        if social_weights is not None:
            if bool(social_six_apply_to_rot):
                rot_weights = (
                    social_weights
                    if rot_weights is None
                    else torch.broadcast_to(rot_weights, social_weights.shape)
                    * social_weights
                )
            if bool(social_six_apply_to_trans):
                trans_weights = (
                    social_weights
                    if trans_weights is None
                    else torch.broadcast_to(trans_weights, social_weights.shape)
                    * social_weights
                )

    if rot_mode == "geodesic":
        rot = quaternion_geodesic_loss(
            pred_q, target_q, effective_mask, tooth_weights=rot_weights
        )
    elif rot_mode == "cosine_square":
        rot = quaternion_cosine_square_loss(
            pred_q, target_q, effective_mask, tooth_weights=rot_weights
        )
    else:
        raise ValueError(f"Unknown rot_mode: {rot_mode}")

    if trans_mode == "l1":
        trans = translation_l1_loss(
            pred_t, target_t, effective_mask, tooth_weights=trans_weights
        )
    elif trans_mode == "l2":
        trans = translation_l2_loss(
            pred_t, target_t, effective_mask, tooth_weights=trans_weights
        )
    else:
        raise ValueError(f"Unknown trans_mode: {trans_mode}")

    out: Dict[str, torch.Tensor] = {
        "loss_rot": rot,
        "loss_trans": trans,
    }

    pw = rot.new_tensor(0.0)
    if (
        (float(w_pointwise) > 0.0)
        and (pred_points is not None)
        and (target_points is not None)
    ):
        pw = pointwise_mse_loss(pred_points, target_points, effective_mask)
        out["loss_pointwise"] = pw

    col = rot.new_tensor(0.0)
    if (float(w_collision) > 0.0) and (pred_points is not None):
        col = collision_loss(
            pred_points=pred_points,
            tooth_mask=effective_mask,
            margin=collision_margin,
            max_points_per_tooth=collision_max_points_per_tooth,
        )
        out["loss_collision"] = col

    total = w_rot * rot + w_trans * trans + w_collision * col + w_pointwise * pw
    out["loss_total"] = total
    return out

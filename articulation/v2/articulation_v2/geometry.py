from __future__ import annotations

import torch
import torch.nn.functional as F

EPS = 1e-8
COLLINEAR_SIN_EPS = 32 * torch.finfo(torch.float32).eps


def normalize_quaternion(q, canonical=False):
    q = q.float()
    n = torch.linalg.vector_norm(q, dim=-1, keepdim=True)
    invalid = n.squeeze(-1) < EPS
    identity = torch.zeros_like(q)
    identity[..., 0] = 1
    q = torch.where(invalid[..., None], identity, q / n.clamp_min(EPS))
    if canonical:
        q = torch.where(q[..., :1] < 0, -q, q)
    return q, invalid


def quaternion_to_matrix(q):
    q, _ = normalize_quaternion(q)
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
        2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
        2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y),
    ], -1).reshape(*q.shape[:-1], 3, 3)


def rotation_6d_to_matrix(a):
    a = a.float()
    finite = torch.isfinite(a).all(dim=-1)
    a = torch.where(finite[..., None], a, torch.zeros_like(a))
    a1, a2 = a[..., :3], a[..., 3:]

    def unit(v):
        # Scale before taking a norm: large finite outputs must not overflow.
        scale = v.abs().amax(dim=-1, keepdim=True).clamp_min(EPS)
        scaled = v / scale
        length = torch.linalg.vector_norm(scaled, dim=-1, keepdim=True)
        return scaled / length.clamp_min(EPS), scale * length < EPS

    b1, small1 = unit(a1)
    direction2, small2 = unit(a2)
    e1 = torch.zeros_like(a1)
    e1[..., 0] = 1
    b1 = torch.where(small1, e1, b1)
    normal = torch.linalg.cross(b1, direction2)
    sine = torch.linalg.vector_norm(normal, dim=-1, keepdim=True)
    collinear = sine <= COLLINEAR_SIN_EPS
    # Relative angle test, not an absolute Gram-Schmidt residual threshold.
    # The least-aligned coordinate axis gives a well-conditioned fallback.
    axis = F.one_hot(b1.abs().argmin(-1), 3).float()
    fallback = torch.linalg.cross(b1, axis)
    b3 = F.normalize(torch.where(collinear | small2, fallback, normal), dim=-1, eps=EPS)
    # Cross products re-orthogonalize even just outside the fallback threshold.
    b2 = F.normalize(torch.linalg.cross(b3, b1), dim=-1, eps=EPS)
    b3 = F.normalize(torch.linalg.cross(b1, b2), dim=-1, eps=EPS)
    invalid = ~finite | (small1 | small2 | collinear).squeeze(-1)
    return torch.stack([b1, b2, b3], -1), invalid


def matrix_to_quaternion(m):
    """Stable largest-component conversion, including rotations near pi."""
    m = m.float()
    a, b, c = m[..., 0, 0], m[..., 1, 1], m[..., 2, 2]
    magnitudes = torch.stack([1+a+b+c, 1+a-b-c, 1-a+b-c, 1-a-b+c], -1).clamp_min(0).sqrt()
    candidates = torch.stack([
        torch.stack([magnitudes[..., 0]**2, m[..., 2, 1]-m[..., 1, 2], m[..., 0, 2]-m[..., 2, 0], m[..., 1, 0]-m[..., 0, 1]], -1),
        torch.stack([m[..., 2, 1]-m[..., 1, 2], magnitudes[..., 1]**2, m[..., 1, 0]+m[..., 0, 1], m[..., 0, 2]+m[..., 2, 0]], -1),
        torch.stack([m[..., 0, 2]-m[..., 2, 0], m[..., 1, 0]+m[..., 0, 1], magnitudes[..., 2]**2, m[..., 2, 1]+m[..., 1, 2]], -1),
        torch.stack([m[..., 1, 0]-m[..., 0, 1], m[..., 2, 0]+m[..., 0, 2], m[..., 2, 1]+m[..., 1, 2], magnitudes[..., 3]**2], -1),
    ], -2) / (2*magnitudes[..., :, None].clamp_min(.1))
    idx = magnitudes.argmax(-1)
    q = candidates.gather(-2, idx[..., None, None].expand(*idx.shape, 1, 4)).squeeze(-2)
    return normalize_quaternion(q, canonical=True)[0]


def angular_error_deg(q, target):
    # Double precision avoids a ~0.04 degree floor for tiny float32 rotations.
    q = F.normalize(q.double(), dim=-1)
    target = F.normalize(target.double(), dim=-1)
    dot = (q*target).sum(-1).abs().clamp(0, 1)
    return torch.rad2deg(2*torch.acos(dot)).float()


def transform_points(points, rotation, translation):
    return points.float() @ rotation.float().transpose(-1, -2) + translation.float().unsqueeze(-2)


def point_errors(prediction, batch):
    gt_rotation = quaternion_to_matrix(batch['quaternion'])
    return torch.linalg.vector_norm(
        transform_points(batch['points'], prediction['rotation'], prediction['translation'])
        - transform_points(batch['points'], gt_rotation, batch['translation']), dim=-1)


def sample_lower_gap(points, lower_depth, lower_mask, projection):
    """Sample signed vertical gap to the visible lower height field."""
    b, _, h, w = lower_depth.shape
    mm = projection[:, 0, None]
    ox, oy = projection[:, 1, None], projection[:, 2, None]
    u = 2 * (points[..., 0] + ox) / (w * mm) - 1
    v = 1 - 2 * (points[..., 1] + oy) / (h * mm)
    # With align_corners=False these are the centers of the outermost pixels.
    inside = (u >= -1 + 1 / w) & (u <= 1 - 1 / w) & (v >= -1 + 1 / h) & (v <= 1 - 1 / h)
    grid = torch.stack((u, v), -1).unsqueeze(2)
    sampled_z = F.grid_sample(lower_depth.float(), grid, mode='bilinear', padding_mode='zeros', align_corners=False)[:, 0, :, 0]
    sampled_mask = F.grid_sample(lower_mask.float(), grid, mode='bilinear', padding_mode='zeros', align_corners=False)[:, 0, :, 0]
    valid = inside & (sampled_mask >= 1 - 1e-6)
    return sampled_z - points[..., 2], valid


def lower_supervision(batch):
    """Return the pre-input-dropout lower surface used by all geometry losses."""
    return (
        batch.get('supervision_lower_depth_local', batch['lower_depth_local']),
        batch.get('supervision_lower_mask', batch['lower_mask']),
    )


def _unit_huber(value):
    absolute = value.abs()
    return torch.where(absolute <= 1, .5 * value.square(), absolute - .5)


def losses(prediction, batch, cfg):
    with torch.autocast(device_type=prediction['rotation'].device.type, enabled=False):
        errors = point_errors(prediction, batch)
        mask = batch['point_mask'].float()
        u = errors / cfg.geometry_huber_delta_mm
        huber = _unit_huber(u)
        need_gap = cfg.geometry_contact_weighting.enabled or cfg.signed_gap.enabled or cfg.penetration.enabled
        gap_gt = gap_pred = valid_gt = valid_pred = None
        if need_gap:
            lower_depth, lower_mask = lower_supervision(batch)
            gt_rotation = quaternion_to_matrix(batch['quaternion'])
            points_gt = transform_points(batch['points'], gt_rotation, batch['translation'])
            points_pred = transform_points(batch['points'], prediction['rotation'], prediction['translation'])
            with torch.no_grad():
                gap_gt, valid_gt = sample_lower_gap(points_gt.detach(), lower_depth, lower_mask, batch['projection'])
            gap_pred, valid_pred = sample_lower_gap(points_pred, lower_depth, lower_mask, batch['projection'])
            valid_gt = valid_gt & batch['point_mask']
            valid_pred = valid_pred & batch['point_mask']
        weights = mask
        if cfg.geometry_contact_weighting.enabled:
            wc = 1 + cfg.geometry_contact_weighting.alpha * torch.exp(-gap_gt.square() / (2 * cfg.geometry_contact_weighting.sigma_mm ** 2))
            weights = mask * torch.where(valid_gt, wc, torch.ones_like(wc))
        geometry = ((huber * weights).sum(-1) / weights.sum(-1).clamp_min(1)).mean()
        gt_rotation = quaternion_to_matrix(batch['quaternion'])
        rotation = ((prediction['rotation'].float()-gt_rotation).square().sum((-2, -1))/8).mean()
        scale = cfg.translation_normalization_mm
        beta = cfg.translation_huber_delta_mm / scale
        translation = F.smooth_l1_loss(
            prediction['translation'].float() / scale,
            batch['translation'].float() / scale, beta=beta)
        signed_gap = geometry.new_zeros(())
        penetration = geometry.new_zeros(())
        gt_fraction = pred_fraction = fallback_fraction = geometry.new_zeros(())
        penetration_valid_fraction = penetrating_fraction = geometry.new_zeros(())
        if cfg.signed_gap.enabled:
            joint = valid_gt & valid_pred
            fallback = valid_gt & ~valid_pred
            gap_term = _unit_huber((gap_pred-gap_gt) / cfg.signed_gap.huber_delta_mm)
            fallback_term = _unit_huber(errors / cfg.signed_gap.huber_delta_mm)
            terms = torch.where(joint, gap_term, torch.where(fallback, fallback_term, torch.zeros_like(gap_term)))
            counts = valid_gt.sum(-1)
            signed_gap = torch.where(counts > 0, terms.sum(-1) / counts.clamp_min(1), torch.zeros_like(counts, dtype=terms.dtype)).mean()
            selected = batch['point_mask'].sum(-1).clamp_min(1)
            gt_fraction = (valid_gt.sum(-1) / selected).mean()
            pred_fraction = torch.where(counts > 0, joint.sum(-1) / counts.clamp_min(1), torch.zeros_like(counts, dtype=terms.dtype)).mean()
            fallback_fraction = torch.where(counts > 0, fallback.sum(-1) / counts.clamp_min(1), torch.zeros_like(counts, dtype=terms.dtype)).mean()
        if cfg.penetration.enabled:
            penetration_depth = torch.relu(-gap_pred-cfg.penetration.tolerance_mm)
            penetration_term = _unit_huber(penetration_depth / cfg.penetration.huber_delta_mm)
            counts = valid_pred.sum(-1)
            terms = torch.where(valid_pred, penetration_term, torch.zeros_like(penetration_term))
            penetration = torch.where(counts > 0, terms.sum(-1) / counts.clamp_min(1), torch.zeros_like(counts, dtype=terms.dtype)).mean()
            selected = batch['point_mask'].sum(-1).clamp_min(1)
            penetration_valid_fraction = (counts / selected).mean()
            penetrating = valid_pred & (gap_pred < -cfg.penetration.tolerance_mm)
            penetrating_fraction = torch.where(counts > 0, penetrating.sum(-1) / counts.clamp_min(1), torch.zeros_like(counts, dtype=terms.dtype)).mean()
        total = (cfg.geometry_weight*geometry + cfg.rotation_weight*rotation +
                 cfg.translation_weight*translation + cfg.signed_gap.weight*signed_gap +
                 cfg.penetration.weight*penetration)
    return {'total': total, 'geometry': geometry, 'rotation': rotation, 'translation': translation,
            'signed_gap': signed_gap, 'gap_gt_valid_fraction': gt_fraction,
            'gap_pred_valid_fraction': pred_fraction, 'gap_fallback_fraction': fallback_fraction,
            'penetration': penetration, 'penetration_valid_fraction': penetration_valid_fraction,
            'penetrating_fraction': penetrating_fraction}

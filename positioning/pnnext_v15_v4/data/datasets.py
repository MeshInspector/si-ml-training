from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import (
    Any,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    TypeVar,
)

import numpy as np
import torch
from pytorch3d.transforms import matrix_to_quaternion, quaternion_apply
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from ..engine.config import ModuleConfig
from .preprocessing import PreprocessConfig, preprocess_case, sanitize_tooth_directions
from .mirror import MIRROR_VERSION, mirror_item, should_mirror, validate_mirror_layout


@dataclass(frozen=True)
class CaseRecord:
    """
    Resolved supervised sample descriptor.

    One record corresponds to one input-output pair:
    - input teeth point clouds from `xyz_obs/*.xyz`
    - target rigid transforms from one selected `revision*.json`

    Attributes:
        case_id: Stable case identifier relative to dataset root.
            Examples: `synthetic_case_a`, `synthetic_case_c/v2`.
        xyz_dir: Folder with per-tooth `.xyz` files for this case.
        revision_path: Selected revision JSON path used as supervision target.
    """

    case_id: str
    xyz_dir: Path
    revision_path: Path
    directions_path: Optional[Path] = None


@dataclass(frozen=True)
class CaseHardnessStats:
    """
    Per-case target-motion summary used by the optional train sampler.
    """

    case_id: str
    supervised_teeth: int
    shift_p90_mm: float
    angle_p90_deg: float
    hardness: float
    weight: float


@dataclass(frozen=True)
class InputCaseRecord:
    """
    Input-only case descriptor for inference without revision targets.

    One record corresponds to one case folder that contains `xyz_obs`.

    Attributes:
        case_id: Stable case identifier relative to dataset root.
        xyz_dir: Folder with per-tooth `.xyz` files used as model input.
    """

    case_id: str
    xyz_dir: Path
    directions_path: Optional[Path] = None


@dataclass(frozen=True)
class PrecomputedRecord:
    """
    Descriptor of one precomputed sample file.

    Attributes:
        case_id: Stable case identifier relative to precomputed root.
        revision_name: Revision label tied to this sample (for example `revision1.json`).
        sample_path: Full path to serialized sample `.pt`.
    """

    case_id: str
    revision_name: str
    sample_path: Path


def _extract_int_token(value: str) -> Optional[int]:
    """
    Extract the first integer token from an arbitrary identifier string.

    Examples:
    - `"02"` -> `2`
    - `"tooth02"` -> `2`
    - `"revision3"` -> `3`

    Args:
        value: Source string that may contain one or more digit groups.

    Returns:
        First parsed integer if any digit group is found, otherwise `None`.

    Notes:
        This function is intentionally permissive and is used for:
        - mapping filenames like `02.xyz` to tooth id `2`
        - mapping JSON keys like `tooth_11` to tooth id `11`
        - mapping revision names like `revision3` to `3` when needed
    """
    m = re.search(r"(\d+)", value)
    if m is None:
        return None
    return int(m.group(1))


def _normalize_case_id(case_id: str) -> str:
    """
    Normalize case id string for robust cross-platform matching.

    Rules:
    - convert backslashes to forward slashes
    - trim whitespace
    - trim leading/trailing slashes
    """
    return str(case_id).replace("\\", "/").strip().strip("/")


def _build_case_filter(case_ids: Optional[Sequence[str]]) -> Optional[set[str]]:
    """
    Build normalized case filter set from optional user-provided case ids.

    Empty entries are removed.
    """
    if not case_ids:
        return None
    out = {_normalize_case_id(str(v)) for v in case_ids}
    out.discard("")
    return out or None


def _case_id_matches_filter(case_id: str, case_filter: Optional[set[str]]) -> bool:
    """
    Check whether discovered case id satisfies filter semantics.

    Supported matching modes:
    - exact id: `synthetic_case_c/v2`
    - base-id alias: filter `synthetic_case_c` matches `synthetic_case_c`, `synthetic_case_c/v1`, `synthetic_case_c/v2`
    - wildcard prefix: `synthetic_case_c/*` matches `synthetic_case_c/...`
    """
    if case_filter is None:
        return True

    normalized_case_id = _normalize_case_id(case_id)
    if normalized_case_id in case_filter:
        return True

    # Base-id alias: selecting case root includes nested variants.
    root_id = normalized_case_id.split("/", 1)[0]
    if root_id in case_filter:
        return True

    # Explicit wildcard support: `case/*`.
    for token in case_filter:
        if token.endswith("/*"):
            prefix = token[:-2]
            if normalized_case_id == prefix or normalized_case_id.startswith(
                prefix + "/"
            ):
                return True
    return False


def _load_xyz_cloud(path: Path) -> torch.Tensor:
    """
    Load one tooth point cloud from `.xyz` file into tensor `(N, 3)`.

    Expected file format:
    - whitespace-separated rows of `x y z` values
    - no header is required
    - one row = one point in world coordinates

    Args:
        path: Path to one `.xyz` file.

    Returns:
        `float32` tensor with shape `(N, 3)`.
        - empty file -> `(0, 3)`
        - single-point file -> reshaped to `(1, 3)`

    Raises:
        ValueError: If loaded array does not have trailing dimension `3`.

    Notes:
        The function keeps raw coordinates as-is (no normalization here).
        Normalization/sampling/centering is applied later in `preprocess_case(...)`.
    """
    arr = np.loadtxt(path, dtype=np.float32)
    if arr.size == 0:
        return torch.zeros((0, 3), dtype=torch.float32)
    if arr.ndim == 1:
        # Single point file -> shape (3,) -> (1, 3)
        arr = arr.reshape(1, 3)
    if arr.shape[-1] != 3:
        raise ValueError(
            f"Invalid XYZ shape in {path}: expected (*,3), got {arr.shape}"
        )
    return torch.from_numpy(arr.copy())


def _load_xyz_teeth(xyz_dir: Path) -> Dict[int, torch.Tensor]:
    """
    Load all tooth clouds from one case input folder.

    Tooth id resolution:
    - id is extracted from filename stem via `_extract_int_token(...)`
    - for `02.xyz` -> tooth id `2`
    - files without numeric token in stem are skipped

    Args:
        xyz_dir: Folder containing per-tooth `.xyz` files.

    Returns:
        Mapping `{tooth_id: points_tensor}` where each tensor has shape `(N, 3)`.

    Notes:
        If multiple files map to the same tooth id, later file in sorted order
        overwrites earlier entry. This behavior is deterministic because
        files are processed in `sorted(...)` order.
    """
    out: Dict[int, torch.Tensor] = {}
    for xyz_path in sorted(xyz_dir.glob("*.xyz")):
        tooth_id = _extract_int_token(xyz_path.stem)
        if tooth_id is None:
            continue
        out[tooth_id] = _load_xyz_cloud(xyz_path)
    return out


def _load_revision_xf(
    revision_path: Path,
) -> Dict[int, Tuple[torch.Tensor, torch.Tensor]]:
    """
    Load tooth rigid transforms from one `revision*.json`.

    Expected JSON layout (top-level object):
    - keys: tooth identifiers (for example `"1"`, `"tooth_01"`, etc.)
    - values: transform payload per tooth.

    Supported payload formats per tooth:
    1. Nested `XF` object (preferred):
       {
         "XF": {
           "A": {
             "rowX": {"x": ..., "y": ..., "z": ...},
             "rowY": {"x": ..., "y": ..., "z": ...},
             "rowZ": {"x": ..., "y": ..., "z": ...}
           },
           "b": {"x": ..., "y": ..., "z": ...}
         }
       }
    2. Flat transform object without `XF` wrapper:
       {
         "A": {...},
         "b": {...}
       }

    Parsing notes:
    - Tooth id is extracted from the key using `_extract_int_token`.
      Entries without an integer token are skipped.
    - Malformed tooth payloads are skipped (function is intentionally tolerant).

    Returns:
        Mapping `{tooth_id: (R, t)}` where:
        - `R`: rotation matrix tensor with shape `(3, 3)` and dtype `float32`
        - `t`: translation vector tensor with shape `(3,)` and dtype `float32`
    """
    data = json.loads(revision_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Revision file must contain object/dict: {revision_path}")

    out: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    for key, payload in data.items():
        tooth_id = _extract_int_token(str(key))
        if tooth_id is None:
            continue
        if not isinstance(payload, dict):
            continue
        xf = payload.get("XF", payload)
        if not isinstance(xf, dict):
            continue
        a = xf.get("A", {})
        b = xf.get("b", {})
        try:
            r = torch.tensor(
                [
                    [
                        float(a["rowX"]["x"]),
                        float(a["rowX"]["y"]),
                        float(a["rowX"]["z"]),
                    ],
                    [
                        float(a["rowY"]["x"]),
                        float(a["rowY"]["y"]),
                        float(a["rowY"]["z"]),
                    ],
                    [
                        float(a["rowZ"]["x"]),
                        float(a["rowZ"]["y"]),
                        float(a["rowZ"]["z"]),
                    ],
                ],
                dtype=torch.float32,
            )
            t = torch.tensor(
                [float(b["x"]), float(b["y"]), float(b["z"])], dtype=torch.float32
            )
        except Exception:
            # Skip malformed tooth entry, keep dataset usable.
            continue
        out[tooth_id] = (r, t)
    return out


def _rotation_angle_deg_from_matrix(r: torch.Tensor) -> float:
    """
    Return unsigned rotation angle in degrees for a 3x3 rotation matrix.
    """
    trace = float(torch.trace(r).item())
    cos_theta = max(min((trace - 1.0) * 0.5, 1.0), -1.0)
    return float(np.degrees(np.arccos(cos_theta)))


def _rotation_angle_deg_from_quaternion(q: torch.Tensor) -> torch.Tensor:
    """
    Return unsigned rotation angle in degrees for quaternions in wxyz order.
    """
    q = torch.nn.functional.normalize(q.to(dtype=torch.float32), dim=-1, eps=1e-8)
    w = q[..., 0].abs().clamp(-1.0 + 1e-7, 1.0 - 1e-7)
    return 2.0 * torch.acos(w) * (180.0 / torch.pi)


def _p90(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float64), 90.0))


def _case_hardness_weight(
    *,
    shift_p90_mm: float,
    angle_p90_deg: float,
    module_cfg: ModuleConfig,
) -> tuple[float, float]:
    dataset_cfg = module_cfg.dataset
    shift_score = float(shift_p90_mm) / float(dataset_cfg.case_hardness_shift_p90_mm)
    angle_score = float(angle_p90_deg) / float(
        dataset_cfg.case_hardness_angle_p90_deg
    )
    hardness = max(shift_score, angle_score)
    weight = 1.0 + float(dataset_cfg.case_hardness_alpha) * hardness
    weight = max(float(dataset_cfg.case_hardness_weight_min), weight)
    weight = min(float(dataset_cfg.case_hardness_weight_max), weight)
    return float(hardness), float(weight)


def _raw_case_hardness_stats(
    record: CaseRecord,
    module_cfg: ModuleConfig,
) -> CaseHardnessStats:
    raw_teeth = _load_xyz_teeth(record.xyz_dir)
    xf_map = _load_revision_xf(record.revision_path)
    missing_policy = str(module_cfg.dataset.missing_revision_target_policy).lower()

    shifts: list[float] = []
    angles: list[float] = []
    for tooth_id, pts in raw_teeth.items():
        if pts.numel() == 0:
            continue
        xf = xf_map.get(int(tooth_id))
        if xf is None:
            if missing_policy == "ignore":
                continue
            if missing_policy == "error":
                raise ValueError(
                    "Missing revision transform while computing case hardness: "
                    f"case={record.case_id}, revision={record.revision_path}, tooth_id={tooth_id}"
                )
            shifts.append(0.0)
            angles.append(0.0)
            continue

        r, b = xf
        center_in = pts.to(dtype=torch.float32).mean(dim=0)
        center_out = r @ center_in + b
        shifts.append(float(torch.linalg.vector_norm(center_out - center_in).item()))
        angles.append(_rotation_angle_deg_from_matrix(r))

    shift_p90 = _p90(shifts)
    angle_p90 = _p90(angles)
    hardness, weight = _case_hardness_weight(
        shift_p90_mm=shift_p90,
        angle_p90_deg=angle_p90,
        module_cfg=module_cfg,
    )
    return CaseHardnessStats(
        case_id=record.case_id,
        supervised_teeth=len(shifts),
        shift_p90_mm=shift_p90,
        angle_p90_deg=angle_p90,
        hardness=hardness,
        weight=weight,
    )


def _precomputed_case_hardness_stats(
    record: PrecomputedRecord,
    module_cfg: ModuleConfig,
) -> CaseHardnessStats:
    sample, _meta = _load_precomputed_sample(record.sample_path)
    missing = [
        key
        for key in (
            "target_t",
            "target_q",
            "target_tooth_mask",
            "normalization_scale_xyz",
        )
        if key not in sample
    ]
    if missing:
        raise ValueError(
            "Case hardness sampler requires target tensors in precomputed samples. "
            f"case={record.case_id}, file={record.sample_path}, missing={missing}"
        )

    target_t = sample["target_t"].to(dtype=torch.float32)
    target_q = sample["target_q"].to(dtype=torch.float32)
    mask = sample["target_tooth_mask"].bool()
    scale = sample["normalization_scale_xyz"].to(dtype=torch.float32).view(1, 3)

    if mask.any():
        shift_mm = torch.linalg.vector_norm(target_t * scale, dim=-1)[mask]
        angle_deg = _rotation_angle_deg_from_quaternion(target_q)[mask]
        shift_p90 = float(torch.quantile(shift_mm, 0.9).item())
        angle_p90 = float(torch.quantile(angle_deg, 0.9).item())
        supervised_teeth = int(mask.sum().item())
    else:
        shift_p90 = 0.0
        angle_p90 = 0.0
        supervised_teeth = 0

    hardness, weight = _case_hardness_weight(
        shift_p90_mm=shift_p90,
        angle_p90_deg=angle_p90,
        module_cfg=module_cfg,
    )
    return CaseHardnessStats(
        case_id=record.case_id,
        supervised_teeth=supervised_teeth,
        shift_p90_mm=shift_p90,
        angle_p90_deg=angle_p90,
        hardness=hardness,
        weight=weight,
    )


def _random_quaternions_by_angle(
    num: int, max_angle_deg: float, *, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    axis = torch.randn((num, 3), device=device, dtype=dtype)
    axis = torch.nn.functional.normalize(axis, dim=-1, eps=1e-8)
    max_rad = float(max_angle_deg) * float(torch.pi) / 180.0
    angle = (torch.rand((num,), device=device, dtype=dtype) * 2.0 - 1.0) * max_rad
    half = 0.5 * angle
    q = torch.cat(
        [torch.cos(half).unsqueeze(-1), axis * torch.sin(half).unsqueeze(-1)],
        dim=-1,
    )
    return torch.nn.functional.normalize(q, dim=-1, eps=1e-8)



_TARGET_AUG_COUNT_KEYS: tuple[str, ...] = (
    "target_aug_attempted",
    "target_aug_succeeded",
    "target_aug_failed_collision",
    "target_aug_failed_arch",
    "target_aug_arch_clamped",
    "target_aug_gap_repaired_count",
    "target_aug_collision_repaired_count",
    "target_aug_fallback_to_original",
    "target_aug_retry_count",
    "target_aug_fallback_count",
    "target_aug_locked_excluded_count",
    "target_aug_rejected_by_locked_obstacle_count",
)

_TARGET_AUG_FLOAT_KEYS: tuple[str, ...] = (
    "target_aug_gap_mean_before_mm",
    "target_aug_gap_mean_after_mm",
    "target_aug_gap_max_before_mm",
    "target_aug_gap_max_after_mm",
    "target_aug_arch_deviation_mean_before_mm",
    "target_aug_arch_deviation_mean_after_mm",
    "target_aug_arch_deviation_max_before_mm",
    "target_aug_arch_deviation_max_after_mm",
)

_TARGET_AUG_ALL_KEYS: tuple[str, ...] = _TARGET_AUG_COUNT_KEYS + _TARGET_AUG_FLOAT_KEYS

_LOCKED_AUG_COUNT_KEYS: tuple[str, ...] = (
    "locked_aug_requested_count",
    "locked_aug_applied_count",
    "locked_aug_skipped_count",
    "locked_aug_snap_to_target_count",
    "locked_aug_bridge_count",
    "locked_aug_anterior_count",
    "locked_aug_premolar_count",
    "locked_aug_molar_count",
    "locked_aug_upper_count",
    "locked_aug_lower_count",
    "locked_aug_preselected_count",
    "locked_aug_order_preselect_count",
    "locked_aug_candidate_shortage_count",
    "locked_aug_bridge_exact_span_found_count",
    "locked_aug_bridge_attempt_count",
    "locked_aug_bridge_fallback_count",
    "locked_aug_jaw_fallback_count",
    "locked_aug_zone_fallback_to_slots_count",
    "locked_aug_requested_count_1",
    "locked_aug_requested_count_2",
    "locked_aug_requested_count_3",
    "locked_aug_requested_count_4",
    "locked_aug_actual_count_1",
    "locked_aug_actual_count_2",
    "locked_aug_actual_count_3",
    "locked_aug_actual_count_4",
    "locked_aug_motion_bucket_low_attempt_count",
    "locked_aug_motion_bucket_medium_minus_low_attempt_count",
    "locked_aug_motion_bucket_strong_minus_medium_attempt_count",
    "locked_aug_motion_bucket_fallback_attempt_count",
    "locked_aug_motion_bucket_skip_count",
    "locked_aug_motion_bucket_low_tooth_count",
    "locked_aug_motion_bucket_medium_minus_low_tooth_count",
    "locked_aug_motion_bucket_strong_minus_medium_tooth_count",
    "locked_aug_motion_bucket_fallback_tooth_count",
    "locked_aug_low_candidate_count_sum",
    "locked_aug_medium_minus_low_candidate_count_sum",
    "locked_aug_strong_minus_medium_candidate_count_sum",
    "locked_aug_medium_candidate_count_sum",
    "locked_aug_strong_candidate_count_sum",
    "locked_aug_motion_bucket_attempt_count",
)


def _init_target_aug_stats(item: Dict[str, torch.Tensor | str]) -> None:
    for key in _TARGET_AUG_COUNT_KEYS:
        item[key] = torch.tensor(0, dtype=torch.long)
    for key in _TARGET_AUG_FLOAT_KEYS:
        item[key] = torch.tensor(0.0, dtype=torch.float32)


def _init_locked_aug_stats(item: Dict[str, torch.Tensor | str]) -> None:
    for key in _LOCKED_AUG_COUNT_KEYS:
        item[key] = torch.tensor(0, dtype=torch.long)
    tooth_mask = item.get("tooth_mask", None)
    if torch.is_tensor(tooth_mask):
        item["locked_teeth_mask"] = torch.zeros_like(tooth_mask, dtype=torch.bool)


def _set_aug_float(
    item: Dict[str, torch.Tensor | str], key: str, value: torch.Tensor | float
) -> None:
    if torch.is_tensor(value):
        value_f = float(value.detach().cpu().item())
    else:
        value_f = float(value)
    item[key] = torch.tensor(value_f, dtype=torch.float32)


def _target_aug_jaw_sequences(
    *, target_mask: torch.Tensor, jaw_ids: torch.Tensor | None
) -> list[torch.Tensor]:
    valid_idx = torch.nonzero(target_mask.bool(), as_tuple=False).squeeze(-1)
    if int(valid_idx.numel()) == 0:
        return []
    if jaw_ids is None or not torch.is_tensor(jaw_ids) or jaw_ids.shape != target_mask.shape:
        half = int(target_mask.shape[0]) // 2
        jaw_ids = torch.cat(
            [
                torch.ones((half,), dtype=torch.long, device=target_mask.device),
                torch.zeros((int(target_mask.shape[0]) - half,), dtype=torch.long, device=target_mask.device),
            ],
            dim=0,
        )
    out: list[torch.Tensor] = []
    for jaw_value in (1, 0):
        seq = torch.nonzero(target_mask.bool() & (jaw_ids.to(device=target_mask.device) == jaw_value), as_tuple=False).squeeze(-1)
        if int(seq.numel()) > 0:
            out.append(seq)
    return out


def _target_aug_gap_stats(centers_world: torch.Tensor, sequences: Sequence[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    gaps: list[torch.Tensor] = []
    for seq in sequences:
        if int(seq.numel()) < 2:
            continue
        pts = centers_world.index_select(0, seq.to(device=centers_world.device))
        gaps.append(torch.linalg.vector_norm(pts[1:] - pts[:-1], dim=-1))
    if not gaps:
        z = centers_world.new_tensor(0.0)
        return z, z
    all_gaps = torch.cat(gaps, dim=0)
    return all_gaps.mean(), all_gaps.max()


def _target_aug_polyline_deviation(
    centers_world: torch.Tensor,
    target_centers_world: torch.Tensor,
    sequences: Sequence[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    vals: list[torch.Tensor] = []
    for seq in sequences:
        if int(seq.numel()) == 0:
            continue
        seq = seq.to(device=centers_world.device)
        pts = centers_world.index_select(0, seq)
        poly = target_centers_world.index_select(0, seq)
        if int(poly.shape[0]) == 1:
            vals.append(torch.linalg.vector_norm(pts - poly, dim=-1))
            continue
        seg_a = poly[:-1]
        seg_b = poly[1:]
        seg = seg_b - seg_a
        seg_len2 = torch.sum(seg * seg, dim=-1).clamp_min(1e-8)
        dists: list[torch.Tensor] = []
        for p in pts:
            t = torch.sum((p.view(1, 3) - seg_a) * seg, dim=-1) / seg_len2
            t = t.clamp(0.0, 1.0)
            closest = seg_a + t.unsqueeze(-1) * seg
            dists.append(torch.linalg.vector_norm(closest - p.view(1, 3), dim=-1).min())
        vals.append(torch.stack(dists))
    if not vals:
        z = centers_world.new_tensor(0.0)
        return z, z
    all_vals = torch.cat(vals, dim=0)
    return all_vals.mean(), all_vals.max()


def _target_aug_clamp_to_arch_polyline(
    centers_world: torch.Tensor,
    target_centers_world: torch.Tensor,
    sequences: Sequence[torch.Tensor],
    *,
    max_deviation_mm: float,
) -> tuple[torch.Tensor, int]:
    out = centers_world.clone()
    clamped = 0
    max_dev = centers_world.new_tensor(float(max_deviation_mm))
    for seq in sequences:
        if int(seq.numel()) == 0:
            continue
        seq = seq.to(device=centers_world.device)
        poly = target_centers_world.index_select(0, seq)
        if int(poly.shape[0]) == 1:
            closest_for_seq = poly
        else:
            seg_a = poly[:-1]
            seg_b = poly[1:]
            seg = seg_b - seg_a
            seg_len2 = torch.sum(seg * seg, dim=-1).clamp_min(1e-8)
            closest_points: list[torch.Tensor] = []
            for slot_t in seq.tolist():
                p = out[int(slot_t)]
                t = torch.sum((p.view(1, 3) - seg_a) * seg, dim=-1) / seg_len2
                t = t.clamp(0.0, 1.0)
                closest_all = seg_a + t.unsqueeze(-1) * seg
                d = torch.linalg.vector_norm(closest_all - p.view(1, 3), dim=-1)
                closest_points.append(closest_all[int(torch.argmin(d).item())])
            closest_for_seq = torch.stack(closest_points, dim=0)
        current = out.index_select(0, seq)
        delta = current - closest_for_seq
        dist = torch.linalg.vector_norm(delta, dim=-1, keepdim=True)
        over = dist.squeeze(-1) > max_dev
        if bool(over.any().item()):
            scale = torch.clamp(max_dev / dist.clamp_min(1e-8), max=1.0)
            current = closest_for_seq + delta * scale
            out[seq] = current
            clamped += int(over.sum().item())
    return out, clamped


def _target_aug_repair_arch_gaps(
    centers_world: torch.Tensor,
    sequences: Sequence[torch.Tensor],
    *,
    gap_threshold_mm: float,
    repair_iters: int,
) -> tuple[torch.Tensor, int]:
    out = centers_world.clone()
    repaired = 0
    threshold = out.new_tensor(float(gap_threshold_mm))
    for _ in range(max(0, int(repair_iters))):
        for seq in sequences:
            if int(seq.numel()) < 2:
                continue
            seq_list = [int(v) for v in seq.detach().cpu().tolist()]
            mid = 0.5 * (len(seq_list) - 1)
            for pos in range(len(seq_list) - 1):
                a = seq_list[pos]
                b = seq_list[pos + 1]
                diff = out[b] - out[a]
                gap = torch.linalg.vector_norm(diff)
                if not bool((gap > threshold).item()):
                    continue
                unit = diff / gap.clamp_min(1e-8)
                excess = gap - threshold
                # Move the tooth farther from the jaw midline/central segment back toward its neighbor.
                if abs(float(pos) - mid) >= abs(float(pos + 1) - mid):
                    out[a] = out[a] + unit * excess
                else:
                    out[b] = out[b] - unit * excess
                repaired += 1
    return out, repaired


def _target_aug_subsample(points: torch.Tensor, max_points: int) -> torch.Tensor:
    if int(points.shape[0]) <= int(max_points):
        return points
    idx = torch.linspace(
        0,
        int(points.shape[0]) - 1,
        steps=int(max_points),
        device=points.device,
    ).round().long()
    return points.index_select(0, idx)


def _target_aug_repair_light_collisions(
    centers_world: torch.Tensor,
    local_points_norm: torch.Tensor,
    scale: torch.Tensor,
    sequences: Sequence[torch.Tensor],
    *,
    threshold_mm: float,
    max_points_per_tooth: int,
    repair_iters: int,
) -> tuple[torch.Tensor, int, bool]:
    out = centers_world.clone()
    repaired = 0
    unresolved = False
    threshold = out.new_tensor(float(threshold_mm))
    for _ in range(max(1, int(repair_iters))):
        any_move = False
        for seq in sequences:
            if int(seq.numel()) < 2:
                continue
            seq_list = [int(v) for v in seq.detach().cpu().tolist()]
            mid = 0.5 * (len(seq_list) - 1)
            for pos in range(len(seq_list) - 1):
                a = seq_list[pos]
                b = seq_list[pos + 1]
                pts_a = _target_aug_subsample(
                    local_points_norm[a] * scale.view(1, 3) + out[a].view(1, 3),
                    int(max_points_per_tooth),
                )
                pts_b = _target_aug_subsample(
                    local_points_norm[b] * scale.view(1, 3) + out[b].view(1, 3),
                    int(max_points_per_tooth),
                )
                if int(pts_a.numel()) == 0 or int(pts_b.numel()) == 0:
                    continue
                min_dist = torch.cdist(pts_a.unsqueeze(0), pts_b.unsqueeze(0)).amin()
                if not bool((min_dist < threshold).item()):
                    continue
                diff = out[b] - out[a]
                norm = torch.linalg.vector_norm(diff).clamp_min(1e-8)
                unit = diff / norm
                step = 0.5 * (threshold - min_dist + out.new_tensor(1e-3))
                if abs(float(pos) - mid) >= abs(float(pos + 1) - mid):
                    out[a] = out[a] - unit * step
                else:
                    out[b] = out[b] + unit * step
                repaired += 1
                any_move = True
        if not any_move:
            break
    for seq in sequences:
        if int(seq.numel()) < 2:
            continue
        seq_list = [int(v) for v in seq.detach().cpu().tolist()]
        for pos in range(len(seq_list) - 1):
            a = seq_list[pos]
            b = seq_list[pos + 1]
            pts_a = _target_aug_subsample(
                local_points_norm[a] * scale.view(1, 3) + out[a].view(1, 3),
                int(max_points_per_tooth),
            )
            pts_b = _target_aug_subsample(
                local_points_norm[b] * scale.view(1, 3) + out[b].view(1, 3),
                int(max_points_per_tooth),
            )
            if bool((torch.cdist(pts_a.unsqueeze(0), pts_b.unsqueeze(0)).amin() < threshold).item()):
                unresolved = True
                break
        if unresolved:
            break
    return out, repaired, unresolved


def _compute_anterior_peak_indices(
    item: Dict[str, torch.Tensor | str],
    *,
    upper_ids: Sequence[int] = (6, 7, 8, 9, 10, 11),
    lower_ids: Sequence[int] = (22, 23, 24, 25, 26, 27),
) -> None:
    points = item.get("sampled_centered_pcds", None)
    dirs = item.get("occlusal_dirs", None)
    mask = item.get("tooth_mask", None)
    labels = item.get("tooth_label_ids", None)
    if not (torch.is_tensor(points) and torch.is_tensor(dirs) and torch.is_tensor(mask)):
        return
    t = int(points.shape[0])
    peak_idx = torch.full((t,), -1, dtype=torch.long, device=points.device)
    peak_mask = torch.zeros((t,), dtype=torch.bool, device=points.device)
    if not torch.is_tensor(labels) or labels.shape != mask.shape:
        labels = torch.arange(t, dtype=torch.long, device=points.device) + 1
    ant_ids = torch.as_tensor(
        [int(v) for v in tuple(upper_ids) + tuple(lower_ids)],
        dtype=labels.dtype,
        device=labels.device,
    )
    if int(ant_ids.numel()) == 0:
        item["anterior_peak_indices"] = peak_idx
        item["anterior_peak_mask"] = peak_mask
        return
    ant_mask = mask.bool() & torch.isin(labels.to(device=mask.device), ant_ids.to(device=mask.device))
    for slot in torch.nonzero(ant_mask, as_tuple=False).squeeze(-1).tolist():
        axis = dirs[int(slot)].to(device=points.device, dtype=points.dtype)
        axis = torch.nn.functional.normalize(axis, dim=0, eps=1e-6)
        if not bool(torch.isfinite(axis).all().item()):
            continue
        scores = points[int(slot)] @ axis
        peak_idx[int(slot)] = int(torch.argmax(scores).item())
        peak_mask[int(slot)] = True
    item["anterior_peak_indices"] = peak_idx
    item["anterior_peak_mask"] = peak_mask


def _apply_target_pose_augmentation(
    item: Dict[str, torch.Tensor | str],
    *,
    probability: float,
    rot_deg: float,
    trans_sigma_mm: float,
    collision_filter: bool,
    collision_center_threshold_mm: float,
    arch_regularize: bool,
    max_retries: int,
    max_arch_shift_mm: float,
    constraint_mode: str = "simple_center_filter",
    arch_reference_mode: str = "target",
    gap_threshold_mm: float = 2.35,
    max_arch_deviation_mm: float = 2.2,
    repair_iters: int = 2,
    collision_nn_threshold_mm: float = 0.10,
    collision_max_points_per_tooth: int = 128,
    locked_exclude_mask: torch.Tensor | None = None,
) -> Dict[str, torch.Tensor | str]:
    """
    Synthesize a constrained initial pose from the known final target pose.
    """
    _init_target_aug_stats(item)

    if float(probability) <= 0.0 or float(torch.rand(()).item()) > float(probability):
        _compute_anterior_peak_indices(item)
        return item
    target_mask = item["target_tooth_mask"].bool() & item["tooth_mask"].bool()
    if not bool(target_mask.any()):
        _compute_anterior_peak_indices(item)
        return item
    if locked_exclude_mask is not None and torch.is_tensor(locked_exclude_mask):
        locked_exclude_mask = locked_exclude_mask.to(
            device=target_mask.device, dtype=torch.bool
        ) & target_mask
    else:
        locked_exclude_mask = torch.zeros_like(target_mask, dtype=torch.bool)
    aug_random_mask = target_mask & (~locked_exclude_mask)

    item["target_aug_attempted"] = torch.tensor(1, dtype=torch.long)
    if bool(locked_exclude_mask.any().item()):
        item["target_aug_locked_excluded_count"] = torch.tensor(
            int(locked_exclude_mask.sum().item()), dtype=torch.long
        )
    points = item["sampled_centered_pcds"]
    centers = item["centers"]
    target_q = torch.nn.functional.normalize(item["target_q"], dim=-1, eps=1e-8)
    target_t = item["target_t"]
    scale = item["normalization_scale_xyz"].view(1, 3).to(dtype=centers.dtype)
    shift = item["normalization_shift"].view(1, 3).to(dtype=centers.dtype)
    final_centers = centers + target_t
    input_centers_world = centers * scale + shift
    final_centers_world = final_centers * scale + shift
    final_local = quaternion_apply(target_q.unsqueeze(-2), points)
    valid_idx = torch.nonzero(target_mask, as_tuple=False).squeeze(-1)
    aug_idx = torch.nonzero(aug_random_mask, as_tuple=False).squeeze(-1)
    jaw_ids = item.get("jaw_ids", None)
    sequences = _target_aug_jaw_sequences(
        target_mask=target_mask,
        jaw_ids=jaw_ids if torch.is_tensor(jaw_ids) else None,
    )
    mode = str(constraint_mode).strip().lower()
    arch_ref_mode = str(arch_reference_mode).strip().lower()
    if arch_ref_mode not in {"target", "input"}:
        raise ValueError(
            "target_aug_arch_reference_mode must be one of target|input, "
            f"got {arch_reference_mode!r}"
        )
    arch_reference_centers_world = (
        input_centers_world if arch_ref_mode == "input" else final_centers_world
    )

    for _attempt in range(max(1, int(max_retries))):
        q_aug = torch.zeros_like(target_q)
        q_aug[:, 0] = 1.0
        if int(aug_idx.numel()) > 0:
            q_aug[aug_idx] = _random_quaternions_by_angle(
                int(aug_idx.numel()),
                float(rot_deg),
                device=points.device,
                dtype=points.dtype,
            )

        delta_world = torch.zeros_like(centers)
        if int(aug_idx.numel()) > 0:
            delta_world[aug_idx] = (
                torch.randn(
                    (int(aug_idx.numel()), 3),
                    dtype=centers.dtype,
                    device=centers.device,
                )
                * float(trans_sigma_mm)
            )
        else:
            # Nothing random can move; this is still a valid fixed-anchor scene.
            pass
        if arch_regularize and mode == "simple_center_filter":
            raw_norms = torch.linalg.vector_norm(delta_world[aug_idx], dim=-1)
            if int(raw_norms.numel()) > 0 and bool((raw_norms > float(max_arch_shift_mm)).any().item()):
                item["target_aug_arch_clamped"] = item["target_aug_arch_clamped"] + 1
            norms = torch.linalg.vector_norm(delta_world, dim=-1, keepdim=True).clamp_min(1e-8)
            max_shift = torch.as_tensor(
                float(max_arch_shift_mm), dtype=centers.dtype, device=centers.device
            )
            delta_world = delta_world * torch.clamp(max_shift / norms, max=1.0)
        synthetic_centers_world = final_centers_world - delta_world

        gap_before_mean, gap_before_max = _target_aug_gap_stats(synthetic_centers_world, sequences)
        dev_before_mean, dev_before_max = _target_aug_polyline_deviation(
            synthetic_centers_world, arch_reference_centers_world, sequences
        )
        gap_repaired = 0
        arch_clamped = 0
        collision_repaired = 0

        if mode in {"arch_gap_only", "arch_gap_collision_light"}:
            synthetic_centers_world, gap_repaired = _target_aug_repair_arch_gaps(
                synthetic_centers_world,
                sequences,
                gap_threshold_mm=float(gap_threshold_mm),
                repair_iters=int(repair_iters),
            )
            synthetic_centers_world, arch_clamped = _target_aug_clamp_to_arch_polyline(
                synthetic_centers_world,
                arch_reference_centers_world,
                sequences,
                max_deviation_mm=float(max_arch_deviation_mm),
            )
            if bool(locked_exclude_mask.any().item()):
                synthetic_centers_world = torch.where(
                    locked_exclude_mask.view(-1, 1),
                    final_centers_world,
                    synthetic_centers_world,
                )

        q_inv = q_aug.clone()
        q_inv[:, 1:] = -q_inv[:, 1:]
        synthetic_local = quaternion_apply(q_inv.unsqueeze(-2), final_local)

        unresolved_collision = False
        if mode == "arch_gap_collision_light":
            synthetic_centers_world, collision_repaired, unresolved_collision = (
                _target_aug_repair_light_collisions(
                    synthetic_centers_world,
                    synthetic_local,
                    scale.squeeze(0),
                    sequences,
                    threshold_mm=float(collision_nn_threshold_mm),
                    max_points_per_tooth=int(collision_max_points_per_tooth),
                    repair_iters=int(repair_iters),
                )
            )
            if unresolved_collision:
                item["target_aug_failed_collision"] = item["target_aug_failed_collision"] + 1
                item["target_aug_retry_count"] = item["target_aug_retry_count"] + 1
                continue
            if bool(locked_exclude_mask.any().item()):
                synthetic_centers_world = torch.where(
                    locked_exclude_mask.view(-1, 1),
                    final_centers_world,
                    synthetic_centers_world,
                )
        elif collision_filter:
            d = torch.cdist(
                synthetic_centers_world[valid_idx].unsqueeze(0),
                synthetic_centers_world[valid_idx].unsqueeze(0),
            ).squeeze(0)
            d = d + torch.eye(int(valid_idx.numel()), dtype=d.dtype, device=d.device) * 1.0e6
            threshold = torch.as_tensor(
                float(collision_center_threshold_mm),
                dtype=d.dtype,
                device=d.device,
            )
            if bool((d < threshold).any().item()):
                item["target_aug_failed_collision"] = item["target_aug_failed_collision"] + 1
                item["target_aug_retry_count"] = item["target_aug_retry_count"] + 1
                if bool(locked_exclude_mask.any().item()):
                    close = d < threshold
                    local_locked = locked_exclude_mask.index_select(0, valid_idx)
                    close_locked = close & (
                        local_locked.view(-1, 1) | local_locked.view(1, -1)
                    )
                    if bool(close_locked.any().item()):
                        item["target_aug_rejected_by_locked_obstacle_count"] = (
                            item["target_aug_rejected_by_locked_obstacle_count"] + 1
                        )
                continue

        gap_after_mean, gap_after_max = _target_aug_gap_stats(synthetic_centers_world, sequences)
        dev_after_mean, dev_after_max = _target_aug_polyline_deviation(
            synthetic_centers_world, arch_reference_centers_world, sequences
        )
        _set_aug_float(item, "target_aug_gap_mean_before_mm", gap_before_mean)
        _set_aug_float(item, "target_aug_gap_max_before_mm", gap_before_max)
        _set_aug_float(item, "target_aug_gap_mean_after_mm", gap_after_mean)
        _set_aug_float(item, "target_aug_gap_max_after_mm", gap_after_max)
        _set_aug_float(item, "target_aug_arch_deviation_mean_before_mm", dev_before_mean)
        _set_aug_float(item, "target_aug_arch_deviation_max_before_mm", dev_before_max)
        _set_aug_float(item, "target_aug_arch_deviation_mean_after_mm", dev_after_mean)
        _set_aug_float(item, "target_aug_arch_deviation_max_after_mm", dev_after_max)
        item["target_aug_gap_repaired_count"] = torch.tensor(int(gap_repaired), dtype=torch.long)
        item["target_aug_collision_repaired_count"] = torch.tensor(int(collision_repaired), dtype=torch.long)
        if arch_clamped > 0:
            item["target_aug_arch_clamped"] = item["target_aug_arch_clamped"] + int(arch_clamped)

        synthetic_centers = (synthetic_centers_world - shift) / scale
        delta_norm = final_centers - synthetic_centers
        item["sampled_centered_pcds"] = torch.where(
            target_mask.view(-1, 1, 1), synthetic_local, points
        )
        item["centers"] = torch.where(
            target_mask.view(-1, 1), synthetic_centers, centers
        )
        # Direction features describe the current input geometry. Since target
        # augmentation rewrites the input pose as q_aug^-1(final_pose), rotate
        # directions into that same synthetic input frame. This preserves:
        #   q_aug * synthetic_dir == old_target_q * original_dir
        for dir_key in ("occlusal_dirs", "buccal_dirs"):
            dirs = item.get(dir_key, None)
            if torch.is_tensor(dirs) and dirs.shape == centers.shape:
                final_dirs = quaternion_apply(target_q, dirs)
                synthetic_dirs = quaternion_apply(q_inv, final_dirs)
                item[dir_key] = torch.where(
                    target_mask.view(-1, 1), synthetic_dirs, dirs
                )
        item["target_q"] = torch.where(target_mask.view(-1, 1), q_aug, target_q)
        item["target_t"] = torch.where(target_mask.view(-1, 1), delta_norm, target_t)
        item["target_aug_succeeded"] = torch.tensor(1, dtype=torch.long)
        _compute_anterior_peak_indices(item)
        return item

    item["target_aug_fallback_to_original"] = torch.tensor(1, dtype=torch.long)
    item["target_aug_fallback_count"] = torch.tensor(1, dtype=torch.long)
    _compute_anterior_peak_indices(item)
    return item


def _locked_aug_motion_mask(
    *,
    item: Dict[str, torch.Tensor | str],
    motion_filter: str,
    low_shift_mm: float,
    low_rot_deg: float,
    medium_shift_mm: float,
    medium_rot_deg: float,
) -> torch.Tensor:
    target_mask = item["target_tooth_mask"].bool() & item["tooth_mask"].bool()
    if not bool(target_mask.any()):
        return target_mask
    if str(motion_filter).strip().lower() == "unrestricted":
        return target_mask
    scale = item["normalization_scale_xyz"].view(1, 3).to(dtype=item["target_t"].dtype)
    shift_mm = torch.linalg.vector_norm(item["target_t"] * scale, dim=-1)
    rot_deg = _rotation_angle_deg_from_quaternion(item["target_q"])
    if str(motion_filter).strip().lower() == "low_motion":
        return target_mask & (shift_mm <= float(low_shift_mm)) & (rot_deg <= float(low_rot_deg))
    return target_mask & (shift_mm <= float(medium_shift_mm)) & (rot_deg <= float(medium_rot_deg))


def _locked_aug_motion_masks(
    *,
    item: Dict[str, torch.Tensor | str],
    low_shift_mm: float,
    low_rot_deg: float,
    medium_shift_mm: float,
    medium_rot_deg: float,
    strong_shift_mm: float | None = None,
    strong_rot_deg: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    target_mask = item["target_tooth_mask"].bool() & item["tooth_mask"].bool()
    if not bool(target_mask.any()):
        return target_mask, target_mask, target_mask, target_mask, target_mask
    scale = item["normalization_scale_xyz"].view(1, 3).to(dtype=item["target_t"].dtype)
    shift_mm = torch.linalg.vector_norm(item["target_t"] * scale, dim=-1)
    rot_deg = _rotation_angle_deg_from_quaternion(item["target_q"])
    low_mask = target_mask & (shift_mm <= float(low_shift_mm)) & (rot_deg <= float(low_rot_deg))
    medium_mask = target_mask & (shift_mm <= float(medium_shift_mm)) & (rot_deg <= float(medium_rot_deg))
    medium_minus_low_mask = medium_mask & ~low_mask
    strong_shift = float(strong_shift_mm if strong_shift_mm is not None else medium_shift_mm)
    strong_rot = float(strong_rot_deg if strong_rot_deg is not None else medium_rot_deg)
    strong_mask = target_mask & (shift_mm <= strong_shift) & (rot_deg <= strong_rot)
    strong_minus_medium_mask = strong_mask & ~medium_mask
    return low_mask, medium_minus_low_mask, medium_mask, strong_minus_medium_mask, strong_mask


def _locked_aug_candidate_mask_with_motion_bucket(
    *,
    item: Dict[str, torch.Tensor | str],
    motion_filter: str,
    low_motion_probability: float,
    medium_motion_probability: float,
    mixed_medium_excludes_low: bool,
    mixed_fallback_to_medium: bool,
    low_shift_mm: float,
    low_rot_deg: float,
    medium_shift_mm: float,
    medium_rot_deg: float,
    strong_shift_mm: float,
    strong_rot_deg: float,
) -> tuple[torch.Tensor, str]:
    mode = str(motion_filter).strip().lower()
    if mode not in {"mixed_low_medium", "mixed_low_medium_strong"}:
        return (
            _locked_aug_motion_mask(
                item=item,
                motion_filter=mode,
                low_shift_mm=low_shift_mm,
                low_rot_deg=low_rot_deg,
                medium_shift_mm=medium_shift_mm,
                medium_rot_deg=medium_rot_deg,
            ),
            "standard",
        )

    (
        low_mask,
        medium_minus_low_mask,
        medium_mask,
        strong_minus_medium_mask,
        strong_mask,
    ) = _locked_aug_motion_masks(
        item=item,
        low_shift_mm=low_shift_mm,
        low_rot_deg=low_rot_deg,
        medium_shift_mm=medium_shift_mm,
        medium_rot_deg=medium_rot_deg,
        strong_shift_mm=strong_shift_mm,
        strong_rot_deg=strong_rot_deg,
    )
    item["locked_aug_motion_bucket_attempt_count"] = (
        item["locked_aug_motion_bucket_attempt_count"] + 1
    )
    item["locked_aug_low_candidate_count_sum"] = (
        item["locked_aug_low_candidate_count_sum"] + int(low_mask.sum().item())
    )
    item["locked_aug_medium_minus_low_candidate_count_sum"] = (
        item["locked_aug_medium_minus_low_candidate_count_sum"]
        + int(medium_minus_low_mask.sum().item())
    )
    item["locked_aug_strong_minus_medium_candidate_count_sum"] = (
        item["locked_aug_strong_minus_medium_candidate_count_sum"]
        + int(strong_minus_medium_mask.sum().item())
    )
    item["locked_aug_medium_candidate_count_sum"] = (
        item["locked_aug_medium_candidate_count_sum"] + int(medium_mask.sum().item())
    )
    item["locked_aug_strong_candidate_count_sum"] = (
        item["locked_aug_strong_candidate_count_sum"] + int(strong_mask.sum().item())
    )

    draw = float(torch.rand(()).item())
    low_prob = float(low_motion_probability)
    medium_prob = float(medium_motion_probability)
    if draw < low_prob:
        item["locked_aug_motion_bucket_low_attempt_count"] = (
            item["locked_aug_motion_bucket_low_attempt_count"] + 1
        )
        intended_mask = low_mask
        intended_bucket = "low"
    elif mode == "mixed_low_medium" or draw < low_prob + medium_prob:
        item["locked_aug_motion_bucket_medium_minus_low_attempt_count"] = (
            item["locked_aug_motion_bucket_medium_minus_low_attempt_count"] + 1
        )
        intended_mask = (
            medium_minus_low_mask if bool(mixed_medium_excludes_low) else medium_mask
        )
        intended_bucket = "medium_minus_low"
    else:
        item["locked_aug_motion_bucket_strong_minus_medium_attempt_count"] = (
            item["locked_aug_motion_bucket_strong_minus_medium_attempt_count"] + 1
        )
        intended_mask = strong_minus_medium_mask
        intended_bucket = "strong_minus_medium"

    if bool(intended_mask.any().item()):
        return intended_mask, intended_bucket
    fallback_mask = strong_mask if mode == "mixed_low_medium_strong" else medium_mask
    if bool(mixed_fallback_to_medium) and bool(fallback_mask.any().item()):
        item["locked_aug_motion_bucket_fallback_attempt_count"] = (
            item["locked_aug_motion_bucket_fallback_attempt_count"] + 1
        )
        return fallback_mask, "fallback"

    item["locked_aug_motion_bucket_skip_count"] = (
        item["locked_aug_motion_bucket_skip_count"] + 1
    )
    return intended_mask, intended_bucket


def _locked_aug_count_bin_key(prefix: str, count: int) -> str | None:
    count_i = int(count)
    if 1 <= count_i <= 4:
        return f"{prefix}_{count_i}"
    return None


def _locked_aug_increment_motion_bucket_tooth_count(
    item: Dict[str, torch.Tensor | str], bucket: str, count: int
) -> None:
    count_i = int(count)
    if count_i <= 0:
        return
    if bucket == "low":
        item["locked_aug_motion_bucket_low_tooth_count"] = (
            item["locked_aug_motion_bucket_low_tooth_count"] + count_i
        )
    elif bucket == "medium_minus_low":
        item["locked_aug_motion_bucket_medium_minus_low_tooth_count"] = (
            item["locked_aug_motion_bucket_medium_minus_low_tooth_count"] + count_i
        )
    elif bucket == "strong_minus_medium":
        item["locked_aug_motion_bucket_strong_minus_medium_tooth_count"] = (
            item["locked_aug_motion_bucket_strong_minus_medium_tooth_count"] + count_i
        )
    elif bucket == "fallback":
        item["locked_aug_motion_bucket_fallback_tooth_count"] = (
            item["locked_aug_motion_bucket_fallback_tooth_count"] + count_i
        )


def _locked_aug_increment_motion_bucket_skip_once(
    item: Dict[str, torch.Tensor | str],
) -> None:
    attempted = item.get("locked_aug_motion_bucket_attempt_count", None)
    if not (torch.is_tensor(attempted) and int(attempted.item()) > 0):
        return
    current = item.get("locked_aug_motion_bucket_skip_count", None)
    if torch.is_tensor(current) and int(current.item()) > 0:
        return
    item["locked_aug_motion_bucket_skip_count"] = (
        item["locked_aug_motion_bucket_skip_count"] + 1
    )


def _locked_aug_sample_count(
    *,
    max_teeth: int,
    count_mode: str,
    count_probs: Sequence[float],
    min_count: int = 1,
) -> int:
    max_teeth = max(1, int(max_teeth))
    min_count = max(1, min(int(min_count), max_teeth))
    if str(count_mode).strip().lower() != "categorical":
        return max_teeth
    probs = torch.as_tensor([float(v) for v in count_probs], dtype=torch.float32)
    if int(probs.numel()) < max_teeth:
        pad = torch.zeros((max_teeth - int(probs.numel()),), dtype=probs.dtype)
        probs = torch.cat([probs, pad], dim=0)
    probs = probs[:max_teeth].clamp_min(0.0)
    if min_count > 1:
        probs[: min_count - 1] = 0.0
    if float(probs.sum().item()) <= 0.0:
        return min_count
    idx = int(torch.multinomial(probs / probs.sum(), 1).item())
    return idx + 1


def _locked_aug_tooth_id_source(
    item: Dict[str, torch.Tensor | str],
    zone_ids: Mapping[str, Sequence[int]],
) -> tuple[torch.Tensor | None, bool]:
    labels = item.get("tooth_label_ids", None)
    union_ids: list[int] = []
    for zone in ("anterior", "premolar", "molar"):
        union_ids.extend(int(v) for v in zone_ids.get(zone, ()))
    if torch.is_tensor(labels) and labels.ndim == 1 and union_ids:
        union = torch.as_tensor(union_ids, dtype=labels.dtype, device=labels.device)
        if bool(torch.isin(labels, union).any().item()):
            return labels.to(dtype=torch.long), False
    tooth_mask = item.get("tooth_mask", None)
    if torch.is_tensor(tooth_mask):
        return torch.arange(int(tooth_mask.numel()), dtype=torch.long, device=tooth_mask.device), True
    return None, True


def _locked_aug_candidate_weights(
    *,
    item: Dict[str, torch.Tensor | str],
    candidate_idx: torch.Tensor,
    zone_ids: Mapping[str, Sequence[int]],
    sampling_mode: str,
    anterior_weight: float,
    premolar_weight: float,
    molar_weight: float,
) -> tuple[torch.Tensor, bool]:
    weights = torch.ones((int(candidate_idx.numel()),), dtype=torch.float32, device=candidate_idx.device)
    if str(sampling_mode).strip().lower() != "anatomical_weighted" or int(candidate_idx.numel()) == 0:
        return weights, False
    ids_source, used_slot_fallback = _locked_aug_tooth_id_source(item, zone_ids)
    if ids_source is None:
        return weights, True
    selected_ids = ids_source.to(device=candidate_idx.device).index_select(0, candidate_idx)
    zone_weight_map = {
        "anterior": float(anterior_weight),
        "premolar": float(premolar_weight),
        "molar": float(molar_weight),
    }
    for zone, zone_weight in zone_weight_map.items():
        ids = torch.as_tensor(tuple(zone_ids.get(zone, ())), dtype=selected_ids.dtype, device=selected_ids.device)
        if int(ids.numel()) == 0:
            continue
        weights = torch.where(torch.isin(selected_ids, ids), weights.new_tensor(zone_weight), weights)
    return weights.clamp_min(1.0e-6), bool(used_slot_fallback)


def _locked_aug_jaw_mask(
    *,
    candidate_mask: torch.Tensor,
    jaw_ids: torch.Tensor | None,
    jaw_sampling_mode: str,
    upper_probability: float,
) -> tuple[torch.Tensor, int]:
    mode = str(jaw_sampling_mode).strip().lower()
    if mode == "any" or jaw_ids is None or not torch.is_tensor(jaw_ids):
        return candidate_mask, 0
    jaw_ids = jaw_ids.to(device=candidate_mask.device)
    if mode == "upper_only":
        preferred = candidate_mask & (jaw_ids == 1)
    elif mode == "lower_only":
        preferred = candidate_mask & (jaw_ids == 0)
    elif mode == "balanced":
        target_jaw = 1 if float(torch.rand(()).item()) <= float(upper_probability) else 0
        preferred = candidate_mask & (jaw_ids == target_jaw)
    else:
        return candidate_mask, 0
    if bool(preferred.any().item()):
        return preferred, 0
    return candidate_mask, 1


def _locked_aug_pick_indices(
    *,
    item: Dict[str, torch.Tensor | str],
    candidate_mask: torch.Tensor,
    jaw_ids: torch.Tensor | None,
    max_teeth: int,
    bridge_probability: float,
    count_mode: str,
    count_probs: Sequence[float],
    bridge_count_probs: Sequence[float],
    sampling_mode: str,
    jaw_sampling_mode: str,
    upper_probability: float,
    anterior_weight: float,
    premolar_weight: float,
    molar_weight: float,
    zone_ids: Mapping[str, Sequence[int]],
) -> tuple[torch.Tensor, bool]:
    max_teeth = max(1, int(max_teeth))
    use_bridge = max_teeth > 1 and float(torch.rand(()).item()) <= float(bridge_probability)
    requested = _locked_aug_sample_count(
        max_teeth=max_teeth,
        count_mode=count_mode,
        count_probs=bridge_count_probs if use_bridge else count_probs,
        min_count=2 if use_bridge else 1,
    )
    key = _locked_aug_count_bin_key("locked_aug_requested_count", requested)
    if key is not None:
        item[key] = item[key] + 1

    jaw_mask, jaw_fallback = _locked_aug_jaw_mask(
        candidate_mask=candidate_mask.bool(),
        jaw_ids=jaw_ids,
        jaw_sampling_mode=jaw_sampling_mode,
        upper_probability=upper_probability,
    )
    if jaw_fallback:
        item["locked_aug_jaw_fallback_count"] = item["locked_aug_jaw_fallback_count"] + 1
    idx = torch.nonzero(jaw_mask.bool(), as_tuple=False).flatten()
    if int(idx.numel()) == 0:
        item["locked_aug_candidate_shortage_count"] = (
            item["locked_aug_candidate_shortage_count"] + 1
        )
        return idx, False

    if use_bridge and jaw_ids is not None and torch.is_tensor(jaw_ids):
        item["locked_aug_bridge_attempt_count"] = item["locked_aug_bridge_attempt_count"] + 1
        candidates: list[torch.Tensor] = []
        jaw_ids_local = jaw_ids.to(device=jaw_mask.device)
        for jaw in torch.unique(jaw_ids_local):
            jaw_slots = torch.nonzero(jaw_mask & (jaw_ids_local == jaw), as_tuple=False).flatten()
            if int(jaw_slots.numel()) < int(requested):
                continue
            jaw_slots = torch.sort(jaw_slots).values
            for start in range(0, int(jaw_slots.numel()) - int(requested) + 1):
                span = jaw_slots[start : start + int(requested)]
                if bool(torch.all(span[1:] - span[:-1] == 1).item()):
                    candidates.append(span)
        if candidates:
            choice = candidates[int(torch.randint(0, len(candidates), ()).item())]
            item["locked_aug_bridge_exact_span_found_count"] = (
                item["locked_aug_bridge_exact_span_found_count"] + 1
            )
            key = _locked_aug_count_bin_key("locked_aug_actual_count", int(choice.numel()))
            if key is not None:
                item[key] = item[key] + 1
            return choice, True
        item["locked_aug_bridge_fallback_count"] = item["locked_aug_bridge_fallback_count"] + 1

    n = min(int(requested), int(idx.numel()))
    if n < int(requested):
        item["locked_aug_candidate_shortage_count"] = (
            item["locked_aug_candidate_shortage_count"] + 1
        )
    weights, zone_fallback = _locked_aug_candidate_weights(
        item=item,
        candidate_idx=idx,
        zone_ids=zone_ids,
        sampling_mode=sampling_mode,
        anterior_weight=anterior_weight,
        premolar_weight=premolar_weight,
        molar_weight=molar_weight,
    )
    if zone_fallback and str(sampling_mode).strip().lower() == "anatomical_weighted":
        item["locked_aug_zone_fallback_to_slots_count"] = (
            item["locked_aug_zone_fallback_to_slots_count"] + 1
        )
    if int(idx.numel()) == n:
        selected = idx
    elif str(sampling_mode).strip().lower() == "anatomical_weighted":
        selected = idx[torch.multinomial(weights / weights.sum(), n, replacement=False)]
    else:
        selected = idx[torch.randperm(int(idx.numel()), device=idx.device)[:n]]
    key = _locked_aug_count_bin_key("locked_aug_actual_count", int(selected.numel()))
    if key is not None:
        item[key] = item[key] + 1
    return selected, False


def _locked_aug_increment_zone_counts(
    item: Dict[str, torch.Tensor | str],
    locked_idx: torch.Tensor,
    zone_ids: Mapping[str, Sequence[int]],
) -> None:
    labels, used_slot_fallback = _locked_aug_tooth_id_source(item, zone_ids)
    if not torch.is_tensor(labels):
        return
    if used_slot_fallback:
        item["locked_aug_zone_fallback_to_slots_count"] = (
            item["locked_aug_zone_fallback_to_slots_count"] + 1
        )
    selected = labels[locked_idx].to(dtype=torch.long)
    for zone in ("anterior", "premolar", "molar"):
        ids = torch.as_tensor(tuple(zone_ids.get(zone, ())), dtype=torch.long, device=selected.device)
        count = int(torch.isin(selected, ids).sum().item()) if int(ids.numel()) > 0 else 0
        item[f"locked_aug_{zone}_count"] = item[f"locked_aug_{zone}_count"] + count
    half = int(labels.numel() // 2)
    item["locked_aug_upper_count"] = item["locked_aug_upper_count"] + int((locked_idx < half).sum().item())
    item["locked_aug_lower_count"] = item["locked_aug_lower_count"] + int((locked_idx >= half).sum().item())


def _apply_locked_teeth_augmentation(
    item: Dict[str, torch.Tensor | str],
    *,
    probability: float,
    max_teeth: int,
    bridge_probability: float,
    count_mode: str,
    count_probs: Sequence[float],
    bridge_count_probs: Sequence[float],
    sampling_mode: str,
    jaw_sampling_mode: str,
    upper_probability: float,
    anterior_weight: float,
    premolar_weight: float,
    molar_weight: float,
    motion_filter: str,
    low_motion_probability: float,
    medium_motion_probability: float,
    mixed_medium_excludes_low: bool,
    mixed_fallback_to_medium: bool,
    low_shift_mm: float,
    low_rot_deg: float,
    medium_shift_mm: float,
    medium_rot_deg: float,
    strong_shift_mm: float,
    strong_rot_deg: float,
    zone_ids: Mapping[str, Sequence[int]],
    preselected_locked_mask: torch.Tensor | None = None,
    initialize_stats: bool = True,
) -> Dict[str, torch.Tensor | str]:
    """Snap selected teeth to their current final target pose and lock them."""
    if initialize_stats:
        _init_locked_aug_stats(item)
    if preselected_locked_mask is not None and torch.is_tensor(preselected_locked_mask):
        locked_mask = preselected_locked_mask.to(
            device=item["tooth_mask"].device, dtype=torch.bool
        ) & item["tooth_mask"].bool()
        locked_idx = torch.nonzero(locked_mask, as_tuple=False).flatten()
        pre_bridge = item.get("_locked_aug_preselected_bridge", None)
        is_bridge = bool(int(pre_bridge.item()) != 0) if torch.is_tensor(pre_bridge) else False
    else:
        if float(probability) <= 0.0 or float(torch.rand(()).item()) > float(probability):
            return item
        item["locked_aug_requested_count"] = torch.tensor(1, dtype=torch.long)
        candidate_mask, motion_bucket = _locked_aug_candidate_mask_with_motion_bucket(
            item=item,
            motion_filter=motion_filter,
            low_motion_probability=low_motion_probability,
            medium_motion_probability=medium_motion_probability,
            mixed_medium_excludes_low=mixed_medium_excludes_low,
            mixed_fallback_to_medium=mixed_fallback_to_medium,
            low_shift_mm=low_shift_mm,
            low_rot_deg=low_rot_deg,
            medium_shift_mm=medium_shift_mm,
            medium_rot_deg=medium_rot_deg,
            strong_shift_mm=strong_shift_mm,
            strong_rot_deg=strong_rot_deg,
        )
        jaw_ids = item.get("jaw_ids", None)
        locked_idx, is_bridge = _locked_aug_pick_indices(
            item=item,
            candidate_mask=candidate_mask,
            jaw_ids=jaw_ids if torch.is_tensor(jaw_ids) else None,
            max_teeth=max_teeth,
            bridge_probability=bridge_probability,
            count_mode=count_mode,
            count_probs=count_probs,
            bridge_count_probs=bridge_count_probs,
            sampling_mode=sampling_mode,
            jaw_sampling_mode=jaw_sampling_mode,
            upper_probability=upper_probability,
            anterior_weight=anterior_weight,
            premolar_weight=premolar_weight,
            molar_weight=molar_weight,
            zone_ids=zone_ids,
        )
    if int(locked_idx.numel()) == 0:
        requested_t = item.get("locked_aug_requested_count", None)
        requested_i = int(requested_t.item()) if torch.is_tensor(requested_t) else 0
        if requested_i > 0:
            item["locked_aug_skipped_count"] = torch.tensor(1, dtype=torch.long)
            _locked_aug_increment_motion_bucket_skip_once(item)
        return item
    if preselected_locked_mask is None:
        _locked_aug_increment_motion_bucket_tooth_count(
            item, motion_bucket, int(locked_idx.numel())
        )

    locked_mask = torch.zeros_like(item["tooth_mask"], dtype=torch.bool)
    locked_mask[locked_idx] = True
    points = item["sampled_centered_pcds"]
    centers = item["centers"]
    target_q = torch.nn.functional.normalize(item["target_q"], dim=-1, eps=1e-8)
    target_t = item["target_t"]
    final_local = quaternion_apply(target_q.unsqueeze(-2), points)
    final_centers = centers + target_t

    item["sampled_centered_pcds"] = torch.where(
        locked_mask.view(-1, 1, 1), final_local, points
    )
    item["centers"] = torch.where(locked_mask.view(-1, 1), final_centers, centers)
    for dir_key in ("occlusal_dirs", "buccal_dirs"):
        dirs = item.get(dir_key, None)
        if torch.is_tensor(dirs) and dirs.shape == centers.shape:
            final_dirs = quaternion_apply(target_q, dirs)
            item[dir_key] = torch.where(locked_mask.view(-1, 1), final_dirs, dirs)

    identity_q = torch.zeros_like(target_q)
    identity_q[:, 0] = 1.0
    item["target_q"] = torch.where(locked_mask.view(-1, 1), identity_q, target_q)
    item["target_t"] = torch.where(locked_mask.view(-1, 1), torch.zeros_like(target_t), target_t)
    item["locked_teeth_mask"] = locked_mask
    item["locked_aug_applied_count"] = torch.tensor(1, dtype=torch.long)
    item["locked_aug_snap_to_target_count"] = torch.tensor(int(locked_idx.numel()), dtype=torch.long)
    item["locked_aug_bridge_count"] = torch.tensor(int(is_bridge), dtype=torch.long)
    _locked_aug_increment_zone_counts(item, locked_idx, zone_ids)
    item.pop("_locked_aug_preselected_bridge", None)
    return item


def _preselect_locked_teeth_for_augmentation(
    item: Dict[str, torch.Tensor | str],
    *,
    probability: float,
    max_teeth: int,
    bridge_probability: float,
    count_mode: str,
    count_probs: Sequence[float],
    bridge_count_probs: Sequence[float],
    sampling_mode: str,
    jaw_sampling_mode: str,
    upper_probability: float,
    anterior_weight: float,
    premolar_weight: float,
    molar_weight: float,
    motion_filter: str,
    low_motion_probability: float,
    medium_motion_probability: float,
    mixed_medium_excludes_low: bool,
    mixed_fallback_to_medium: bool,
    low_shift_mm: float,
    low_rot_deg: float,
    medium_shift_mm: float,
    medium_rot_deg: float,
    strong_shift_mm: float,
    strong_rot_deg: float,
    zone_ids: Mapping[str, Sequence[int]],
) -> Dict[str, torch.Tensor | str]:
    """Choose locked teeth before target-pose aug; snapping happens afterward."""
    _init_locked_aug_stats(item)
    if float(probability) <= 0.0 or float(torch.rand(()).item()) > float(probability):
        return item
    item["locked_aug_requested_count"] = torch.tensor(1, dtype=torch.long)
    item["locked_aug_order_preselect_count"] = torch.tensor(1, dtype=torch.long)
    candidate_mask, motion_bucket = _locked_aug_candidate_mask_with_motion_bucket(
        item=item,
        motion_filter=motion_filter,
        low_motion_probability=low_motion_probability,
        medium_motion_probability=medium_motion_probability,
        mixed_medium_excludes_low=mixed_medium_excludes_low,
        mixed_fallback_to_medium=mixed_fallback_to_medium,
        low_shift_mm=low_shift_mm,
        low_rot_deg=low_rot_deg,
        medium_shift_mm=medium_shift_mm,
        medium_rot_deg=medium_rot_deg,
        strong_shift_mm=strong_shift_mm,
        strong_rot_deg=strong_rot_deg,
    )
    jaw_ids = item.get("jaw_ids", None)
    locked_idx, is_bridge = _locked_aug_pick_indices(
        item=item,
        candidate_mask=candidate_mask,
        jaw_ids=jaw_ids if torch.is_tensor(jaw_ids) else None,
        max_teeth=max_teeth,
        bridge_probability=bridge_probability,
        count_mode=count_mode,
        count_probs=count_probs,
        bridge_count_probs=bridge_count_probs,
        sampling_mode=sampling_mode,
        jaw_sampling_mode=jaw_sampling_mode,
        upper_probability=upper_probability,
        anterior_weight=anterior_weight,
        premolar_weight=premolar_weight,
        molar_weight=molar_weight,
        zone_ids=zone_ids,
    )
    if int(locked_idx.numel()) == 0:
        item["locked_aug_skipped_count"] = torch.tensor(1, dtype=torch.long)
        _locked_aug_increment_motion_bucket_skip_once(item)
        return item
    _locked_aug_increment_motion_bucket_tooth_count(
        item, motion_bucket, int(locked_idx.numel())
    )
    locked_mask = torch.zeros_like(item["tooth_mask"], dtype=torch.bool)
    locked_mask[locked_idx] = True
    item["locked_teeth_mask"] = locked_mask
    item["_locked_aug_preselected_bridge"] = torch.tensor(int(is_bridge), dtype=torch.long)
    item["locked_aug_preselected_count"] = torch.tensor(
        int(locked_idx.numel()), dtype=torch.long
    )
    return item

def _find_alias_value(
    payload: Mapping[str, object], aliases: Sequence[str]
) -> object | None:
    """
    Resolve first existing key from alias list in a mapping.
    """
    for key in aliases:
        if key in payload:
            return payload[key]
    return None


def _parse_xyz_vector(value: object) -> Optional[torch.Tensor]:
    """
    Parse one direction vector from list/tuple or mapping with x/y/z keys.
    """
    if isinstance(value, Mapping):
        try:
            return torch.tensor(
                [float(value["x"]), float(value["y"]), float(value["z"])],
                dtype=torch.float32,
            )
        except Exception:
            return None
    if (
        isinstance(value, Sequence)
        and not isinstance(value, (str, bytes))
        and len(value) >= 3
    ):
        try:
            return torch.tensor(
                [float(value[0]), float(value[1]), float(value[2])], dtype=torch.float32
            )
        except Exception:
            return None
    return None


def _iter_direction_entries(
    payload: object,
) -> Iterable[tuple[Optional[str], Mapping[str, object]]]:
    """
    Iterate direction-entry candidates from heterogeneous JSON layouts.
    """
    if isinstance(payload, list):
        for item in payload:
            if isinstance(item, Mapping):
                yield None, item
        return
    if isinstance(payload, Mapping):
        for list_key in ("teeth", "items", "directions", "data", "entries"):
            nested = payload.get(list_key, None)
            if isinstance(nested, list):
                for item in nested:
                    if isinstance(item, Mapping):
                        yield None, item
                return
        for key, value in payload.items():
            if isinstance(value, Mapping):
                yield str(key), value
        return


def _load_tooth_directions(
    directions_path: Path,
    tooth_ids_order: Sequence[int],
    tooth_key_aliases: Sequence[str],
    occlusal_key_aliases: Sequence[str],
    buccal_key_aliases: Sequence[str],
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Load per-tooth occlusal/buccal vectors from JSON with alias-based parsing.

    Returns:
        Tuple `(occlusal_dirs, buccal_dirs)` each `(T, 3)`.
        Missing teeth keep zero vectors.
    """
    raw = json.loads(directions_path.read_text(encoding="utf-8"))
    tooth_to_slot = {int(tid): slot for slot, tid in enumerate(tooth_ids_order)}
    occlusal_dirs = torch.zeros((len(tooth_ids_order), 3), dtype=torch.float32)
    buccal_dirs = torch.zeros((len(tooth_ids_order), 3), dtype=torch.float32)

    for key_hint, entry in _iter_direction_entries(raw):
        tooth_id_obj = _find_alias_value(entry, tooth_key_aliases)
        tooth_id = (
            _extract_int_token(str(tooth_id_obj)) if tooth_id_obj is not None else None
        )
        if tooth_id is None and key_hint is not None:
            tooth_id = _extract_int_token(key_hint)
        if tooth_id is None:
            continue
        slot = tooth_to_slot.get(int(tooth_id), None)
        if slot is None:
            continue

        occ = _parse_xyz_vector(_find_alias_value(entry, occlusal_key_aliases))
        buc = _parse_xyz_vector(_find_alias_value(entry, buccal_key_aliases))
        if occ is not None:
            occlusal_dirs[slot] = occ
        if buc is not None:
            buccal_dirs[slot] = buc

    return occlusal_dirs, buccal_dirs


def _direction_quality_metrics(
    occlusal_dirs: torch.Tensor,
    buccal_dirs: torch.Tensor,
    tooth_mask: torch.Tensor,
    *,
    eps_norm: float,
    eps_orth: float,
) -> Dict[str, int]:
    """
    Compute compact quality counters for one case direction tensors.
    """
    mask = tooth_mask.bool()
    valid_slots = int(mask.sum().item())
    if valid_slots == 0:
        return {"valid_slots": 0, "both_nonzero": 0, "any_zero": 0, "bad_orth": 0}

    occ = occlusal_dirs[mask]
    buc = buccal_dirs[mask]
    occ_n = torch.linalg.norm(occ, dim=-1)
    buc_n = torch.linalg.norm(buc, dim=-1)
    both_nonzero_mask = (occ_n > float(eps_norm)) & (buc_n > float(eps_norm))
    both_nonzero = int(both_nonzero_mask.sum().item())
    any_zero = int((~both_nonzero_mask).sum().item())
    bad_orth = 0
    if both_nonzero > 0:
        occ_u = occ[both_nonzero_mask] / occ_n[both_nonzero_mask].unsqueeze(-1)
        buc_u = buc[both_nonzero_mask] / buc_n[both_nonzero_mask].unsqueeze(-1)
        dots = torch.abs(torch.sum(occ_u * buc_u, dim=-1))
        bad_orth = int((dots > float(eps_orth)).sum().item())
    return {
        "valid_slots": valid_slots,
        "both_nonzero": both_nonzero,
        "any_zero": any_zero,
        "bad_orth": bad_orth,
    }


def _empty_direction_sanitize_stats() -> Dict[str, int]:
    """
    Build zero-valued per-case direction sanitation counters.

    These stats are lightweight enough to travel through the dataloader and be
    aggregated in the train loop, which avoids noisy per-case prints from
    worker processes.
    """
    return {
        "changed_slots": 0,
        "normalized_slots": 0,
        "repaired_slots": 0,
        "newly_zeroed_pairs": 0,
        "case_sanitized": 0,
        "case_normalized": 0,
        "case_repaired": 0,
        "case_zeroed": 0,
    }


def _build_direction_sanitize_stats(
    *,
    occ_before: torch.Tensor,
    buc_before: torch.Tensor,
    occ_after: torch.Tensor,
    buc_after: torch.Tensor,
    tooth_mask: torch.Tensor,
    orthonorm_mode: str,
    unit_norm: bool,
    eps_norm: float,
) -> Dict[str, int]:
    """
    Summarize how direction tensors changed for one case.

    Counters are split into:
    - `normalized_*`: length-only normalization to unit vectors
    - `repaired_*`: orientation/basis changes beyond pure normalization
    - `newly_zeroed_pairs`: pairs that became unusable and were zeroed

    Notes:
    - `repaired_*` is defined by comparing the final output against a
      "pure unit-normalization only" baseline.
    - A slot can contribute to both normalization and repair counters.
    """
    stats = _empty_direction_sanitize_stats()
    valid_mask = tooth_mask.bool()
    if not bool(valid_mask.any().item()):
        return stats

    raw_occ = occ_before[valid_mask]
    raw_buc = buc_before[valid_mask]
    out_occ = occ_after[valid_mask]
    out_buc = buc_after[valid_mask]

    diff_occ = torch.abs(out_occ - raw_occ).sum(dim=-1)
    diff_buc = torch.abs(out_buc - raw_buc).sum(dim=-1)
    changed_slot_mask = (diff_occ + diff_buc) > 1.0e-7
    stats["changed_slots"] = int(changed_slot_mask.sum().item())

    raw_occ_n = torch.linalg.norm(raw_occ, dim=-1)
    raw_buc_n = torch.linalg.norm(raw_buc, dim=-1)
    out_occ_n = torch.linalg.norm(out_occ, dim=-1)
    out_buc_n = torch.linalg.norm(out_buc, dim=-1)

    raw_pair_nonzero = (raw_occ_n > float(eps_norm)) & (raw_buc_n > float(eps_norm))
    out_pair_nonzero = (out_occ_n > float(eps_norm)) & (out_buc_n > float(eps_norm))
    zeroed_slot_mask = raw_pair_nonzero & (~out_pair_nonzero)
    stats["newly_zeroed_pairs"] = int(zeroed_slot_mask.sum().item())

    if bool(unit_norm):
        norm_tol = 1.0e-4
        normalized_slot_mask = (
            ((raw_occ_n > float(eps_norm)) & (torch.abs(raw_occ_n - 1.0) > norm_tol))
            | ((raw_buc_n > float(eps_norm)) & (torch.abs(raw_buc_n - 1.0) > norm_tol))
        ) & out_pair_nonzero
        stats["normalized_slots"] = int(normalized_slot_mask.sum().item())

    if str(orthonorm_mode).strip().lower() == "repair":
        norm_only_occ = raw_occ.clone()
        norm_only_buc = raw_buc.clone()
        occ_nonzero = raw_occ_n > float(eps_norm)
        buc_nonzero = raw_buc_n > float(eps_norm)
        if bool(occ_nonzero.any().item()):
            norm_only_occ[occ_nonzero] = (
                norm_only_occ[occ_nonzero] / raw_occ_n[occ_nonzero].unsqueeze(-1)
            )
        if bool(buc_nonzero.any().item()):
            norm_only_buc[buc_nonzero] = (
                norm_only_buc[buc_nonzero] / raw_buc_n[buc_nonzero].unsqueeze(-1)
            )
        repair_diff_occ = torch.abs(out_occ - norm_only_occ).sum(dim=-1)
        repair_diff_buc = torch.abs(out_buc - norm_only_buc).sum(dim=-1)
        repaired_slot_mask = ((repair_diff_occ + repair_diff_buc) > 1.0e-7) & (
            out_pair_nonzero
        )
        stats["repaired_slots"] = int(repaired_slot_mask.sum().item())

    stats["case_sanitized"] = int(
        (stats["changed_slots"] > 0) or (stats["newly_zeroed_pairs"] > 0)
    )
    stats["case_normalized"] = int(stats["normalized_slots"] > 0)
    stats["case_repaired"] = int(stats["repaired_slots"] > 0)
    stats["case_zeroed"] = int(stats["newly_zeroed_pairs"] > 0)
    return stats


def _resolve_case_direction_tensors(
    *,
    case_id: str,
    directions_path: Optional[Path],
    tooth_ids_order: Sequence[int],
    tooth_mask: torch.Tensor,
    normalization_scale_xyz: torch.Tensor,
    preprocess_cfg: PreprocessConfig,
    use_tooth_directions: bool,
    tooth_directions_required: bool,
    tooth_key_aliases: Sequence[str],
    occlusal_key_aliases: Sequence[str],
    buccal_key_aliases: Sequence[str],
    direction_log_mode: str = "summary",
    logged_case_ids: Optional[set[str]] = None,
) -> tuple[torch.Tensor, torch.Tensor, Dict[str, int]]:
    """
    Build sanitized per-tooth occlusal/buccal tensors for one case.
    """

    def _log_once(message: str) -> None:
        if str(direction_log_mode).strip().lower() == "off":
            return
        if logged_case_ids is not None:
            if case_id in logged_case_ids:
                return
            logged_case_ids.add(case_id)
        print(message)

    num_teeth = len(tooth_ids_order)
    zeros_occ = torch.zeros((num_teeth, 3), dtype=torch.float32)
    zeros_buc = torch.zeros((num_teeth, 3), dtype=torch.float32)
    zero_stats = _empty_direction_sanitize_stats()
    if not bool(use_tooth_directions):
        return zeros_occ, zeros_buc, zero_stats

    if directions_path is None or (not directions_path.exists()):
        if bool(tooth_directions_required):
            raise FileNotFoundError(
                f"Direction JSON is required but missing: case_id={case_id}, path={directions_path}"
            )
        _log_once(
            "[data][directions] "
            f"case={case_id} status=missing_file required=false -> fallback=zero_vectors"
        )
        return zeros_occ, zeros_buc, zero_stats

    try:
        occ, buc = _load_tooth_directions(
            directions_path=directions_path,
            tooth_ids_order=tooth_ids_order,
            tooth_key_aliases=tooth_key_aliases,
            occlusal_key_aliases=occlusal_key_aliases,
            buccal_key_aliases=buccal_key_aliases,
        )
    except Exception:
        if bool(tooth_directions_required):
            raise
        _log_once(
            "[data][directions] "
            f"case={case_id} status=parse_error required=false path={directions_path} -> fallback=zero_vectors"
        )
        return zeros_occ, zeros_buc, zero_stats

    raw_metrics = _direction_quality_metrics(
        occlusal_dirs=occ,
        buccal_dirs=buc,
        tooth_mask=tooth_mask,
        eps_norm=float(preprocess_cfg.direction_eps_norm),
        eps_orth=float(preprocess_cfg.direction_eps_orth),
    )
    occ_before = occ.clone()
    buc_before = buc.clone()

    try:
        occ, buc = sanitize_tooth_directions(
            occlusal_dirs=occ,
            buccal_dirs=buc,
            tooth_mask=tooth_mask,
            normalization_method=preprocess_cfg.normalization_method,
            anisotropic_policy=preprocess_cfg.direction_anisotropic_policy,
            normalization_scale_xyz=normalization_scale_xyz,
            orthonorm_mode=preprocess_cfg.direction_orthonorm_mode,
            unit_norm=preprocess_cfg.direction_unit_norm,
            eps_norm=preprocess_cfg.direction_eps_norm,
            eps_orth=preprocess_cfg.direction_eps_orth,
            on_fail=preprocess_cfg.direction_on_fail,
        )
    except Exception:
        if bool(tooth_directions_required):
            raise
        _log_once(
            "[data][directions] "
            f"case={case_id} status=sanitize_error required=false mode={preprocess_cfg.direction_orthonorm_mode} "
            f"on_fail={preprocess_cfg.direction_on_fail} -> fallback=zero_vectors"
        )
        return zeros_occ, zeros_buc, zero_stats

    post_metrics = _direction_quality_metrics(
        occlusal_dirs=occ,
        buccal_dirs=buc,
        tooth_mask=tooth_mask,
        eps_norm=float(preprocess_cfg.direction_eps_norm),
        eps_orth=float(preprocess_cfg.direction_eps_orth),
    )
    stats = _build_direction_sanitize_stats(
        occ_before=occ_before,
        buc_before=buc_before,
        occ_after=occ,
        buc_after=buc,
        tooth_mask=tooth_mask,
        orthonorm_mode=preprocess_cfg.direction_orthonorm_mode,
        unit_norm=bool(preprocess_cfg.direction_unit_norm),
        eps_norm=float(preprocess_cfg.direction_eps_norm),
    )

    log_mode = str(direction_log_mode).strip().lower()
    if log_mode == "off":
        return occ.to(dtype=torch.float32), buc.to(dtype=torch.float32), zero_stats

    if log_mode == "detailed" and (
        stats["changed_slots"] > 0 or stats["newly_zeroed_pairs"] > 0
    ):
        _log_once(
            "[data][directions] "
            f"case={case_id} status=sanitized changed_slots={stats['changed_slots']} "
            f"normalized_slots={stats['normalized_slots']} "
            f"repaired_slots={stats['repaired_slots']} "
            f"newly_zeroed_pairs={stats['newly_zeroed_pairs']} "
            f"raw_bad_orth={raw_metrics['bad_orth']}->post_bad_orth={post_metrics['bad_orth']} "
            f"raw_any_zero={raw_metrics['any_zero']}->post_any_zero={post_metrics['any_zero']} "
            f"mode={preprocess_cfg.direction_orthonorm_mode} on_fail={preprocess_cfg.direction_on_fail}"
        )
    return occ.to(dtype=torch.float32), buc.to(dtype=torch.float32), stats


def _normalize_location_mode(location_mode: str) -> str:
    """
    Normalize location mode token and validate allowed values.
    """
    mode = str(location_mode).strip().lower()
    allowed = {"subdir", "case_root", "auto"}
    if mode not in allowed:
        raise ValueError(
            f"Unsupported location mode: {location_mode!r}. Expected one of {sorted(allowed)}."
        )
    return mode


def resolve_xyz_path(
    case_dir: Path,
    location_mode: str,
    xyz_dir_name: str,
) -> Optional[Path]:
    """
    Resolve per-case xyz directory according to location mode.
    """
    mode = _normalize_location_mode(location_mode)
    candidates: List[Path] = []
    if mode in {"subdir", "auto"}:
        candidates.append(case_dir / xyz_dir_name)
    if mode in {"case_root", "auto"}:
        candidates.append(case_dir)
    for cand in candidates:
        if not cand.is_dir():
            continue
        if any(cand.glob("*.xyz")):
            return cand
    return None


def resolve_revision_path(
    case_dir: Path,
    location_mode: str,
    revisions_dir_name: str,
    revision_filename: str,
) -> Optional[Path]:
    """
    Resolve per-case revision JSON path according to location mode.
    """
    mode = _normalize_location_mode(location_mode)
    candidates: List[Path] = []
    if mode in {"subdir", "auto"}:
        candidates.append(case_dir / revisions_dir_name / revision_filename)
    if mode in {"case_root", "auto"}:
        candidates.append(case_dir / revision_filename)
    for cand in candidates:
        if cand.exists():
            return cand
    return None


def resolve_directions_path(
    case_dir: Path,
    location_mode: str,
    tooth_directions_dir_name: str,
    tooth_directions_filename: str,
) -> Optional[Path]:
    """
    Resolve per-case direction JSON path according to location mode.
    """
    mode = _normalize_location_mode(location_mode)
    candidates: List[Path] = []
    if mode in {"subdir", "auto"}:
        candidates.append(
            case_dir / tooth_directions_dir_name / tooth_directions_filename
        )
    if mode in {"case_root", "auto"}:
        candidates.append(case_dir / tooth_directions_filename)
    for cand in candidates:
        if cand.exists():
            return cand
    return None


def _discover_candidate_case_dirs(
    data_root: Path,
    xyz_dir_name: str,
    xyz_location_mode: str,
    recursive_case_search: bool,
) -> List[Path]:
    """
    Discover candidate case directories before revision/direction checks.
    """
    mode = _normalize_location_mode(xyz_location_mode)
    case_dirs: set[Path] = set()

    if mode in {"subdir", "auto"}:
        if recursive_case_search:
            xyz_dirs = [p for p in data_root.rglob(xyz_dir_name) if p.is_dir()]
        else:
            xyz_dirs = [p for p in data_root.glob(f"*/{xyz_dir_name}") if p.is_dir()]
        case_dirs.update(p.parent for p in xyz_dirs)

    if mode in {"case_root", "auto"}:
        if recursive_case_search:
            for xyz_file in data_root.rglob("*.xyz"):
                parent = xyz_file.parent
                # In auto mode, avoid treating classic `<case>/xyz_obs` as separate case.
                if mode == "auto" and parent.name == xyz_dir_name:
                    continue
                case_dirs.add(parent)
        else:
            for maybe_case in data_root.iterdir():
                if maybe_case.is_dir() and any(maybe_case.glob("*.xyz")):
                    case_dirs.add(maybe_case)

    return sorted(case_dirs)


def discover_case_records(
    data_root: Path,
    xyz_dir_name: str,
    xyz_location_mode: str,
    revisions_dir_name: str,
    revision_location_mode: str,
    revision_filename: str,
    use_tooth_directions: bool = False,
    tooth_directions_dir_name: str = "revisions",
    tooth_directions_location_mode: str = "subdir",
    tooth_directions_filename: str = "tooth_directions.json",
    tooth_directions_required: bool = False,
    recursive_case_search: bool = True,
    case_ids: Optional[Sequence[str]] = None,
    max_cases: Optional[int] = None,
) -> List[CaseRecord]:
    """
    Discover supervised case records (input `xyz` + target revision JSON).

    This function scans `data_root` and finds case folders where BOTH are present:
    - input cloud folder named `xyz_dir_name` (for example `xyz_obs`)
    - target revision file `revisions_dir_name/revision_filename`
      (for example `revisions/revision1.json`)
    - these folder/file names are taken from YAML `dataset.*` config fields.

    Where parameter names come from:
    - In training flow, these values are provided by
      `module_cfg.dataset.{xyz_dir_name,xyz_location_mode,revisions_dir_name,revision_location_mode,revision_filename}`
      inside `build_training_dataloaders(...)`.
    - So changing YAML `dataset.*` fields changes discovery behavior here.

    Supported directory layouts:
    - `subdir` mode:
      `<case>/<xyz_dir_name>` and `<case>/<revisions_dir_name>/<revision_filename>`
    - `case_root` mode:
      `<case>/*.xyz` and `<case>/<revision_filename>`
    - `auto` mode:
      tries `subdir` first, then `case_root`.

    Args:
        data_root: Root directory containing parsed cases.
        xyz_dir_name: Name of per-case input folder with `.xyz` files
            when `xyz_location_mode` includes `subdir`.
        xyz_location_mode: `subdir|case_root|auto` for input cloud lookup.
        revisions_dir_name: Name of per-case folder with revision JSON files
            when `revision_location_mode` includes `subdir`.
        revision_location_mode: `subdir|case_root|auto` for revision lookup.
        revision_filename: Specific revision file to use as target
            (for example `revision1.json`).
        tooth_directions_dir_name: Name of per-case folder with direction JSON
            when `tooth_directions_location_mode` includes `subdir`.
        tooth_directions_location_mode: `subdir|case_root|auto` for direction lookup.
        recursive_case_search: If `True`, use recursive search (`rglob`) and
            support nested variant layouts; if `False`, scan one level only.
        case_ids: Optional whitelist of case ids (relative paths from `data_root`).
            For nested layouts use ids like `synthetic_case_c/v2`.
        max_cases: Optional cap after sorting by `case_id`.

    Returns:
        Sorted list of `CaseRecord`:
        - `case_id`: relative path from `data_root`
        - `xyz_dir`: resolved input folder path
        - `revision_path`: resolved target revision JSON path

    Raises:
        FileNotFoundError: If `data_root` does not exist.
    """
    if not data_root.exists():
        raise FileNotFoundError(f"Data root does not exist: {data_root}")

    case_filter = _build_case_filter(case_ids)

    if recursive_case_search:
        case_dirs = _discover_candidate_case_dirs(
            data_root=data_root,
            xyz_dir_name=xyz_dir_name,
            xyz_location_mode=xyz_location_mode,
            recursive_case_search=True,
        )
    else:
        case_dirs = _discover_candidate_case_dirs(
            data_root=data_root,
            xyz_dir_name=xyz_dir_name,
            xyz_location_mode=xyz_location_mode,
            recursive_case_search=False,
        )

    records: List[CaseRecord] = []
    missing_directions: List[str] = []
    for case_dir in case_dirs:
        xyz_dir = resolve_xyz_path(
            case_dir=case_dir,
            location_mode=xyz_location_mode,
            xyz_dir_name=xyz_dir_name,
        )
        if xyz_dir is None:
            continue
        rev_path = resolve_revision_path(
            case_dir=case_dir,
            location_mode=revision_location_mode,
            revisions_dir_name=revisions_dir_name,
            revision_filename=revision_filename,
        )
        if rev_path is None:
            continue
        # Use relative path as stable case id (supports nested variants like `1ABC/v2`).
        rel_case_id = case_dir.relative_to(data_root).as_posix()
        if not _case_id_matches_filter(rel_case_id, case_filter):
            continue
        direction_path: Optional[Path] = None
        if bool(use_tooth_directions):
            direction_path = resolve_directions_path(
                case_dir=case_dir,
                location_mode=tooth_directions_location_mode,
                tooth_directions_dir_name=tooth_directions_dir_name,
                tooth_directions_filename=tooth_directions_filename,
            )
            if direction_path is None and bool(tooth_directions_required):
                missing_directions.append(rel_case_id)
                continue
        records.append(
            CaseRecord(
                case_id=rel_case_id,
                xyz_dir=xyz_dir,
                revision_path=rev_path,
                directions_path=direction_path,
            )
        )

    if missing_directions and bool(tooth_directions_required):
        preview = ", ".join(missing_directions[:5])
        tail = (
            ""
            if len(missing_directions) <= 5
            else f" ... (+{len(missing_directions)-5} more)"
        )
        raise FileNotFoundError(
            "Direction JSON is required but missing for discovered cases. "
            f"filename={tooth_directions_filename}, examples=[{preview}]{tail}"
        )

    records = sorted(records, key=lambda r: r.case_id)
    if max_cases is not None and max_cases > 0:
        records = records[:max_cases]
    return records


def discover_input_case_records(
    data_root: Path,
    xyz_dir_name: str,
    xyz_location_mode: str,
    revisions_dir_name: str = "revisions",
    use_tooth_directions: bool = False,
    tooth_directions_dir_name: str = "revisions",
    tooth_directions_location_mode: str = "subdir",
    tooth_directions_filename: str = "tooth_directions.json",
    tooth_directions_required: bool = False,
    recursive_case_search: bool = True,
    case_ids: Optional[Sequence[str]] = None,
    max_cases: Optional[int] = None,
) -> List[InputCaseRecord]:
    """
    Discover input-only case records for inference (no revision targets).

    A case is considered valid if it contains input clouds according to
    `xyz_location_mode`.
    Directory naming parameters are provided from YAML `dataset.*` fields:
    - `dataset.data_root`
    - `dataset.xyz_dir_name`
    - `dataset.recursive_case_search`
    - `dataset.case_ids`
    - `dataset.max_cases`

    Supported layouts:
    - Flat case:
      `<data_root>/<case_id>/<xyz_dir_name>` when `xyz_location_mode=subdir`
    - Variant/nested case:
      `<data_root>/<case_id>/<variant>/<xyz_dir_name>` when recursive subdir search
    - Case-root mode:
      `<case>/*.xyz`

    Args:
        data_root: Root directory containing parsed cases.
        xyz_dir_name: Name of per-case input directory when `xyz_location_mode`
            includes subdir.
        xyz_location_mode: `subdir|case_root|auto` for input cloud lookup.
        recursive_case_search: If `True`, scan recursively with `rglob`,
            allowing nested variant layouts.
        case_ids: Optional whitelist of relative case ids to keep.
            Examples: `["synthetic_case_a"]`, `["synthetic_case_c/v2"]`.
        max_cases: Optional cap after sorting by `case_id`.

    Returns:
        Sorted list of `InputCaseRecord` entries.

    Raises:
        FileNotFoundError: If `data_root` does not exist.
    """
    if not data_root.exists():
        raise FileNotFoundError(f"Data root does not exist: {data_root}")

    case_filter = _build_case_filter(case_ids)
    if recursive_case_search:
        case_dirs = _discover_candidate_case_dirs(
            data_root=data_root,
            xyz_dir_name=xyz_dir_name,
            xyz_location_mode=xyz_location_mode,
            recursive_case_search=True,
        )
    else:
        case_dirs = _discover_candidate_case_dirs(
            data_root=data_root,
            xyz_dir_name=xyz_dir_name,
            xyz_location_mode=xyz_location_mode,
            recursive_case_search=False,
        )

    records: List[InputCaseRecord] = []
    missing_directions: List[str] = []
    for case_dir in case_dirs:
        xyz_dir = resolve_xyz_path(
            case_dir=case_dir,
            location_mode=xyz_location_mode,
            xyz_dir_name=xyz_dir_name,
        )
        if xyz_dir is None:
            continue
        rel_case_id = case_dir.relative_to(data_root).as_posix()
        if not _case_id_matches_filter(rel_case_id, case_filter):
            continue
        direction_path: Optional[Path] = None
        if bool(use_tooth_directions):
            direction_path = resolve_directions_path(
                case_dir=case_dir,
                location_mode=tooth_directions_location_mode,
                tooth_directions_dir_name=tooth_directions_dir_name,
                tooth_directions_filename=tooth_directions_filename,
            )
            if direction_path is None and bool(tooth_directions_required):
                missing_directions.append(rel_case_id)
                continue
        records.append(
            InputCaseRecord(
                case_id=rel_case_id, xyz_dir=xyz_dir, directions_path=direction_path
            )
        )

    if missing_directions and bool(tooth_directions_required):
        preview = ", ".join(missing_directions[:5])
        tail = (
            ""
            if len(missing_directions) <= 5
            else f" ... (+{len(missing_directions)-5} more)"
        )
        raise FileNotFoundError(
            "Direction JSON is required but missing for discovered inference cases. "
            f"filename={tooth_directions_filename}, examples=[{preview}]{tail}"
        )

    records = sorted(records, key=lambda r: r.case_id)
    if max_cases is not None and max_cases > 0:
        records = records[:max_cases]
    return records


class ParsedRevisionDataset(Dataset):
    """
    Supervised Reference dataset: input tooth clouds + one selected revision target.

    One dataset item corresponds to one `CaseRecord`:
    - input geometry: `xyz_obs/*.xyz` clouds (parsed per tooth)
    - target transforms: one selected `revision*.json` file

    Processing pipeline per item (`__getitem__`):
    1. Load all available tooth clouds from `rec.xyz_dir`.
    2. Run `preprocess_case(...)` to build fixed-shape model inputs:
       - sampled/centered clouds
       - per-tooth centers
       - tooth presence mask
       - normalization scale/shift metadata
    3. Load revision transforms and convert them into supervision tensors:
       - `target_q` (quaternion per tooth)
       - `target_t` (normalized center-delta target per tooth)
       - `target_tooth_mask` (which teeth have valid target in revision)
    4. Attach case metadata (`case_id`, `revision_name`).

    Tooth id conventions:
    - `tooth_label_ids`: anatomical tooth ids from `preprocess_cfg.tooth_ids_order`
      (for debug/analysis).
    - `tooth_ids`: model slot ids `[0..T-1]` used by tooth-id embedding.

    Missing-data behavior:
    - If a tooth cloud is missing in input, `tooth_mask` is `False`.
    - If a tooth transform is missing in revision JSON, `target_tooth_mask` is `False`
      and default identity/zero targets are kept for that slot.

    Returned dictionary keys (core):
    - Inputs: `sampled_centered_pcds`, `centers`, `tooth_mask`, `tooth_ids`, `jaw_ids`
    - Targets: `target_q`, `target_t`, `target_tooth_mask`
    - Metadata: `tooth_label_ids`, `case_id`, `revision_name`

    Attributes:
        records: Materialized list of `CaseRecord` used as dataset index space.
        preprocess_cfg: `PreprocessConfig` used by `preprocess_case(...)`.
        tooth_ids_order: Resolved anatomical tooth-id order (for example
            `[1,2,...,32]`) copied from `preprocess_cfg.tooth_ids_order`.
            This defines slot-to-tooth mapping:
            - slot `i` in model tensors corresponds to tooth id `tooth_ids_order[i]`
            - same order is used for input packing and target transform lookup.

    The output is compatible with `train.py::compute_loss_dict`.
    """

    def __init__(
        self,
        records: Sequence[CaseRecord],
        preprocess_cfg: PreprocessConfig,
        use_tooth_directions: bool = False,
        tooth_directions_required: bool = False,
        direction_log_mode: str = "summary",
        tooth_key_aliases: Optional[Sequence[str]] = None,
        occlusal_key_aliases: Optional[Sequence[str]] = None,
        buccal_key_aliases: Optional[Sequence[str]] = None,
        missing_revision_target_policy: str = "identity",
        is_training: bool = False,
        use_mirror_augmentation: bool = False,
        mirror_probability: float = 0.5,
        mirror_seed: int = 42,
        use_target_pose_augmentation: bool = False,
        target_aug_probability: float = 0.0,
        target_aug_rot_deg: float = 10.0,
        target_aug_trans_sigma_mm: float = 0.3,
        target_aug_collision_filter: bool = True,
        target_aug_collision_center_threshold_mm: float = 0.5,
        target_aug_arch_regularize: bool = True,
        target_aug_max_retries: int = 8,
        target_aug_max_arch_shift_mm: float = 2.2,
        target_aug_constraint_mode: str = "simple_center_filter",
        target_aug_arch_reference_mode: str = "target",
        target_aug_gap_threshold_mm: float = 2.35,
        target_aug_max_arch_deviation_mm: float = 2.2,
        target_aug_arch_fit_mode: str = "polyline",
        target_aug_repair_iters: int = 2,
        target_aug_collision_nn_threshold_mm: float = 0.10,
        target_aug_collision_max_points_per_tooth: int = 128,
        use_locked_teeth_augmentation: bool = False,
        locked_aug_probability: float = 0.0,
        locked_aug_order: str = "after_target_aug",
        locked_aug_max_teeth: int = 3,
        locked_aug_count_mode: str = "max_teeth",
        locked_aug_count_probs: Sequence[float] = (0.50, 0.30, 0.20),
        locked_aug_bridge_probability: float = 0.20,
        locked_aug_bridge_count_probs: Sequence[float] = (0.0, 0.60, 0.40),
        locked_aug_sampling_mode: str = "uniform",
        locked_aug_jaw_sampling_mode: str = "any",
        locked_aug_upper_probability: float = 0.50,
        locked_aug_anterior_sampling_weight: float = 0.25,
        locked_aug_premolar_sampling_weight: float = 1.25,
        locked_aug_molar_sampling_weight: float = 2.0,
        locked_aug_motion_filter: str = "medium_motion",
        locked_aug_low_motion_probability: float = 0.50,
        locked_aug_medium_motion_probability: float = 0.33,
        locked_aug_mixed_medium_excludes_low: bool = True,
        locked_aug_mixed_fallback_to_medium: bool = True,
        locked_aug_low_motion_shift_mm: float = 0.2,
        locked_aug_low_motion_rot_deg: float = 2.0,
        locked_aug_medium_motion_shift_mm: float = 2.0,
        locked_aug_medium_motion_rot_deg: float = 15.0,
        locked_aug_strong_motion_shift_mm: float = 1.0,
        locked_aug_strong_motion_rot_deg: float = 10.0,
        locked_aug_collision_filter: bool = False,
        locked_aug_anterior_ids_upper: Sequence[int] = (7, 8, 9, 10, 11, 12),
        locked_aug_anterior_ids_lower: Sequence[int] = (23, 24, 25, 26, 27, 28),
        locked_aug_premolar_ids_upper: Sequence[int] = (5, 6, 13, 14),
        locked_aug_premolar_ids_lower: Sequence[int] = (21, 22, 29, 30),
        locked_aug_molar_ids_upper: Sequence[int] = (1, 2, 3, 4, 15, 16),
        locked_aug_molar_ids_lower: Sequence[int] = (17, 18, 19, 20, 31, 32),
    ) -> None:
        """
        Initialize supervised dataset.

        Args:
            records: Discovered supervised case records. Each record points to
                one case input folder (`xyz_dir`) and one selected target
                revision file (`revision_path`).
            preprocess_cfg: Preprocessing configuration that already contains
                resolved `tooth_ids_order`.
                Important: `tooth_ids_order` is treated as required here and is
                validated via `_require_preprocess_tooth_order(...)`.
                Its values are stored into `self.tooth_ids_order` and later used
                to:
                - emit `tooth_label_ids` (anatomical ids)
                - build `tooth_ids` as `[0..T-1]` slot indices
                - map revision transforms by tooth id into model slots.
        """
        self.is_training = bool(is_training)
        self.use_mirror_augmentation = bool(use_mirror_augmentation) and self.is_training
        self.mirror_probability = float(mirror_probability)
        self.mirror_seed = int(mirror_seed)
        self.mirror_epoch = 0
        if self.use_mirror_augmentation:
            validate_mirror_layout(preprocess_cfg)
        self.records = list(records)
        self.preprocess_cfg = preprocess_cfg
        self.tooth_ids_order = _require_preprocess_tooth_order(preprocess_cfg)
        self.use_tooth_directions = bool(use_tooth_directions)
        self.tooth_directions_required = bool(tooth_directions_required)
        self.direction_log_mode = str(direction_log_mode).strip().lower()
        self.tooth_key_aliases = tuple(
            tooth_key_aliases or ("tooth_id", "tooth", "id", "toothId", "name", "label")
        )
        self.occlusal_key_aliases = tuple(
            occlusal_key_aliases
            or (
                "occlusal",
                "occlusal_dir",
                "occlusal_direction",
                "occlusalVector",
                "occlusal_vector",
            )
        )
        self.buccal_key_aliases = tuple(
            buccal_key_aliases
            or (
                "buccal",
                "buccal_dir",
                "buccal_direction",
                "buccalVector",
                "buccal_vector",
            )
        )
        self.missing_revision_target_policy = (
            str(missing_revision_target_policy).strip().lower()
        )
        self.use_target_pose_augmentation = bool(use_target_pose_augmentation)
        self.target_aug_probability = float(target_aug_probability)
        self.target_aug_rot_deg = float(target_aug_rot_deg)
        self.target_aug_trans_sigma_mm = float(target_aug_trans_sigma_mm)
        self.target_aug_collision_filter = bool(target_aug_collision_filter)
        self.target_aug_collision_center_threshold_mm = float(
            target_aug_collision_center_threshold_mm
        )
        self.target_aug_arch_regularize = bool(target_aug_arch_regularize)
        self.target_aug_max_retries = int(target_aug_max_retries)
        self.target_aug_max_arch_shift_mm = float(target_aug_max_arch_shift_mm)
        self.target_aug_constraint_mode = str(target_aug_constraint_mode).strip().lower()
        self.target_aug_arch_reference_mode = str(target_aug_arch_reference_mode).strip().lower()
        self.target_aug_gap_threshold_mm = float(target_aug_gap_threshold_mm)
        self.target_aug_max_arch_deviation_mm = float(target_aug_max_arch_deviation_mm)
        self.target_aug_arch_fit_mode = str(target_aug_arch_fit_mode).strip().lower()
        self.target_aug_repair_iters = int(target_aug_repair_iters)
        self.target_aug_collision_nn_threshold_mm = float(target_aug_collision_nn_threshold_mm)
        self.target_aug_collision_max_points_per_tooth = int(
            target_aug_collision_max_points_per_tooth
        )
        self.use_locked_teeth_augmentation = bool(use_locked_teeth_augmentation)
        self.locked_aug_probability = float(locked_aug_probability)
        self.locked_aug_order = str(locked_aug_order).strip().lower()
        self.locked_aug_max_teeth = int(locked_aug_max_teeth)
        self.locked_aug_count_mode = str(locked_aug_count_mode).strip().lower()
        self.locked_aug_count_probs = tuple(float(v) for v in locked_aug_count_probs)
        self.locked_aug_bridge_probability = float(locked_aug_bridge_probability)
        self.locked_aug_bridge_count_probs = tuple(
            float(v) for v in locked_aug_bridge_count_probs
        )
        self.locked_aug_sampling_mode = str(locked_aug_sampling_mode).strip().lower()
        self.locked_aug_jaw_sampling_mode = str(locked_aug_jaw_sampling_mode).strip().lower()
        self.locked_aug_upper_probability = float(locked_aug_upper_probability)
        self.locked_aug_anterior_sampling_weight = float(locked_aug_anterior_sampling_weight)
        self.locked_aug_premolar_sampling_weight = float(locked_aug_premolar_sampling_weight)
        self.locked_aug_molar_sampling_weight = float(locked_aug_molar_sampling_weight)
        self.locked_aug_motion_filter = str(locked_aug_motion_filter).strip().lower()
        self.locked_aug_low_motion_probability = float(locked_aug_low_motion_probability)
        self.locked_aug_medium_motion_probability = float(
            locked_aug_medium_motion_probability
        )
        self.locked_aug_mixed_medium_excludes_low = bool(
            locked_aug_mixed_medium_excludes_low
        )
        self.locked_aug_mixed_fallback_to_medium = bool(
            locked_aug_mixed_fallback_to_medium
        )
        self.locked_aug_low_motion_shift_mm = float(locked_aug_low_motion_shift_mm)
        self.locked_aug_low_motion_rot_deg = float(locked_aug_low_motion_rot_deg)
        self.locked_aug_medium_motion_shift_mm = float(locked_aug_medium_motion_shift_mm)
        self.locked_aug_medium_motion_rot_deg = float(locked_aug_medium_motion_rot_deg)
        self.locked_aug_strong_motion_shift_mm = float(locked_aug_strong_motion_shift_mm)
        self.locked_aug_strong_motion_rot_deg = float(locked_aug_strong_motion_rot_deg)
        self.locked_aug_collision_filter = bool(locked_aug_collision_filter)
        self.locked_aug_zone_ids = {
            "anterior": tuple(locked_aug_anterior_ids_upper)
            + tuple(locked_aug_anterior_ids_lower),
            "premolar": tuple(locked_aug_premolar_ids_upper)
            + tuple(locked_aug_premolar_ids_lower),
            "molar": tuple(locked_aug_molar_ids_upper) + tuple(locked_aug_molar_ids_lower),
            "upper": tuple(range(0, len(self.tooth_ids_order) // 2)),
            "lower": tuple(range(len(self.tooth_ids_order) // 2, len(self.tooth_ids_order))),
        }
        if self.missing_revision_target_policy not in {"ignore", "identity", "error"}:
            raise ValueError(
                "missing_revision_target_policy must be one of ignore|identity|error, "
                f"got {missing_revision_target_policy}"
            )
        if self.direction_log_mode not in {"summary", "detailed", "off"}:
            raise ValueError(
                "direction_log_mode must be one of summary|detailed|off, "
                f"got {direction_log_mode}"
            )
        self._direction_logged_case_ids: set[str] = set()

    def __len__(self) -> int:
        """Return number of supervised cases in dataset."""
        return len(self.records)

    def set_epoch(self, epoch: int) -> None:
        self.mirror_epoch = int(epoch)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor | str]:
        """
        Build one supervised training sample by index.

        Args:
            index: Zero-based dataset index.

        Returns:
            Dictionary with model inputs, supervision targets, and metadata.

            Input keys from `preprocess_case(...)`:
            - `sampled_centered_pcds` (`float32`, `(T, P, 3)`):
              per-tooth sampled cloud, tooth-centered and case-normalized.
            - `centers` (`float32`, `(T, 3)`):
              per-tooth centers in normalized coordinate system.
            - `tooth_mask` (`bool`, `(T,)`):
              `True` where input tooth cloud exists in `xyz_obs`.
            - `jaw_ids` (`long`, `(T,)`):
              jaw slot id per tooth slot (default convention from preprocessing).
            - `normalization_scale_xyz` (`float32`, `(3,)`):
              axis-wise scale used for case normalization.
            - `normalization_shift` (`float32`, `(3,)`):
              axis-wise shift used for case normalization.

            Additional input-id keys:
            - `tooth_label_ids` (`long`, `(T,)`):
              anatomical tooth ids in slot order (`self.tooth_ids_order`).
            - `tooth_ids` (`long`, `(T,)`):
              model slot ids `[0..T-1]` for embedding lookup.

            Target keys (built from `revision*.json`):
            - `target_q` (`float32`, `(T, 4)`):
              target rotation quaternion `(w, x, y, z)` per slot.
            - `target_t` (`float32`, `(T, 3)`):
              target center delta in normalized coordinates per slot.
            - `target_tooth_mask` (`bool`, `(T,)`):
              `True` where revision contains valid transform for that tooth.

            Metadata keys:
            - `case_id` (`str`): case identifier relative to dataset root.
            - `revision_name` (`str`): selected revision filename
              (for example `revision1.json`).
        """
        rec = self.records[index]
        raw_teeth = _load_xyz_teeth(rec.xyz_dir)

        # Build model input tensors from parsed clouds.
        item = preprocess_case(
            raw_teeth=raw_teeth,
            cfg=self.preprocess_cfg,
        )
        # Model tooth-id embedding expects 0-based slot indices [0..T-1].
        # Keep original anatomical ids (for debug/analysis) in a separate field.
        item["tooth_label_ids"] = torch.as_tensor(
            self.tooth_ids_order, dtype=torch.long
        )
        item["tooth_ids"] = torch.arange(len(self.tooth_ids_order), dtype=torch.long)
        occ_dirs, buc_dirs, direction_stats = _resolve_case_direction_tensors(
            case_id=rec.case_id,
            directions_path=rec.directions_path,
            tooth_ids_order=self.tooth_ids_order,
            tooth_mask=item["tooth_mask"],
            normalization_scale_xyz=item["normalization_scale_xyz"],
            preprocess_cfg=self.preprocess_cfg,
            use_tooth_directions=self.use_tooth_directions,
            tooth_directions_required=self.tooth_directions_required,
            tooth_key_aliases=self.tooth_key_aliases,
            occlusal_key_aliases=self.occlusal_key_aliases,
            buccal_key_aliases=self.buccal_key_aliases,
            direction_log_mode=self.direction_log_mode,
            logged_case_ids=self._direction_logged_case_ids,
        )
        item["occlusal_dirs"] = occ_dirs
        item["buccal_dirs"] = buc_dirs
        item["direction_case_sanitized"] = torch.tensor(
            direction_stats["case_sanitized"], dtype=torch.long
        )
        item["direction_case_normalized"] = torch.tensor(
            direction_stats["case_normalized"], dtype=torch.long
        )
        item["direction_case_repaired"] = torch.tensor(
            direction_stats["case_repaired"], dtype=torch.long
        )
        item["direction_case_zeroed"] = torch.tensor(
            direction_stats["case_zeroed"], dtype=torch.long
        )
        item["direction_teeth_sanitized"] = torch.tensor(
            direction_stats["changed_slots"], dtype=torch.long
        )
        item["direction_teeth_normalized"] = torch.tensor(
            direction_stats["normalized_slots"], dtype=torch.long
        )
        item["direction_teeth_repaired"] = torch.tensor(
            direction_stats["repaired_slots"], dtype=torch.long
        )
        item["direction_teeth_zeroed"] = torch.tensor(
            direction_stats["newly_zeroed_pairs"], dtype=torch.long
        )

        # Load selected revision transforms.
        xf_map = _load_revision_xf(rec.revision_path)

        num_teeth = len(self.tooth_ids_order)
        target_q = torch.zeros((num_teeth, 4), dtype=torch.float32)
        target_q[:, 0] = 1.0  # Identity quaternion default.
        target_t = torch.zeros((num_teeth, 3), dtype=torch.float32)
        target_tooth_mask = torch.zeros((num_teeth,), dtype=torch.bool)

        # Reconstruct raw input centers from normalized centers:
        # center_raw = center_norm * scale + shift
        centers_norm = item["centers"]
        shift = item["normalization_shift"]
        scale_xyz = item["normalization_scale_xyz"]
        centers_raw = centers_norm * scale_xyz.view(1, 3) + shift.view(1, 3)
        input_tooth_mask = item["tooth_mask"].bool()

        for slot, tooth_id in enumerate(self.tooth_ids_order):
            xf = xf_map.get(int(tooth_id))
            if xf is None:
                if not bool(input_tooth_mask[slot].item()):
                    continue
                if self.missing_revision_target_policy == "ignore":
                    continue
                if self.missing_revision_target_policy == "error":
                    raise ValueError(
                        "Missing revision transform for input-present tooth: "
                        f"case={rec.case_id}, revision={rec.revision_path.name}, tooth_id={int(tooth_id)}"
                    )
                # identity policy: keep default identity quaternion / zero translation and supervise this slot
                target_tooth_mask[slot] = True
                continue
            r, b = xf
            # Convert rotation matrix -> quaternion in (w, x, y, z).
            q = matrix_to_quaternion(r.unsqueeze(0)).squeeze(0)

            # Revision transform is defined in world coordinates:
            # p_out = R * p_in + b
            # For centered local tooth cloud x = p_in - center_in:
            # p_out = R*x + (R*center_in + b)
            center_in_raw = centers_raw[slot]
            center_out_raw = r @ center_in_raw + b
            # Translation target is center delta in normalized space:
            # delta_norm = (center_out_raw - center_in_raw) / scale_xyz
            # Shift cancels out because this is a difference.
            center_delta_norm = (center_out_raw - center_in_raw) / scale_xyz

            target_q[slot] = q
            target_t[slot] = center_delta_norm
            target_tooth_mask[slot] = True

        item["target_q"] = target_q
        item["target_t"] = target_t
        item["target_tooth_mask"] = target_tooth_mask
        applied = should_mirror(enabled=self.use_mirror_augmentation,
            probability=self.mirror_probability, seed=self.mirror_seed,
            epoch=self.mirror_epoch, case_id=rec.case_id, revision_name=rec.revision_path.name)
        if applied:
            item = mirror_item(item)
        item["mirror_applied"] = torch.tensor(int(applied), dtype=torch.long)
        preselected_locked_mask: torch.Tensor | None = None
        if (
            self.use_locked_teeth_augmentation
            and self.locked_aug_order == "preselect_before_target_aug"
        ):
            # In preselect mode an empty preselection is still a real decision:
            # do not fall back to after-target random locked selection later.
            preselected_locked_mask = torch.zeros_like(item["tooth_mask"], dtype=torch.bool)
            item = _preselect_locked_teeth_for_augmentation(
                item,
                probability=self.locked_aug_probability,
                max_teeth=self.locked_aug_max_teeth,
                bridge_probability=self.locked_aug_bridge_probability,
                count_mode=self.locked_aug_count_mode,
                count_probs=self.locked_aug_count_probs,
                bridge_count_probs=self.locked_aug_bridge_count_probs,
                sampling_mode=self.locked_aug_sampling_mode,
                jaw_sampling_mode=self.locked_aug_jaw_sampling_mode,
                upper_probability=self.locked_aug_upper_probability,
                anterior_weight=self.locked_aug_anterior_sampling_weight,
                premolar_weight=self.locked_aug_premolar_sampling_weight,
                molar_weight=self.locked_aug_molar_sampling_weight,
                motion_filter=self.locked_aug_motion_filter,
                low_motion_probability=self.locked_aug_low_motion_probability,
                medium_motion_probability=self.locked_aug_medium_motion_probability,
                mixed_medium_excludes_low=self.locked_aug_mixed_medium_excludes_low,
                mixed_fallback_to_medium=self.locked_aug_mixed_fallback_to_medium,
                low_shift_mm=self.locked_aug_low_motion_shift_mm,
                low_rot_deg=self.locked_aug_low_motion_rot_deg,
                medium_shift_mm=self.locked_aug_medium_motion_shift_mm,
                medium_rot_deg=self.locked_aug_medium_motion_rot_deg,
                strong_shift_mm=self.locked_aug_strong_motion_shift_mm,
                strong_rot_deg=self.locked_aug_strong_motion_rot_deg,
                zone_ids=self.locked_aug_zone_ids,
            )
            mask = item.get("locked_teeth_mask", None)
            if torch.is_tensor(mask):
                preselected_locked_mask = mask.bool()
        if self.use_target_pose_augmentation:
            item = _apply_target_pose_augmentation(
                item,
                probability=self.target_aug_probability,
                rot_deg=self.target_aug_rot_deg,
                trans_sigma_mm=self.target_aug_trans_sigma_mm,
                collision_filter=self.target_aug_collision_filter,
                collision_center_threshold_mm=self.target_aug_collision_center_threshold_mm,
                arch_regularize=self.target_aug_arch_regularize,
                max_retries=self.target_aug_max_retries,
                max_arch_shift_mm=self.target_aug_max_arch_shift_mm,
                constraint_mode=self.target_aug_constraint_mode,
                arch_reference_mode=self.target_aug_arch_reference_mode,
                gap_threshold_mm=self.target_aug_gap_threshold_mm,
                max_arch_deviation_mm=self.target_aug_max_arch_deviation_mm,
                repair_iters=self.target_aug_repair_iters,
                collision_nn_threshold_mm=self.target_aug_collision_nn_threshold_mm,
                collision_max_points_per_tooth=self.target_aug_collision_max_points_per_tooth,
                locked_exclude_mask=preselected_locked_mask,
            )
        else:
            _init_target_aug_stats(item)
            _compute_anterior_peak_indices(item)
        if self.use_locked_teeth_augmentation:
            item = _apply_locked_teeth_augmentation(
                item,
                probability=self.locked_aug_probability,
                max_teeth=self.locked_aug_max_teeth,
                bridge_probability=self.locked_aug_bridge_probability,
                count_mode=self.locked_aug_count_mode,
                count_probs=self.locked_aug_count_probs,
                bridge_count_probs=self.locked_aug_bridge_count_probs,
                sampling_mode=self.locked_aug_sampling_mode,
                jaw_sampling_mode=self.locked_aug_jaw_sampling_mode,
                upper_probability=self.locked_aug_upper_probability,
                anterior_weight=self.locked_aug_anterior_sampling_weight,
                premolar_weight=self.locked_aug_premolar_sampling_weight,
                molar_weight=self.locked_aug_molar_sampling_weight,
                motion_filter=self.locked_aug_motion_filter,
                low_motion_probability=self.locked_aug_low_motion_probability,
                medium_motion_probability=self.locked_aug_medium_motion_probability,
                mixed_medium_excludes_low=self.locked_aug_mixed_medium_excludes_low,
                mixed_fallback_to_medium=self.locked_aug_mixed_fallback_to_medium,
                low_shift_mm=self.locked_aug_low_motion_shift_mm,
                low_rot_deg=self.locked_aug_low_motion_rot_deg,
                medium_shift_mm=self.locked_aug_medium_motion_shift_mm,
                medium_rot_deg=self.locked_aug_medium_motion_rot_deg,
                strong_shift_mm=self.locked_aug_strong_motion_shift_mm,
                strong_rot_deg=self.locked_aug_strong_motion_rot_deg,
                zone_ids=self.locked_aug_zone_ids,
                preselected_locked_mask=preselected_locked_mask,
                initialize_stats=not (
                    self.locked_aug_order == "preselect_before_target_aug"
                ),
            )
            _compute_anterior_peak_indices(item)
        else:
            _init_locked_aug_stats(item)
        item["case_id"] = rec.case_id
        item["revision_name"] = rec.revision_path.name
        return item


class ParsedInputDataset(Dataset):
    """
    Input-only Reference dataset for real inference without ground truth.

    Each dataset item corresponds to one `InputCaseRecord` and contains only
    model-ready input tensors produced by `preprocess_case(...)`.

    Per-item pipeline:
    1. Load all available tooth clouds from `xyz_dir`.
    2. Run `preprocess_case(...)` with configured sampling/centering/normalization.
    3. Attach two tooth-id views:
       - `tooth_ids`: model slot ids `[0..T-1]` for embeddings
       - `tooth_label_ids`: original anatomical ids from `tooth_ids_order`
    4. Attach `case_id` metadata.

    Returned dictionary (core keys):
    - `sampled_centered_pcds`, `centers`, `tooth_mask`, `jaw_ids`
    - `normalization_scale_xyz`, `normalization_shift`
    - `tooth_ids`, `tooth_label_ids`, `case_id`

    Attributes:
        records: Materialized list of `InputCaseRecord` used as dataset index space.
        preprocess_cfg: `PreprocessConfig` used by `preprocess_case(...)`.
        tooth_ids_order: Resolved anatomical tooth-id order copied from
            `preprocess_cfg.tooth_ids_order`. Defines slot-to-tooth mapping
            during inference output assembly.

    This dataset is used by `build_inference_loader(...)`.
    """

    def __init__(
        self,
        records: Sequence[InputCaseRecord],
        preprocess_cfg: PreprocessConfig,
        use_tooth_directions: bool = False,
        tooth_directions_required: bool = False,
        direction_log_mode: str = "summary",
        tooth_key_aliases: Optional[Sequence[str]] = None,
        occlusal_key_aliases: Optional[Sequence[str]] = None,
        buccal_key_aliases: Optional[Sequence[str]] = None,
    ) -> None:
        """
        Initialize input-only dataset for real inference.

        Args:
            records: Discovered input-only case records (no revision targets).
            preprocess_cfg: Preprocessing configuration with resolved
                `tooth_ids_order`.
                The order is validated and saved to `self.tooth_ids_order` so
                inference outputs keep consistent slot semantics:
                - slot ids `0..T-1` for model
                - anatomical ids from `tooth_ids_order` for interpretation.
        """
        self.records = list(records)
        self.preprocess_cfg = preprocess_cfg
        self.tooth_ids_order = _require_preprocess_tooth_order(preprocess_cfg)
        self.use_tooth_directions = bool(use_tooth_directions)
        self.tooth_directions_required = bool(tooth_directions_required)
        self.direction_log_mode = str(direction_log_mode).strip().lower()
        self.tooth_key_aliases = tuple(
            tooth_key_aliases or ("tooth_id", "tooth", "id", "toothId", "name", "label")
        )
        self.occlusal_key_aliases = tuple(
            occlusal_key_aliases
            or (
                "occlusal",
                "occlusal_dir",
                "occlusal_direction",
                "occlusalVector",
                "occlusal_vector",
            )
        )
        self.buccal_key_aliases = tuple(
            buccal_key_aliases
            or (
                "buccal",
                "buccal_dir",
                "buccal_direction",
                "buccalVector",
                "buccal_vector",
            )
        )
        if self.direction_log_mode not in {"summary", "detailed", "off"}:
            raise ValueError(
                "direction_log_mode must be one of summary|detailed|off, "
                f"got {direction_log_mode}"
            )
        self._direction_logged_case_ids: set[str] = set()

    def __len__(self) -> int:
        """Return number of inference cases in dataset."""
        return len(self.records)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor | str]:
        """
        Build one inference sample by index.

        Args:
            index: Zero-based dataset index.

        Returns:
            Dictionary with model input tensors and metadata.

            Input keys from `preprocess_case(...)`:
            - `sampled_centered_pcds` (`float32`, `(T, P, 3)`):
              per-tooth sampled cloud, tooth-centered and case-normalized.
            - `centers` (`float32`, `(T, 3)`):
              per-tooth centers in normalized coordinate system.
            - `tooth_mask` (`bool`, `(T,)`):
              `True` where input tooth cloud exists in `xyz_obs`.
            - `jaw_ids` (`long`, `(T,)`):
              jaw slot id per tooth slot (default convention from preprocessing).
            - `normalization_scale_xyz` (`float32`, `(3,)`):
              axis-wise scale used for case normalization.
            - `normalization_shift` (`float32`, `(3,)`):
              axis-wise shift used for case normalization.

            Additional id/meta keys:
            - `tooth_label_ids` (`long`, `(T,)`):
              anatomical tooth ids in slot order (`self.tooth_ids_order`).
            - `tooth_ids` (`long`, `(T,)`):
              model slot ids `[0..T-1]` for embedding lookup.
            - `case_id` (`str`): case identifier relative to dataset root.
        """
        rec = self.records[index]
        raw_teeth = _load_xyz_teeth(rec.xyz_dir)
        item = preprocess_case(
            raw_teeth=raw_teeth,
            cfg=self.preprocess_cfg,
        )
        # Keep model ids 0-based for embedding, preserve anatomical ids separately.
        item["tooth_label_ids"] = torch.as_tensor(
            self.tooth_ids_order, dtype=torch.long
        )
        item["tooth_ids"] = torch.arange(len(self.tooth_ids_order), dtype=torch.long)
        occ_dirs, buc_dirs, direction_stats = _resolve_case_direction_tensors(
            case_id=rec.case_id,
            directions_path=rec.directions_path,
            tooth_ids_order=self.tooth_ids_order,
            tooth_mask=item["tooth_mask"],
            normalization_scale_xyz=item["normalization_scale_xyz"],
            preprocess_cfg=self.preprocess_cfg,
            use_tooth_directions=self.use_tooth_directions,
            tooth_directions_required=self.tooth_directions_required,
            tooth_key_aliases=self.tooth_key_aliases,
            occlusal_key_aliases=self.occlusal_key_aliases,
            buccal_key_aliases=self.buccal_key_aliases,
            direction_log_mode=self.direction_log_mode,
            logged_case_ids=self._direction_logged_case_ids,
        )
        item["occlusal_dirs"] = occ_dirs
        item["buccal_dirs"] = buc_dirs
        item["direction_case_sanitized"] = torch.tensor(
            direction_stats["case_sanitized"], dtype=torch.long
        )
        item["direction_case_normalized"] = torch.tensor(
            direction_stats["case_normalized"], dtype=torch.long
        )
        item["direction_case_repaired"] = torch.tensor(
            direction_stats["case_repaired"], dtype=torch.long
        )
        item["direction_case_zeroed"] = torch.tensor(
            direction_stats["case_zeroed"], dtype=torch.long
        )
        item["direction_teeth_sanitized"] = torch.tensor(
            direction_stats["changed_slots"], dtype=torch.long
        )
        item["direction_teeth_normalized"] = torch.tensor(
            direction_stats["normalized_slots"], dtype=torch.long
        )
        item["direction_teeth_repaired"] = torch.tensor(
            direction_stats["repaired_slots"], dtype=torch.long
        )
        item["direction_teeth_zeroed"] = torch.tensor(
            direction_stats["newly_zeroed_pairs"], dtype=torch.long
        )
        item["case_id"] = rec.case_id
        return item


def _load_precomputed_sample(
    sample_path: Path,
) -> tuple[Dict[str, object], Dict[str, object]]:
    """
    Load one precomputed sample payload from disk.

    Supported payload layouts:
    - {"sample": {...}, "meta": {...}}  (preferred)
    - {...} (legacy: sample dict only)

    Args:
        sample_path: Path to `.pt` file.

    Returns:
        Tuple `(sample_dict, meta_dict)` where:
        - `sample_dict`: model-ready tensors/metadata fields used by datasets
        - `meta_dict`: auxiliary metadata (for example `preprocess_hash`)

    Raises:
        ValueError: If loaded payload does not contain a dictionary sample.

    Notes:
        This helper does not enforce any key schema in `sample_dict`.
        Schema checks are performed by downstream consumers (`__getitem__` and
        training/inference pipelines).
    """
    payload = torch.load(sample_path, map_location="cpu")
    if isinstance(payload, dict) and "sample" in payload:
        sample = payload.get("sample", {})
        meta = payload.get("meta", {})
    else:
        sample = payload
        meta = {}

    if not isinstance(sample, dict):
        raise ValueError(f"Invalid precomputed sample in {sample_path}: expected dict")
    if not isinstance(meta, dict):
        meta = {}
    return dict(sample), dict(meta)


def _validate_precomputed_direction_schema(
    *,
    case_id: str,
    sample_path: Path,
    sample: Mapping[str, object],
    meta: Mapping[str, object],
    use_tooth_directions: bool,
    expected_missing_revision_target_policy: str,
) -> None:
    """
    Validate direction-related keys/metadata for precomputed samples.
    """
    expected_policy = str(expected_missing_revision_target_policy).strip().lower()
    sample_policy = str(meta.get("missing_revision_target_policy", "")).strip().lower()
    if sample_policy != expected_policy:
        raise ValueError(
            "Precomputed sample missing-revision policy mismatch: "
            f"case={case_id}, file={sample_path}, policy={sample_policy}, "
            f"expected={expected_policy}. Recompute precomputed dataset."
        )
    if not bool(use_tooth_directions):
        return
    missing = [k for k in ("occlusal_dirs", "buccal_dirs") if k not in sample]
    if missing:
        missing_str = ", ".join(missing)
        raise ValueError(
            "Precomputed sample is missing direction tensors required by current config. "
            f"case={case_id}, file={sample_path}, missing=[{missing_str}]. "
            "Recompute precomputed dataset with direction features enabled."
        )
    schema_version = str(meta.get("sample_schema_version", ""))
    if schema_version != DIRECTION_SAMPLE_SCHEMA_VERSION:
        raise ValueError(
            "Precomputed sample direction schema mismatch: "
            f"case={case_id}, file={sample_path}, schema={schema_version}, "
            f"expected={DIRECTION_SAMPLE_SCHEMA_VERSION}. Recompute precomputed dataset."
        )


class PrecomputedRevisionDataset(Dataset):
    """
    Dataset over precomputed supervised samples (`.pt` payloads).

    Each item returns model-ready tensors equivalent to
    `ParsedRevisionDataset.__getitem__`, but loaded directly from cached files
    without running raw parsing/FPS/normalization on-the-fly.

    Expected sample content (core keys):
    - inputs: `sampled_centered_pcds`, `centers`, `tooth_mask`, `tooth_ids`, `jaw_ids`
    - normalization: `normalization_scale_xyz`, `normalization_shift`
    - targets: `target_q`, `target_t`, `target_tooth_mask`
    - optional metadata: `tooth_label_ids`, `case_id`, `revision_name`

    Hash-check behavior:
    - if `enforce_preprocess_hash=True` and `expected_preprocess_hash` is set,
      `meta.preprocess_hash` in sample must match expected value.
    - mismatch raises `ValueError` immediately to avoid silent train/data drift.
    """

    def __init__(
        self,
        records: Sequence[PrecomputedRecord],
        expected_preprocess_hash: Optional[str] = None,
        enforce_preprocess_hash: bool = True,
        use_tooth_directions: bool = False,
        missing_revision_target_policy: str = "identity",
    ) -> None:
        """
        Initialize precomputed supervised dataset.

        Args:
            records: Sequence of precomputed sample descriptors.
            expected_preprocess_hash: Optional hash expected by current runtime.
                Usually derived from current `PreprocessConfig`.
            enforce_preprocess_hash: Whether to validate sample hash against
                `expected_preprocess_hash`.
        """
        self.records = list(records)
        self.expected_preprocess_hash = expected_preprocess_hash
        self.enforce_preprocess_hash = enforce_preprocess_hash
        self.use_tooth_directions = bool(use_tooth_directions)
        self.missing_revision_target_policy = (
            str(missing_revision_target_policy).strip().lower()
        )

    def __len__(self) -> int:
        """Return number of precomputed supervised samples."""
        return len(self.records)

    def __getitem__(self, index: int) -> Dict[str, object]:
        """
        Load one precomputed supervised sample by index.

        Args:
            index: Zero-based dataset index.

        Returns:
            Dictionary with model inputs, targets, and case metadata.
            Guaranteed additions:
            - `case_id`: taken from `PrecomputedRecord.case_id`
            - `revision_name`: taken from `PrecomputedRecord.revision_name`

        Raises:
            ValueError: If preprocess hash validation is enabled and sample hash
                does not match `expected_preprocess_hash`.
        """
        rec = self.records[index]
        sample, meta = _load_precomputed_sample(rec.sample_path)

        if self.enforce_preprocess_hash and self.expected_preprocess_hash is not None:
            actual = meta.get("preprocess_hash", None)
            if actual != self.expected_preprocess_hash:
                raise ValueError(
                    "Precomputed sample hash mismatch: "
                    f"case={rec.case_id}, file={rec.sample_path}, "
                    f"expected={self.expected_preprocess_hash}, actual={actual}"
                )
        _validate_precomputed_direction_schema(
            case_id=rec.case_id,
            sample_path=rec.sample_path,
            sample=sample,
            meta=meta,
            use_tooth_directions=self.use_tooth_directions,
            expected_missing_revision_target_policy=self.missing_revision_target_policy,
        )

        sample["case_id"] = rec.case_id
        sample["revision_name"] = rec.revision_name
        return sample


class PrecomputedInputDataset(Dataset):
    """
    Input-only view over precomputed samples.

    This dataset is used for inference without ground-truth targets.
    It loads cached samples and drops target-only keys so output schema matches
    `ParsedInputDataset`.

    Removed keys:
    - `target_q`
    - `target_t`
    - `target_tooth_mask`
    - `revision_name`
    """

    _DROP_KEYS = {"target_q", "target_t", "target_tooth_mask", "revision_name"}

    def __init__(
        self,
        records: Sequence[PrecomputedRecord],
        expected_preprocess_hash: Optional[str] = None,
        enforce_preprocess_hash: bool = True,
        use_tooth_directions: bool = False,
        missing_revision_target_policy: str = "identity",
    ) -> None:
        """
        Initialize precomputed input-only dataset.

        Args:
            records: Sequence of precomputed sample descriptors.
            expected_preprocess_hash: Optional hash expected by current runtime.
            enforce_preprocess_hash: Whether to validate sample hash.
        """
        self.records = list(records)
        self.expected_preprocess_hash = expected_preprocess_hash
        self.enforce_preprocess_hash = enforce_preprocess_hash
        self.use_tooth_directions = bool(use_tooth_directions)
        self.missing_revision_target_policy = (
            str(missing_revision_target_policy).strip().lower()
        )

    def __len__(self) -> int:
        """Return number of precomputed input samples."""
        return len(self.records)

    def __getitem__(self, index: int) -> Dict[str, object]:
        """
        Load one precomputed input sample by index.

        Args:
            index: Zero-based dataset index.

        Returns:
            Dictionary with input tensors and metadata.
            Target-only keys are removed before returning.
            Guaranteed addition:
            - `case_id`: from `PrecomputedRecord.case_id`.

        Raises:
            ValueError: If preprocess hash validation is enabled and sample hash
                does not match `expected_preprocess_hash`.
        """
        rec = self.records[index]
        sample, meta = _load_precomputed_sample(rec.sample_path)

        if self.enforce_preprocess_hash and self.expected_preprocess_hash is not None:
            actual = meta.get("preprocess_hash", None)
            if actual != self.expected_preprocess_hash:
                raise ValueError(
                    "Precomputed sample hash mismatch: "
                    f"case={rec.case_id}, file={rec.sample_path}, "
                    f"expected={self.expected_preprocess_hash}, actual={actual}"
                )
        _validate_precomputed_direction_schema(
            case_id=rec.case_id,
            sample_path=rec.sample_path,
            sample=sample,
            meta=meta,
            use_tooth_directions=self.use_tooth_directions,
            expected_missing_revision_target_policy=self.missing_revision_target_policy,
        )

        for key in self._DROP_KEYS:
            sample.pop(key, None)
        sample["case_id"] = rec.case_id
        return sample


def collate_case_batch(batch: Sequence[Mapping[str, object]]) -> Dict[str, object]:
    """
    Collate list of case dictionaries into one mini-batch dictionary.

    Behavior:
    - tensor fields: stacked along batch dimension (`dim=0`)
    - non-tensor fields (typically strings): converted to python lists

    Args:
        batch: Sequence of per-item mappings returned by dataset `__getitem__`.
            All items are expected to share the same key set and tensor shapes.

    Returns:
        Dictionary with same keys as individual items:
        - tensors become batched tensors `(B, ...)`
        - non-tensors become `list[...]` with length `B`

    Raises:
        ValueError: If `batch` is empty.
    """
    if len(batch) == 0:
        raise ValueError("Cannot collate empty batch")

    out: Dict[str, object] = {}
    keys = batch[0].keys()
    for key in keys:
        values = [sample[key] for sample in batch]
        if torch.is_tensor(values[0]):
            out[key] = torch.stack(values, dim=0)
        else:
            out[key] = list(values)
    return out


RecordT = TypeVar("RecordT")
DIRECTION_SAMPLE_SCHEMA_VERSION = "direction_features.v1"


def _split_records(
    records: Sequence[RecordT],
    val_fraction: float,
    seed: int,
) -> Tuple[List[RecordT], List[RecordT]]:
    """
    Deterministically split discovered records into train/validation subsets.

    Split rules:
    - if `len(records) <= 1` or `val_fraction <= 0`, validation set is empty
    - otherwise `val_count = round(len(records) * val_fraction)`
    - `val_count` is clamped to `[1, len(records)-1]`
    - random selection is deterministic due to `seed`

    Args:
        records: Source list/sequence of discovered records.
        val_fraction: Fraction of samples to allocate to validation.
        seed: Random seed used for deterministic permutation.

    Returns:
        Tuple `(train_records, val_records)` with the same record type.
    """
    records = list(records)
    if len(records) <= 1 or val_fraction <= 0.0:
        return records, []

    val_count = int(round(len(records) * val_fraction))
    val_count = max(1, min(val_count, len(records) - 1))

    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(records), generator=g).tolist()
    val_idx = set(perm[:val_count])

    train_records = [r for i, r in enumerate(records) if i not in val_idx]
    val_records = [r for i, r in enumerate(records) if i in val_idx]
    return train_records, val_records


def _resolve_preprocess_tooth_order(module_cfg: ModuleConfig) -> List[int]:
    """
    Resolve tooth slot order used consistently by preprocessing and datasets.

    Resolution strategy:
    1. If `module_cfg.preprocessing.tooth_ids_order` is explicitly set,
       use it as-is.
    2. Otherwise build Reference default `[1, 2, ..., num_teeth]`.

    Args:
        module_cfg: Full module config loaded from YAML.

    Returns:
        List of anatomical tooth ids with length `num_teeth`.

    Notes:
        This mapping defines how model slot index `slot` corresponds to
        anatomical tooth id `tooth_id` in datasets and target assembly.
    """
    if module_cfg.preprocessing.tooth_ids_order is not None:
        return list(module_cfg.preprocessing.tooth_ids_order)
    return list(range(1, module_cfg.preprocessing.num_teeth + 1))


def _require_preprocess_tooth_order(preprocess_cfg: PreprocessConfig) -> List[int]:
    """
    Validate and return `tooth_ids_order` from preprocessing config.

    In this project the order is injected before dataset construction and then
    treated as required during runtime.

    Args:
        preprocess_cfg: Prepared preprocessing config.

    Returns:
        Validated tooth id order list.

    Raises:
        ValueError: If `tooth_ids_order` is missing or has wrong length.
    """
    if preprocess_cfg.tooth_ids_order is None:
        raise ValueError("preprocess_cfg.tooth_ids_order must be set")
    tooth_ids_order = list(preprocess_cfg.tooth_ids_order)
    if len(tooth_ids_order) != preprocess_cfg.num_teeth:
        raise ValueError(
            "tooth_ids_order length must match preprocessing.num_teeth: "
            f"{len(tooth_ids_order)} vs {preprocess_cfg.num_teeth}"
        )
    return tooth_ids_order


def build_direction_hash_payload(module_cfg: ModuleConfig) -> Dict[str, object]:
    """
    Build deterministic payload for direction-related schema/hash checks.
    """
    return {
        "use_tooth_directions": bool(module_cfg.dataset.use_tooth_directions),
        "xyz_location_mode": str(module_cfg.dataset.xyz_location_mode),
        "revision_location_mode": str(module_cfg.dataset.revision_location_mode),
        "tooth_directions_location_mode": str(
            module_cfg.dataset.tooth_directions_location_mode
        ),
        "tooth_directions_dir_name": str(module_cfg.dataset.tooth_directions_dir_name),
        "tooth_directions_filename": str(module_cfg.dataset.tooth_directions_filename),
        "tooth_directions_required": bool(module_cfg.dataset.tooth_directions_required),
        "missing_revision_target_policy": str(
            module_cfg.dataset.missing_revision_target_policy
        ),
        "tooth_direction_tooth_key_aliases": list(
            module_cfg.dataset.tooth_direction_tooth_key_aliases
        ),
        "tooth_direction_occlusal_key_aliases": list(
            module_cfg.dataset.tooth_direction_occlusal_key_aliases
        ),
        "tooth_direction_buccal_key_aliases": list(
            module_cfg.dataset.tooth_direction_buccal_key_aliases
        ),
        "direction_orthonorm_mode": str(
            module_cfg.preprocessing.direction_orthonorm_mode
        ),
        "direction_unit_norm": bool(module_cfg.preprocessing.direction_unit_norm),
        "direction_eps_norm": float(module_cfg.preprocessing.direction_eps_norm),
        "direction_eps_orth": float(module_cfg.preprocessing.direction_eps_orth),
        "direction_on_fail": str(module_cfg.preprocessing.direction_on_fail),
        "direction_anisotropic_policy": str(
            module_cfg.preprocessing.direction_anisotropic_policy
        ),
    }


def compute_preprocess_hash(
    preprocess_cfg: PreprocessConfig,
    *,
    direction_hash_payload: Optional[Mapping[str, object]] = None,
) -> str:
    """
    Compute stable hash for preprocessing settings.

    The hash is stored in precomputed sample metadata and used to verify that
    runtime preprocessing expectations match cached tensors.

    Args:
        preprocess_cfg: Fully resolved preprocessing config.

    Returns:
        SHA-256 hex digest over normalized preprocessing payload.

    Notes:
        - Hash input is `preprocess_cfg.__dict__` serialized with sorted keys.
        - Training/model/loss/runtime settings are intentionally NOT included.
        - This means changing architecture or optimizer keeps the same hash,
          while changing preprocessing parameters produces a new hash.
    """
    payload = dict(preprocess_cfg.__dict__)
    if direction_hash_payload is not None:
        payload["direction_hash_payload"] = dict(direction_hash_payload)
    # Ensure deterministic JSON order and no non-serializable values.
    text = json.dumps(payload, sort_keys=True, ensure_ascii=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _resolve_preprocess_cfg(module_cfg: ModuleConfig) -> PreprocessConfig:
    """
    Build fully resolved preprocessing config with explicit `tooth_ids_order`.

    Args:
        module_cfg: Full module config loaded from YAML.

    Returns:
        `PreprocessConfig` ready for:
        - raw preprocessing in datasets
        - preprocess hash computation for precomputed validation

    Notes:
        If `tooth_ids_order` is not set in YAML, this helper injects project
        default `[1..num_teeth]` to keep slot semantics explicit and stable.
    """
    tooth_ids_order = _resolve_preprocess_tooth_order(module_cfg)
    preprocess_kwargs = dict(module_cfg.preprocessing_kwargs())
    preprocess_kwargs["tooth_ids_order"] = tooth_ids_order
    return PreprocessConfig(**preprocess_kwargs)


def _validate_delta_center_contract(preprocess_cfg: PreprocessConfig) -> None:
    """
    Validate preprocessing requirements for delta-center translation semantics.

    This v3 pipeline assumes per-tooth centered local point clouds and predicts
    center deltas. With `center_each_tooth=False` the same formulas no longer
    represent local rigid motion correctly.
    """
    if not preprocess_cfg.center_each_tooth:
        raise ValueError(
            "Delta-center translation mode in v3 requires preprocessing.center_each_tooth=true. "
            "Set center_each_tooth=true in config."
        )


def _build_case_hardness_sampler(
    *,
    records: Sequence[CaseRecord] | Sequence[PrecomputedRecord],
    module_cfg: ModuleConfig,
) -> tuple[WeightedRandomSampler, dict[str, object]]:
    """
    Build a train-only sampler that oversamples cases with larger target motion.

    The dataset itself remains unchanged; only the probability of drawing each
    case index changes. Validation loaders intentionally do not use this helper.
    """
    stats: list[CaseHardnessStats] = []
    if module_cfg.dataset.source == "precomputed":
        for record in records:
            if not isinstance(record, PrecomputedRecord):
                raise TypeError(
                    "Expected PrecomputedRecord for precomputed hardness sampler"
                )
            stats.append(_precomputed_case_hardness_stats(record, module_cfg))
    else:
        for record in records:
            if not isinstance(record, CaseRecord):
                raise TypeError("Expected CaseRecord for raw hardness sampler")
            stats.append(_raw_case_hardness_stats(record, module_cfg))

    weights = torch.as_tensor([s.weight for s in stats], dtype=torch.double)
    if weights.numel() == 0:
        raise ValueError("Cannot build case hardness sampler for empty train records.")
    if not torch.isfinite(weights).all() or float(weights.sum().item()) <= 0.0:
        raise ValueError("Case hardness sampler produced invalid weights.")

    sampler = WeightedRandomSampler(
        weights=weights,
        num_samples=int(weights.numel()),
        replacement=True,
    )

    top = sorted(stats, key=lambda s: (s.weight, s.hardness), reverse=True)[:10]
    info = {
        "enabled": True,
        "num_cases": int(len(stats)),
        "weight_min": float(weights.min().item()),
        "weight_mean": float(weights.mean().item()),
        "weight_max": float(weights.max().item()),
        "cases_weight_gt_1": int((weights > 1.0).sum().item()),
        "shift_p90_scale_mm": float(module_cfg.dataset.case_hardness_shift_p90_mm),
        "angle_p90_scale_deg": float(module_cfg.dataset.case_hardness_angle_p90_deg),
        "alpha": float(module_cfg.dataset.case_hardness_alpha),
        "weight_clamp": [
            float(module_cfg.dataset.case_hardness_weight_min),
            float(module_cfg.dataset.case_hardness_weight_max),
        ],
        "top_cases": [
            {
                "case_id": s.case_id,
                "weight": float(s.weight),
                "hardness": float(s.hardness),
                "shift_p90_mm": float(s.shift_p90_mm),
                "angle_p90_deg": float(s.angle_p90_deg),
                "supervised_teeth": int(s.supervised_teeth),
            }
            for s in top
        ],
    }
    return sampler, info


def discover_precomputed_records(
    precomputed_root: Path,
    revision_filename: Optional[str] = None,
    case_ids: Optional[Sequence[str]] = None,
    max_cases: Optional[int] = None,
) -> List[PrecomputedRecord]:
    """
    Discover precomputed sample records from `index.json` or by file scan.

    Preferred source is `<precomputed_root>/index.json` produced by
    `precompute_dataset.py`.
    Fallback mode scans `**/*.pt` when index is missing.

    Expected `index.json` row format:
    - `case_id`: relative case id (for example `synthetic_case_b`, `synthetic_case_c/v2`)
    - `revision_name`: original revision file name (`revision1.json`)
    - `sample_relpath`: sample path relative to `precomputed_root`

    Args:
        precomputed_root: Root folder with precomputed `.pt` samples.
        revision_filename: Optional revision filter (`revision1.json`, etc).
        case_ids: Optional whitelist of relative case ids.
        max_cases: Optional unique-case cap after sorting.
            Limit is applied by case id (not by total files), while preserving
            deterministic order.

    Returns:
        Sorted list of `PrecomputedRecord` by `(case_id, revision_name)`.

    Raises:
        FileNotFoundError: If `precomputed_root` does not exist.
    """
    if not precomputed_root.exists():
        raise FileNotFoundError(f"Precomputed root does not exist: {precomputed_root}")

    case_filter = _build_case_filter(case_ids)
    records: List[PrecomputedRecord] = []

    index_path = precomputed_root / "index.json"
    if index_path.exists():
        data = json.loads(index_path.read_text(encoding="utf-8"))
        entries = data.get("records", [])
        for row in entries:
            try:
                case_id = str(row["case_id"])
                rev_name = str(row["revision_name"])
                rel_path = str(row["sample_relpath"])
            except Exception:
                continue
            if not _case_id_matches_filter(case_id, case_filter):
                continue
            if revision_filename is not None and rev_name != revision_filename:
                continue
            sample_path = (precomputed_root / rel_path).resolve()
            if not sample_path.exists():
                continue
            records.append(
                PrecomputedRecord(
                    case_id=case_id,
                    revision_name=rev_name,
                    sample_path=sample_path,
                )
            )
    else:
        # Fallback when index is missing: infer case/revision from path.
        for sample_path in sorted(precomputed_root.rglob("*.pt")):
            rel = sample_path.relative_to(precomputed_root)
            if rel.parent == Path("."):
                # Require at least case folder level for stable case id.
                continue
            case_id = rel.parent.as_posix()
            rev_stem = sample_path.stem
            rev_name = f"{rev_stem}.json"
            if not _case_id_matches_filter(case_id, case_filter):
                continue
            if revision_filename is not None and rev_name != revision_filename:
                continue
            records.append(
                PrecomputedRecord(
                    case_id=case_id,
                    revision_name=rev_name,
                    sample_path=sample_path.resolve(),
                )
            )

    records = sorted(records, key=lambda r: (r.case_id, r.revision_name))
    if max_cases is not None and max_cases > 0:
        # Keep deterministic first-N unique cases, preserving order.
        kept: List[PrecomputedRecord] = []
        seen_cases: set[str] = set()
        for rec in records:
            if rec.case_id not in seen_cases:
                if len(seen_cases) >= max_cases:
                    break
                seen_cases.add(rec.case_id)
            kept.append(rec)
        records = kept
    return records


def build_training_dataloaders(
    module_cfg: ModuleConfig,
    base_dir: Optional[Path] = None,
    *,
    is_training: bool = False,
) -> Tuple[DataLoader, Optional[DataLoader], Dict[str, object]]:
    """
    Build supervised train/validation dataloaders for Reference training.

    Data source modes:
    - `dataset.source='raw'`:
      discover raw case folders and preprocess on-the-fly in dataset.
    - `dataset.source='precomputed'`:
      load cached `.pt` samples produced by `precompute_dataset.py`.

    Args:
        module_cfg: Full YAML configuration.
        base_dir: Optional base directory for resolving relative
            `dataset.data_root` / `dataset.precomputed_root`.

    Returns:
        Tuple `(train_loader, val_loader_or_none, info_dict)` where:
        - `train_loader`: always present
        - `val_loader_or_none`: `None` when no validation records exist
        - `info_dict`: summary metadata for logging/debug:
            - `data_root`
            - `source` (`raw|precomputed`)
            - `total_cases`, `train_cases`, `val_cases`
            - `revision_filename`
            - `tooth_ids_order`
            - `preprocess_hash`

    Raises:
        RuntimeError: If no valid supervised cases are found.
    """
    preprocess_cfg = _resolve_preprocess_cfg(module_cfg)
    _validate_delta_center_contract(preprocess_cfg)
    if module_cfg.dataset.use_mirror_augmentation:
        if module_cfg.dataset.mirror_algorithm_version != MIRROR_VERSION:
            raise ValueError("Unsupported mirror_algorithm_version")
        if module_cfg.dataset.source != "raw":
            raise ValueError("Mirror augmentation v1 requires source: raw")
        validate_mirror_layout(preprocess_cfg)
    direction_hash_payload = build_direction_hash_payload(module_cfg)
    preprocess_hash = compute_preprocess_hash(
        preprocess_cfg,
        direction_hash_payload=direction_hash_payload,
    )

    if module_cfg.dataset.source == "precomputed":
        precomputed_root = Path(module_cfg.dataset.precomputed_root)
        if not precomputed_root.is_absolute() and base_dir is not None:
            precomputed_root = (base_dir / precomputed_root).resolve()

        records = discover_precomputed_records(
            precomputed_root=precomputed_root,
            revision_filename=module_cfg.dataset.revision_filename,
            case_ids=module_cfg.dataset.case_ids,
            max_cases=module_cfg.dataset.max_cases,
        )
        if len(records) == 0:
            raise RuntimeError(
                "No precomputed samples found. Check dataset.precomputed_root/revision/case_ids. "
                f"Resolved precomputed_root={precomputed_root}"
            )

        train_records, val_records = _split_records(
            records=records,
            val_fraction=module_cfg.dataset.val_fraction,
            seed=module_cfg.dataset.split_seed,
        )
        expected_hash = module_cfg.dataset.expected_preprocess_hash or preprocess_hash
        train_ds = PrecomputedRevisionDataset(
            records=train_records,
            expected_preprocess_hash=expected_hash,
            enforce_preprocess_hash=module_cfg.dataset.enforce_preprocess_hash,
            use_tooth_directions=module_cfg.dataset.use_tooth_directions,
            missing_revision_target_policy=module_cfg.dataset.missing_revision_target_policy,
        )
        val_ds = (
            PrecomputedRevisionDataset(
                records=val_records,
                expected_preprocess_hash=expected_hash,
                enforce_preprocess_hash=module_cfg.dataset.enforce_preprocess_hash,
                use_tooth_directions=module_cfg.dataset.use_tooth_directions,
                missing_revision_target_policy=module_cfg.dataset.missing_revision_target_policy,
            )
            if len(val_records) > 0
            else None
        )
        data_root_info = str(precomputed_root)
    else:
        data_root = Path(module_cfg.dataset.data_root)
        if not data_root.is_absolute() and base_dir is not None:
            data_root = (base_dir / data_root).resolve()

        records = discover_case_records(
            data_root=data_root,
            xyz_dir_name=module_cfg.dataset.xyz_dir_name,
            xyz_location_mode=module_cfg.dataset.xyz_location_mode,
            revisions_dir_name=module_cfg.dataset.revisions_dir_name,
            revision_location_mode=module_cfg.dataset.revision_location_mode,
            revision_filename=module_cfg.dataset.revision_filename,
            use_tooth_directions=module_cfg.dataset.use_tooth_directions,
            tooth_directions_dir_name=module_cfg.dataset.tooth_directions_dir_name,
            tooth_directions_location_mode=module_cfg.dataset.tooth_directions_location_mode,
            tooth_directions_filename=module_cfg.dataset.tooth_directions_filename,
            tooth_directions_required=module_cfg.dataset.tooth_directions_required,
            recursive_case_search=module_cfg.dataset.recursive_case_search,
            case_ids=module_cfg.dataset.case_ids,
            max_cases=module_cfg.dataset.max_cases,
        )
        if len(records) == 0:
            raise RuntimeError(
                "No valid cases found. Check data_root/xyz_dir/revision filename. "
                f"Resolved data_root={data_root}"
            )

        train_records, val_records = _split_records(
            records=records,
            val_fraction=module_cfg.dataset.val_fraction,
            seed=module_cfg.dataset.split_seed,
        )
        train_ds = ParsedRevisionDataset(
            records=train_records,
            preprocess_cfg=preprocess_cfg,
            use_tooth_directions=module_cfg.dataset.use_tooth_directions,
            direction_log_mode=module_cfg.dataset.direction_log_mode,
            missing_revision_target_policy=module_cfg.dataset.missing_revision_target_policy,
            tooth_directions_required=module_cfg.dataset.tooth_directions_required,
            tooth_key_aliases=module_cfg.dataset.tooth_direction_tooth_key_aliases,
            occlusal_key_aliases=module_cfg.dataset.tooth_direction_occlusal_key_aliases,
            buccal_key_aliases=module_cfg.dataset.tooth_direction_buccal_key_aliases,
            is_training=is_training,
            use_mirror_augmentation=module_cfg.dataset.use_mirror_augmentation,
            mirror_probability=module_cfg.dataset.mirror_probability,
            mirror_seed=module_cfg.runtime.seed,
            use_target_pose_augmentation=module_cfg.dataset.use_target_pose_augmentation,
            target_aug_probability=module_cfg.dataset.target_aug_probability,
            target_aug_rot_deg=module_cfg.dataset.target_aug_rot_deg,
            target_aug_trans_sigma_mm=module_cfg.dataset.target_aug_trans_sigma_mm,
            target_aug_collision_filter=module_cfg.dataset.target_aug_collision_filter,
            target_aug_collision_center_threshold_mm=module_cfg.dataset.target_aug_collision_center_threshold_mm,
            target_aug_arch_regularize=module_cfg.dataset.target_aug_arch_regularize,
            target_aug_max_retries=module_cfg.dataset.target_aug_max_retries,
            target_aug_max_arch_shift_mm=module_cfg.dataset.target_aug_max_arch_shift_mm,
            target_aug_constraint_mode=module_cfg.dataset.target_aug_constraint_mode,
            target_aug_arch_reference_mode=module_cfg.dataset.target_aug_arch_reference_mode,
            target_aug_gap_threshold_mm=module_cfg.dataset.target_aug_gap_threshold_mm,
            target_aug_max_arch_deviation_mm=module_cfg.dataset.target_aug_max_arch_deviation_mm,
            target_aug_arch_fit_mode=module_cfg.dataset.target_aug_arch_fit_mode,
            target_aug_repair_iters=module_cfg.dataset.target_aug_repair_iters,
            target_aug_collision_nn_threshold_mm=module_cfg.dataset.target_aug_collision_nn_threshold_mm,
            target_aug_collision_max_points_per_tooth=module_cfg.dataset.target_aug_collision_max_points_per_tooth,
            use_locked_teeth_augmentation=module_cfg.dataset.use_locked_teeth_augmentation,
            locked_aug_probability=module_cfg.dataset.locked_aug_probability,
            locked_aug_order=module_cfg.dataset.locked_aug_order,
            locked_aug_max_teeth=module_cfg.dataset.locked_aug_max_teeth,
            locked_aug_count_mode=module_cfg.dataset.locked_aug_count_mode,
            locked_aug_count_probs=module_cfg.dataset.locked_aug_count_probs,
            locked_aug_bridge_probability=module_cfg.dataset.locked_aug_bridge_probability,
            locked_aug_bridge_count_probs=module_cfg.dataset.locked_aug_bridge_count_probs,
            locked_aug_sampling_mode=module_cfg.dataset.locked_aug_sampling_mode,
            locked_aug_jaw_sampling_mode=module_cfg.dataset.locked_aug_jaw_sampling_mode,
            locked_aug_upper_probability=module_cfg.dataset.locked_aug_upper_probability,
            locked_aug_anterior_sampling_weight=module_cfg.dataset.locked_aug_anterior_sampling_weight,
            locked_aug_premolar_sampling_weight=module_cfg.dataset.locked_aug_premolar_sampling_weight,
            locked_aug_molar_sampling_weight=module_cfg.dataset.locked_aug_molar_sampling_weight,
            locked_aug_motion_filter=module_cfg.dataset.locked_aug_motion_filter,
            locked_aug_low_motion_probability=module_cfg.dataset.locked_aug_low_motion_probability,
            locked_aug_medium_motion_probability=module_cfg.dataset.locked_aug_medium_motion_probability,
            locked_aug_mixed_medium_excludes_low=module_cfg.dataset.locked_aug_mixed_medium_excludes_low,
            locked_aug_mixed_fallback_to_medium=module_cfg.dataset.locked_aug_mixed_fallback_to_medium,
            locked_aug_low_motion_shift_mm=module_cfg.dataset.locked_aug_low_motion_shift_mm,
            locked_aug_low_motion_rot_deg=module_cfg.dataset.locked_aug_low_motion_rot_deg,
            locked_aug_medium_motion_shift_mm=module_cfg.dataset.locked_aug_medium_motion_shift_mm,
            locked_aug_medium_motion_rot_deg=module_cfg.dataset.locked_aug_medium_motion_rot_deg,
            locked_aug_strong_motion_shift_mm=module_cfg.dataset.locked_aug_strong_motion_shift_mm,
            locked_aug_strong_motion_rot_deg=module_cfg.dataset.locked_aug_strong_motion_rot_deg,
            locked_aug_collision_filter=module_cfg.dataset.locked_aug_collision_filter,
            locked_aug_anterior_ids_upper=module_cfg.dataset.locked_aug_anterior_ids_upper,
            locked_aug_anterior_ids_lower=module_cfg.dataset.locked_aug_anterior_ids_lower,
            locked_aug_premolar_ids_upper=module_cfg.dataset.locked_aug_premolar_ids_upper,
            locked_aug_premolar_ids_lower=module_cfg.dataset.locked_aug_premolar_ids_lower,
            locked_aug_molar_ids_upper=module_cfg.dataset.locked_aug_molar_ids_upper,
            locked_aug_molar_ids_lower=module_cfg.dataset.locked_aug_molar_ids_lower,
        )
        val_ds = (
            ParsedRevisionDataset(
                records=val_records,
                preprocess_cfg=preprocess_cfg,
                use_tooth_directions=module_cfg.dataset.use_tooth_directions,
                direction_log_mode=module_cfg.dataset.direction_log_mode,
                missing_revision_target_policy=module_cfg.dataset.missing_revision_target_policy,
                tooth_directions_required=module_cfg.dataset.tooth_directions_required,
                tooth_key_aliases=module_cfg.dataset.tooth_direction_tooth_key_aliases,
                occlusal_key_aliases=module_cfg.dataset.tooth_direction_occlusal_key_aliases,
                buccal_key_aliases=module_cfg.dataset.tooth_direction_buccal_key_aliases,
                is_training=False,
                use_mirror_augmentation=False,
                use_target_pose_augmentation=False,
            )
            if len(val_records) > 0
            else None
        )
        data_root_info = str(data_root)

    train_sampler = None
    case_hardness_sampler_info: dict[str, object] = {"enabled": False}
    if bool(module_cfg.dataset.use_case_hardness_sampler):
        train_sampler, case_hardness_sampler_info = _build_case_hardness_sampler(
            records=train_records,
            module_cfg=module_cfg,
        )

    train_loader = DataLoader(
        train_ds,
        batch_size=module_cfg.dataset.batch_size,
        shuffle=(
            bool(module_cfg.dataset.shuffle_train) if train_sampler is None else False
        ),
        sampler=train_sampler,
        num_workers=module_cfg.dataset.num_workers,
        pin_memory=module_cfg.dataset.pin_memory,
        drop_last=module_cfg.dataset.drop_last_train,
        collate_fn=collate_case_batch,
    )
    val_loader = (
        DataLoader(
            val_ds,
            batch_size=module_cfg.dataset.batch_size,
            shuffle=False,
            num_workers=module_cfg.dataset.num_workers,
            pin_memory=module_cfg.dataset.pin_memory,
            drop_last=False,
            collate_fn=collate_case_batch,
        )
        if val_ds is not None
        else None
    )

    info = {
        "data_root": data_root_info,
        "source": module_cfg.dataset.source,
        "total_cases": len(records),
        "train_cases": len(train_records),
        "val_cases": len(val_records),
        "revision_filename": module_cfg.dataset.revision_filename,
        "missing_revision_target_policy": module_cfg.dataset.missing_revision_target_policy,
        "tooth_ids_order": _require_preprocess_tooth_order(preprocess_cfg),
        "preprocess_hash": preprocess_hash,
        "use_tooth_directions": bool(module_cfg.dataset.use_tooth_directions),
        "xyz_location_mode": str(module_cfg.dataset.xyz_location_mode),
        "revision_location_mode": str(module_cfg.dataset.revision_location_mode),
        "tooth_directions_location_mode": str(
            module_cfg.dataset.tooth_directions_location_mode
        ),
        "tooth_directions_dir_name": module_cfg.dataset.tooth_directions_dir_name,
        "tooth_directions_filename": module_cfg.dataset.tooth_directions_filename,
        "direction_aliases": {
            "tooth": list(module_cfg.dataset.tooth_direction_tooth_key_aliases),
            "occlusal": list(module_cfg.dataset.tooth_direction_occlusal_key_aliases),
            "buccal": list(module_cfg.dataset.tooth_direction_buccal_key_aliases),
        },
        "case_hardness_sampler": case_hardness_sampler_info,
    }
    return train_loader, val_loader, info


def build_inference_loader(
    module_cfg: ModuleConfig,
    base_dir: Optional[Path] = None,
) -> Tuple[DataLoader, Dict[str, object]]:
    """
    Build input-only dataloader for real inference without target revisions.

    Data source modes:
    - `dataset.source='raw'`: parse `xyz_obs/*.xyz` on-the-fly.
    - `dataset.source='precomputed'`: load cached `.pt` inputs.

    Args:
        module_cfg: Full YAML configuration.
        base_dir: Optional base directory for resolving relative
            `dataset.data_root` / `dataset.precomputed_root`.

    Returns:
        Tuple `(loader, info_dict)` where:
        - `loader`: DataLoader over input-only items
        - `info_dict`: summary metadata:
            - `data_root`
            - `source` (`raw|precomputed`)
            - `total_cases`
            - `tooth_ids_order`
            - `preprocess_hash`

    Raises:
        RuntimeError: If no input cases are found.
    """
    preprocess_cfg = _resolve_preprocess_cfg(module_cfg)
    _validate_delta_center_contract(preprocess_cfg)
    direction_hash_payload = build_direction_hash_payload(module_cfg)
    preprocess_hash = compute_preprocess_hash(
        preprocess_cfg,
        direction_hash_payload=direction_hash_payload,
    )

    if module_cfg.dataset.source == "precomputed":
        precomputed_root = Path(module_cfg.dataset.precomputed_root)
        if not precomputed_root.is_absolute() and base_dir is not None:
            precomputed_root = (base_dir / precomputed_root).resolve()

        records = discover_precomputed_records(
            precomputed_root=precomputed_root,
            revision_filename=module_cfg.dataset.revision_filename,
            case_ids=module_cfg.dataset.case_ids,
            max_cases=module_cfg.dataset.max_cases,
        )
        if len(records) == 0:
            raise RuntimeError(
                "No precomputed samples found. Check dataset.precomputed_root/revision/case_ids. "
                f"Resolved precomputed_root={precomputed_root}"
            )
        expected_hash = module_cfg.dataset.expected_preprocess_hash or preprocess_hash
        ds = PrecomputedInputDataset(
            records=records,
            expected_preprocess_hash=expected_hash,
            enforce_preprocess_hash=module_cfg.dataset.enforce_preprocess_hash,
            use_tooth_directions=module_cfg.dataset.use_tooth_directions,
            missing_revision_target_policy=module_cfg.dataset.missing_revision_target_policy,
        )
        data_root_info = str(precomputed_root)
    else:
        data_root = Path(module_cfg.dataset.data_root)
        if not data_root.is_absolute() and base_dir is not None:
            data_root = (base_dir / data_root).resolve()

        records = discover_input_case_records(
            data_root=data_root,
            xyz_dir_name=module_cfg.dataset.xyz_dir_name,
            xyz_location_mode=module_cfg.dataset.xyz_location_mode,
            revisions_dir_name=module_cfg.dataset.revisions_dir_name,
            use_tooth_directions=module_cfg.dataset.use_tooth_directions,
            tooth_directions_dir_name=module_cfg.dataset.tooth_directions_dir_name,
            tooth_directions_location_mode=module_cfg.dataset.tooth_directions_location_mode,
            tooth_directions_filename=module_cfg.dataset.tooth_directions_filename,
            tooth_directions_required=module_cfg.dataset.tooth_directions_required,
            recursive_case_search=module_cfg.dataset.recursive_case_search,
            case_ids=module_cfg.dataset.case_ids,
            max_cases=module_cfg.dataset.max_cases,
        )
        if len(records) == 0:
            raise RuntimeError(
                "No input cases found. Check data_root/xyz_dir settings. "
                f"Resolved data_root={data_root}"
            )
        ds = ParsedInputDataset(
            records=records,
            preprocess_cfg=preprocess_cfg,
            use_tooth_directions=module_cfg.dataset.use_tooth_directions,
            direction_log_mode=module_cfg.dataset.direction_log_mode,
            tooth_directions_required=module_cfg.dataset.tooth_directions_required,
            tooth_key_aliases=module_cfg.dataset.tooth_direction_tooth_key_aliases,
            occlusal_key_aliases=module_cfg.dataset.tooth_direction_occlusal_key_aliases,
            buccal_key_aliases=module_cfg.dataset.tooth_direction_buccal_key_aliases,
        )
        data_root_info = str(data_root)

    loader = DataLoader(
        ds,
        batch_size=module_cfg.dataset.batch_size,
        shuffle=module_cfg.dataset.shuffle_train,
        num_workers=module_cfg.dataset.num_workers,
        pin_memory=module_cfg.dataset.pin_memory,
        drop_last=False,
        collate_fn=collate_case_batch,
    )
    info = {
        "data_root": data_root_info,
        "source": module_cfg.dataset.source,
        "total_cases": len(records),
        "tooth_ids_order": _require_preprocess_tooth_order(preprocess_cfg),
        "preprocess_hash": preprocess_hash,
        "use_tooth_directions": bool(module_cfg.dataset.use_tooth_directions),
        "xyz_location_mode": str(module_cfg.dataset.xyz_location_mode),
        "tooth_directions_location_mode": str(
            module_cfg.dataset.tooth_directions_location_mode
        ),
        "tooth_directions_dir_name": module_cfg.dataset.tooth_directions_dir_name,
        "tooth_directions_filename": module_cfg.dataset.tooth_directions_filename,
        "direction_aliases": {
            "tooth": list(module_cfg.dataset.tooth_direction_tooth_key_aliases),
            "occlusal": list(module_cfg.dataset.tooth_direction_occlusal_key_aliases),
            "buccal": list(module_cfg.dataset.tooth_direction_buccal_key_aliases),
        },
    }
    return loader, info

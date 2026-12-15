"""Whole-case sagittal reflection. All rotations remain proper WXYZ rotations."""
from __future__ import annotations

import hashlib
import json
import math
from typing import Mapping

import torch
import torch.nn.functional as F

MIRROR_VERSION = 1
VECTOR_FIELDS = ("sampled_centered_pcds", "centers", "target_t",
                 "occlusal_dirs", "buccal_dirs")
SLOT_FIELDS = VECTOR_FIELDS + ("target_q", "tooth_mask", "target_tooth_mask",
    "locked_teeth_mask", "anterior_peak_indices", "anterior_peak_mask",
    "tooth_weights", "tooth_weights_rot", "tooth_weights_trans")


def validate_mirror_layout(cfg) -> None:
    order = cfg.tooth_ids_order
    if (cfg.num_teeth != 32 or (order is not None and list(order) != list(range(1, 33)))
            or not cfg.center_each_tooth):
        raise ValueError("Mirror requires 32 canonical slots 1..32 and centered clouds")
    if cfg.normalize and cfg.normalization_method != "current":
        raise ValueError("Mirror v1 supports isotropic current normalization only")


def mirror_uniform(seed: int, epoch: int, case_id: str, revision_name: str,
                   version: int = MIRROR_VERSION) -> float:
    key = json.dumps([int(seed), int(epoch), str(case_id), str(revision_name), int(version)],
                     ensure_ascii=True, separators=(",", ":")).encode()
    bits = int.from_bytes(hashlib.sha256(key).digest()[:8], "big") >> 11
    return bits / float(1 << 53)


def should_mirror(*, enabled: bool, probability: float, seed: int, epoch: int,
                  case_id: str, revision_name: str) -> bool:
    if not math.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("mirror_probability must be finite and in [0,1]")
    if not enabled or probability == 0:
        return False
    if probability == 1:
        return True
    return mirror_uniform(seed, epoch, case_id, revision_name) < probability


def slot_permutation(device=None) -> torch.Tensor:
    return torch.tensor(list(range(15, -1, -1)) + list(range(31, 15, -1)),
                        dtype=torch.long, device=device)


def reflect_vectors(value: torch.Tensor) -> torch.Tensor:
    return value * value.new_tensor([-1, 1, 1])


def reflect_quaternions(value: torch.Tensor) -> torch.Tensor:
    return value * value.new_tensor([1, 1, -1, -1])


def mirror_item(item: Mapping) -> dict:
    """Pure involution for an unbatched (T,...) or batched (B,T,...) item."""
    centers = item["centers"]
    if centers.ndim not in (2, 3) or centers.shape[-2:] != (32, 3):
        raise ValueError("Mirror requires centers shaped (32,3) or (B,32,3)")
    axis = centers.ndim - 2
    result = {key: value.clone() if torch.is_tensor(value) else value
              for key, value in item.items()}
    for name in SLOT_FIELDS:
        value = item.get(name)
        if not torch.is_tensor(value):
            continue
        if value.ndim <= axis or value.shape[axis] != 32:
            raise ValueError(f"Invalid per-tooth mirror field: {name}")
        value = value.index_select(axis, slot_permutation(value.device))
        if name in VECTOR_FIELDS:
            value = reflect_vectors(value)
        elif name == "target_q":
            value = reflect_quaternions(value)
        result[name] = value
    if torch.is_tensor(item.get("normalization_shift")):
        result["normalization_shift"] = reflect_vectors(item["normalization_shift"])
    return result


def mirror_predictions(rotations: torch.Tensor, translations: torch.Tensor):
    axis = rotations.ndim - 2
    return (reflect_quaternions(rotations.index_select(axis, slot_permutation(rotations.device))),
            reflect_vectors(translations.index_select(axis, slot_permutation(translations.device))))


def average_predictions(q1, t1, q2, t2):
    q1, q2 = F.normalize(q1, dim=-1), F.normalize(q2, dim=-1)
    q2 = torch.where((q1 * q2).sum(-1, keepdim=True) < 0, -q2, q2)
    return F.normalize(q1 + q2, dim=-1), (t1 + t2) * 0.5


def quaternion_distance_deg(q1, q2):
    """Diagnostic distance with exact zero for equal rotations, unlike acos floors."""
    q1, q2 = F.normalize(q1, dim=-1), F.normalize(q2, dim=-1)
    q2 = torch.where((q1 * q2).sum(-1, keepdim=True) < 0, -q2, q2)
    return torch.rad2deg(4 * torch.atan2(torch.linalg.vector_norm(q1 - q2, dim=-1),
                                       torch.linalg.vector_norm(q1 + q2, dim=-1)))

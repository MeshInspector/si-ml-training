from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from pytorch3d.transforms import quaternion_to_matrix


def _format_tooth_key(tooth_id: int) -> str:
    """
    Format tooth id key exactly like Reference revision JSON (`"02"`, `"03"`, ...).

    Args:
        tooth_id: Integer anatomical tooth id.

    Returns:
        Zero-padded tooth key for ids below 100, plain string otherwise.
    """
    value = int(tooth_id)
    if value < 0:
        raise ValueError(f"Tooth id must be non-negative, got {value}")
    if value < 100:
        return f"{value:02d}"
    return str(value)


def reconstruct_input_centers_world(
    input_centers: torch.Tensor,
    normalization_scale_xyz: torch.Tensor,
    normalization_shift: torch.Tensor,
) -> torch.Tensor:
    """
    Convert normalized input tooth centers back to world coordinates.

    Args:
        input_centers: Normalized input centers with shape `(T, 3)`.
        normalization_scale_xyz: Per-axis scale with shape `(3,)`.
        normalization_shift: Per-axis shift with shape `(3,)`.

    Returns:
        Input tooth centers in world coordinates with shape `(T, 3)`.
    """
    if input_centers.ndim != 2 or input_centers.shape[-1] != 3:
        raise ValueError(
            f"input_centers must have shape (T, 3), got {tuple(input_centers.shape)}"
        )
    if normalization_scale_xyz.shape != (3,):
        raise ValueError(
            f"normalization_scale_xyz must have shape (3,), got {tuple(normalization_scale_xyz.shape)}"
        )
    if normalization_shift.shape != (3,):
        raise ValueError(
            f"normalization_shift must have shape (3,), got {tuple(normalization_shift.shape)}"
        )
    return input_centers * normalization_scale_xyz.view(
        1, 3
    ) + normalization_shift.view(1, 3)


def build_revision_payload_from_quaternions(
    rotations_wxyz: torch.Tensor,
    final_centers_world: torch.Tensor,
    input_centers: torch.Tensor,
    normalization_scale_xyz: torch.Tensor,
    normalization_shift: torch.Tensor,
    tooth_mask: torch.Tensor,
    tooth_label_ids: torch.Tensor | Sequence[int] | None = None,
) -> dict[str, Any]:
    """
    Convert per-tooth quaternion + final-center predictions into GT-style revision JSON.

    Mathematical contract:
    - model/output uses final tooth centers in world coordinates
    - GT revision stores rigid transform in raw-world form:
      `p_out = R * p_in + b`
    - since `center_out = R * center_in + b`, we recover:
      `b = center_out - R * center_in`

    Args:
        rotations_wxyz: Predicted/target quaternions `(T, 4)` in `(w, x, y, z)`.
        final_centers_world: Final tooth centers in world coordinates `(T, 3)`.
        input_centers: Input centers in normalized coordinates `(T, 3)`.
        normalization_scale_xyz: Per-axis normalization scale `(3,)`.
        normalization_shift: Per-axis normalization shift `(3,)`.
        tooth_mask: Boolean mask `(T,)` describing which teeth to export.
        tooth_label_ids: Optional anatomical tooth ids `(T,)`.
            If omitted, fallback ids `1..T` are used.

    Returns:
        JSON-serializable dict in the same transform schema used by GT revisions,
        including:
        - `"Name": "MeshLib Transform"`
        - `"UniformScale": true`
        - zero-padded tooth keys (`"02"`, `"03"`, ...).
    """
    if rotations_wxyz.ndim != 2 or rotations_wxyz.shape[-1] != 4:
        raise ValueError(
            f"rotations_wxyz must have shape (T, 4), got {tuple(rotations_wxyz.shape)}"
        )
    if final_centers_world.ndim != 2 or final_centers_world.shape[-1] != 3:
        raise ValueError(
            f"final_centers_world must have shape (T, 3), got {tuple(final_centers_world.shape)}"
        )
    if tooth_mask.ndim != 1:
        raise ValueError(
            f"tooth_mask must have shape (T,), got {tuple(tooth_mask.shape)}"
        )

    t = rotations_wxyz.shape[0]
    if (
        final_centers_world.shape[0] != t
        or input_centers.shape[0] != t
        or tooth_mask.shape[0] != t
    ):
        raise ValueError(
            "rotations/final_centers/input_centers/tooth_mask must agree on tooth dimension T"
        )

    if tooth_label_ids is None:
        tooth_ids_list = [int(i + 1) for i in range(t)]
    elif torch.is_tensor(tooth_label_ids):
        tooth_ids_list = [
            int(v) for v in tooth_label_ids.detach().cpu().view(-1).tolist()
        ]
    else:
        tooth_ids_list = [int(v) for v in tooth_label_ids]
    if len(tooth_ids_list) != t:
        raise ValueError(
            f"tooth_label_ids must have length T={t}, got {len(tooth_ids_list)}"
        )

    input_centers_world = reconstruct_input_centers_world(
        input_centers=input_centers,
        normalization_scale_xyz=normalization_scale_xyz,
        normalization_shift=normalization_shift,
    )

    q = F.normalize(rotations_wxyz, dim=-1, eps=1e-8)
    rot_mats = quaternion_to_matrix(q)
    b_vecs = final_centers_world - torch.einsum(
        "tij,tj->ti", rot_mats, input_centers_world
    )

    payload: dict[str, Any] = {}
    mask_cpu = tooth_mask.detach().cpu().bool()
    rot_cpu = rot_mats.detach().cpu()
    b_cpu = b_vecs.detach().cpu()

    for slot in range(t):
        if not bool(mask_cpu[slot]):
            continue
        tooth_id = _format_tooth_key(int(tooth_ids_list[slot]))
        r = rot_cpu[slot]
        b = b_cpu[slot]
        payload[tooth_id] = {
            "Name": "MeshLib Transform",
            "UniformScale": True,
            "XF": {
                "A": {
                    "rowX": {
                        "x": float(r[0, 0]),
                        "y": float(r[0, 1]),
                        "z": float(r[0, 2]),
                    },
                    "rowY": {
                        "x": float(r[1, 0]),
                        "y": float(r[1, 1]),
                        "z": float(r[1, 2]),
                    },
                    "rowZ": {
                        "x": float(r[2, 0]),
                        "y": float(r[2, 1]),
                        "z": float(r[2, 2]),
                    },
                },
                "b": {"x": float(b[0]), "y": float(b[1]), "z": float(b[2])},
            },
        }
    return payload


def save_revision_payload(path: Path, payload: Mapping[str, Any]) -> None:
    """
    Save GT-compatible revision JSON payload to disk.

    Args:
        path: Output path for one revision JSON.
        payload: JSON-serializable mapping from `build_revision_payload_from_quaternions`.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

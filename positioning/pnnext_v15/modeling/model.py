from __future__ import annotations

import math
from typing import Dict, Literal, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .pointnext import PointNextToothEncoder


def _build_head_mlp(
    input_dim: int, hidden_dims: tuple[int, ...], out_dim: int, dropout: float
) -> nn.Sequential:
    """
    Build a small prediction head MLP.

    Architecture:
    - `Linear -> GELU -> Dropout` repeated for each hidden size
    - final `Linear(... -> out_dim)` without output activation

    Args:
        input_dim: Feature width of incoming decoder token.
        hidden_dims: Hidden layer widths in order. Empty tuple means
            "no hidden layers", but callers usually handle that case explicitly.
        out_dim: Final output width.
        dropout: Dropout probability inserted after each hidden activation.

    Returns:
        `nn.Sequential` head module.
    """
    layers: list[nn.Module] = []
    prev_dim = input_dim
    for hidden_dim in hidden_dims:
        layers.append(nn.Linear(prev_dim, hidden_dim))
        layers.append(nn.GELU())
        layers.append(nn.Dropout(dropout))
        prev_dim = hidden_dim
    layers.append(nn.Linear(prev_dim, out_dim))
    return nn.Sequential(*layers)


def _find_last_linear(module: nn.Module) -> nn.Linear:
    """
    Find the last Linear layer in a module tree.

    Args:
        module: Module tree expected to contain at least one `nn.Linear`.

    Raises:
        ValueError: If no `nn.Linear` layer exists inside `module`.
    """
    for layer in reversed(list(module.modules())):
        if isinstance(layer, nn.Linear):
            return layer
    raise ValueError("No Linear layer found for zero initialization.")


def _init_last_linear(module: nn.Module, mode: str, std: float) -> None:
    """
    Initialize the last Linear layer according to selected mode.

    Supported modes:
    - `default`: keep PyTorch default initialization.
    - `zero`: set weight/bias to zero.
    - `small_normal`: weight ~ N(0, std), bias = 0.
    """
    if mode == "default":
        return

    layer = _find_last_linear(module)
    if mode == "zero":
        nn.init.zeros_(layer.weight)
        nn.init.zeros_(layer.bias)
        return
    if mode == "small_normal":
        nn.init.normal_(layer.weight, mean=0.0, std=float(std))
        nn.init.zeros_(layer.bias)
        return
    raise ValueError(
        f"Unknown trans_head_output_init={mode}. Use default|zero|small_normal"
    )


def _resolve_trans_output_init_mode(
    trans_head_output_init: str,
    trans_head_zero_init: Optional[bool],
) -> str:
    """
    Resolve translation-head output init mode from new enum + legacy alias.

    Compatibility rule:
    - if legacy alias is provided and enum is left at `default`,
      enum is inferred from alias.
    - if legacy alias conflicts with non-default enum, raise.
    """
    mode = str(trans_head_output_init).strip().lower()
    allowed = {"default", "zero", "small_normal"}
    if mode not in allowed:
        raise ValueError(
            f"trans_head_output_init must be one of {sorted(allowed)}, got {trans_head_output_init}"
        )

    if trans_head_zero_init is None:
        return mode

    legacy_mode = "zero" if bool(trans_head_zero_init) else "default"
    if mode == "default":
        return legacy_mode
    if mode != legacy_mode:
        raise ValueError(
            "Conflicting translation-head init settings: "
            f"trans_head_output_init={mode}, trans_head_zero_init={trans_head_zero_init}"
        )
    return mode


class _ResidualJawConv1DBlock(nn.Module):
    """
    Residual Conv1d block over ordered tooth tokens in one jaw.

    Input/output shape: `(B, S, D)`, where
    - `S` is number of teeth in jaw (usually 16),
    - `D` is token width (`d_model`).
    """

    def __init__(
        self, d_model: int, kernel_size: int = 3, dropout: float = 0.1
    ) -> None:
        """
        Args:
            d_model: Channel width of jaw token sequence.
            kernel_size: Odd Conv1d kernel size along tooth-order axis.
            dropout: Dropout probability applied between residual branch convolutions.

        Raises:
            ValueError: If hyperparameters are out of valid ranges.
        """
        super().__init__()
        if d_model <= 0:
            raise ValueError(f"d_model must be > 0, got {d_model}")
        if kernel_size <= 0 or (kernel_size % 2 == 0):
            raise ValueError(
                f"kernel_size must be positive odd integer, got {kernel_size}"
            )
        if not (0.0 <= dropout < 1.0):
            raise ValueError(f"dropout must be in [0, 1), got {dropout}")

        pad = kernel_size // 2
        self.norm = nn.LayerNorm(d_model)
        self.conv1 = nn.Conv1d(
            d_model, d_model, kernel_size=kernel_size, padding=pad, bias=True
        )
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(
            d_model, d_model, kernel_size=kernel_size, padding=pad, bias=True
        )
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply residual jaw-local filtering over tooth order.

        Args:
            x: Jaw token tensor of shape `(B, S, D)`.

        Returns:
            Tensor with the same shape `(B, S, D)`.
        """
        residual = x
        # (B, S, D) -> (B, D, S) for Conv1d over tooth order axis.
        y = self.norm(x).transpose(1, 2)
        y = self.conv1(y)
        y = self.act(y)
        y = self.drop1(y)
        y = self.conv2(y)
        y = self.drop2(y).transpose(1, 2)
        return residual + y


class _SpatialBiasSelfAttention(nn.Module):
    """Multi-head self-attention with additive geometry-aware bias."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float,
        feature_mode: Literal["dist_only", "dist_samejaw"],
        hidden_dim: int,
        init_scale: float,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(
                f"d_model must be divisible by n_heads, got d_model={d_model}, n_heads={n_heads}"
            )
        if hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be > 0, got {hidden_dim}")

        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = int(d_model // n_heads)
        self.feature_mode = str(feature_mode).strip().lower()
        self.spatial_bias_alpha = nn.Parameter(
            torch.tensor(float(init_scale), dtype=torch.float32)
        )

        feature_dim = 1 if self.feature_mode == "dist_only" else 2
        self.bias_mlp = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)

    def _pair_features(
        self,
        centers: torch.Tensor,
        jaw_ids: torch.Tensor,
    ) -> torch.Tensor:
        delta = centers.unsqueeze(2) - centers.unsqueeze(1)  # (B, L, L, 3)
        dist = torch.linalg.vector_norm(delta, dim=-1, keepdim=True)  # (B, L, L, 1)
        if self.feature_mode == "dist_only":
            return dist
        same_jaw = (
            (jaw_ids.unsqueeze(2) == jaw_ids.unsqueeze(1))
            .to(dtype=centers.dtype)
            .unsqueeze(-1)
        )  # (B, L, L, 1), explicit float 0/1
        return torch.cat([dist, same_jaw], dim=-1)

    def forward(
        self,
        x: torch.Tensor,
        token_mask: torch.Tensor,
        centers: torch.Tensor,
        jaw_ids: torch.Tensor,
    ) -> torch.Tensor:
        b, l, _ = x.shape
        mask_bool = token_mask.bool()
        mask_f = mask_bool.unsqueeze(-1).to(dtype=x.dtype)

        q = self.q_proj(x).view(b, l, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, l, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, l, self.n_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(float(self.head_dim))

        pair_feat = self._pair_features(centers=centers, jaw_ids=jaw_ids)
        spatial_bias = self.bias_mlp(pair_feat).squeeze(-1)  # (B, L, L)
        scores = scores + self.spatial_bias_alpha * spatial_bias.unsqueeze(1)

        key_valid = mask_bool.unsqueeze(1).unsqueeze(1)  # (B,1,1,L)
        query_valid = mask_bool.unsqueeze(1).unsqueeze(-1)  # (B,1,L,1)
        scores = scores.masked_fill(~key_valid, -1.0e4)

        attn = torch.softmax(scores, dim=-1)
        attn = attn * key_valid.to(dtype=attn.dtype)
        attn = attn / attn.sum(dim=-1, keepdim=True).clamp_min(1.0e-6)
        attn = attn * query_valid.to(dtype=attn.dtype)
        attn = self.attn_drop(attn)

        out = torch.matmul(attn, v)  # (B, H, L, Hd)
        out = out.transpose(1, 2).contiguous().view(b, l, self.d_model)
        out = self.out_proj(out)
        out = self.proj_drop(out)
        return out * mask_f


class _SpatialBiasTransformerBlock(nn.Module):
    """Pre-norm Transformer block with spatial-bias self-attention."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        ff_mult: int,
        dropout: float,
        feature_mode: Literal["dist_only", "dist_samejaw"],
        spatial_hidden: int,
        spatial_init_scale: float,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = _SpatialBiasSelfAttention(
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout,
            feature_mode=feature_mode,
            hidden_dim=spatial_hidden,
            init_scale=spatial_init_scale,
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * ff_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * ff_mult, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        token_mask: torch.Tensor,
        centers: torch.Tensor,
        jaw_ids: torch.Tensor,
    ) -> torch.Tensor:
        mask_f = token_mask.unsqueeze(-1).to(dtype=x.dtype)
        x = x + self.attn(
            x=self.norm1(x),
            token_mask=token_mask,
            centers=centers,
            jaw_ids=jaw_ids,
        )
        x = x * mask_f
        x = x + self.ff(self.norm2(x))
        x = x * mask_f
        return x


class _CrossJawAttentionBlock(nn.Module):
    """
    Tooth-only cross-jaw block with optional world-space distance bias.

    The block operates on already-extracted tooth hidden states `(B, T, D)`:
    - splits sequence into upper/lower halves (slot-ordered contract),
    - applies bidirectional cross-attention (`upper->lower`, `lower->upper`),
    - applies FFN,
    - enforces per-sample identity fallback when one jaw is missing.
    """

    def __init__(
        self,
        *,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout: float = 0.0,
        use_distance_bias: bool = True,
        bias_mlp_hidden: int = 32,
        bias_alpha_init: float = -2.0,
        bias_feature_mode: Literal["dist_log_inv", "dist_h_v_decomposed"] = "dist_log_inv",
    ) -> None:
        super().__init__()
        if d_model <= 0:
            raise ValueError(f"d_model must be > 0, got {d_model}")
        if num_heads <= 0:
            raise ValueError(f"num_heads must be > 0, got {num_heads}")
        if d_model % num_heads != 0:
            raise ValueError(
                f"d_model must be divisible by num_heads, got d_model={d_model}, num_heads={num_heads}"
            )
        if d_ff <= 0:
            raise ValueError(f"d_ff must be > 0, got {d_ff}")
        if not (0.0 <= dropout < 1.0):
            raise ValueError(f"dropout must be in [0,1), got {dropout}")
        if int(bias_mlp_hidden) <= 0:
            raise ValueError(
                f"bias_mlp_hidden must be > 0, got {bias_mlp_hidden}"
            )
        bias_feature_mode = str(bias_feature_mode).strip().lower()
        if bias_feature_mode not in {"dist_log_inv", "dist_h_v_decomposed"}:
            raise ValueError(
                "cross_jaw_bias_feature_mode must be one of "
                "dist_log_inv|dist_h_v_decomposed, "
                f"got {bias_feature_mode!r}"
            )

        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.head_dim = int(d_model // num_heads)
        self.use_distance_bias = bool(use_distance_bias)
        self.bias_feature_mode = bias_feature_mode

        self.norm_upper = nn.LayerNorm(d_model)
        self.norm_lower = nn.LayerNorm(d_model)
        self.norm_ff = nn.LayerNorm(d_model)

        self.q_proj = nn.Linear(d_model, d_model, bias=True)
        self.k_proj = nn.Linear(d_model, d_model, bias=True)
        self.v_proj = nn.Linear(d_model, d_model, bias=True)
        self.out_upper = nn.Linear(d_model, d_model, bias=True)
        self.out_lower = nn.Linear(d_model, d_model, bias=True)
        self.attn_drop = nn.Dropout(dropout)

        if self.use_distance_bias:
            feature_dim = 5 if self.bias_feature_mode == "dist_h_v_decomposed" else 3
            self.bias_alpha = nn.Parameter(
                torch.tensor(float(bias_alpha_init), dtype=torch.float32)
            )
            self.bias_mlp = nn.Sequential(
                nn.Linear(feature_dim, int(bias_mlp_hidden), bias=True),
                nn.GELU(),
                nn.Linear(int(bias_mlp_hidden), self.num_heads, bias=True),
            )
        else:
            self.bias_alpha = None
            self.bias_mlp = None

        self.ff = nn.Sequential(
            nn.Linear(d_model, int(d_ff), bias=True),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(d_ff), d_model, bias=True),
            nn.Dropout(dropout),
        )

    def _distance_pair_features(
        self,
        centers_query: torch.Tensor,
        centers_key: torch.Tensor,
        case_occlusal_normal: Optional[torch.Tensor] = None,
        case_occlusal_normal_valid: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Build robust cross-jaw pair features in raw mm units.
        """
        delta = centers_key.unsqueeze(1) - centers_query.unsqueeze(2)  # (B,Q,K,3)
        dist = torch.linalg.vector_norm(delta, dim=-1)  # (B,Q,K)
        eps = 1.0e-6
        base = torch.stack(
            [
                dist,
                torch.log(dist + eps),
                1.0 / (1.0 + dist),
            ],
            dim=-1,
        )  # (B,Q,K,3)
        if self.bias_feature_mode != "dist_h_v_decomposed":
            return base

        if case_occlusal_normal is None:
            dist_horizontal = dist
            dist_vertical = torch.zeros_like(dist)
        else:
            normal = case_occlusal_normal.to(device=delta.device, dtype=delta.dtype)
            if normal.shape != (delta.shape[0], 3):
                raise ValueError(
                    "case_occlusal_normal shape must be (B,3), "
                    f"got {tuple(normal.shape)}"
                )
            vertical_signed = (delta * normal[:, None, None, :]).sum(dim=-1)
            delta_h = delta - vertical_signed.unsqueeze(-1) * normal[:, None, None, :]
            dist_horizontal_raw = torch.linalg.vector_norm(delta_h, dim=-1)
            dist_vertical_raw = vertical_signed.abs()

            if case_occlusal_normal_valid is None:
                normal_valid = torch.isfinite(normal).all(dim=-1) & (
                    torch.linalg.vector_norm(normal, dim=-1) > 1.0e-6
                )
            else:
                normal_valid = case_occlusal_normal_valid.to(
                    device=delta.device, dtype=torch.bool
                )
                if normal_valid.shape != (delta.shape[0],):
                    raise ValueError(
                        "case_occlusal_normal_valid shape must be (B,), "
                        f"got {tuple(normal_valid.shape)}"
                    )
            valid_f = normal_valid[:, None, None]
            dist_horizontal = torch.where(valid_f, dist_horizontal_raw, dist)
            dist_vertical = torch.where(valid_f, dist_vertical_raw, torch.zeros_like(dist))

        return torch.cat(
            [base, dist_horizontal.unsqueeze(-1), dist_vertical.unsqueeze(-1)],
            dim=-1,
        )  # (B,Q,K,5)

    def _cross_attention(
        self,
        *,
        query_tokens: torch.Tensor,
        key_tokens: torch.Tensor,
        query_mask: torch.Tensor,
        key_mask: torch.Tensor,
        out_proj: nn.Linear,
        pair_features: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """
        Cross-attention with explicit masking and optional per-head pair bias.
        """
        bsz, q_len, _ = query_tokens.shape
        k_len = int(key_tokens.shape[1])

        q = self.q_proj(query_tokens).view(
            bsz, q_len, self.num_heads, self.head_dim
        ).transpose(1, 2)  # (B,H,Q,Dh)
        k = self.k_proj(key_tokens).view(
            bsz, k_len, self.num_heads, self.head_dim
        ).transpose(1, 2)  # (B,H,K,Dh)
        v = self.v_proj(key_tokens).view(
            bsz, k_len, self.num_heads, self.head_dim
        ).transpose(1, 2)  # (B,H,K,Dh)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(float(self.head_dim))
        if (
            self.use_distance_bias
            and self.bias_mlp is not None
            and self.bias_alpha is not None
            and pair_features is not None
        ):
            pair_bias = self.bias_mlp(pair_features).permute(0, 3, 1, 2)  # (B,H,Q,K)
            scores = scores + torch.sigmoid(self.bias_alpha) * pair_bias

        key_valid = key_mask.unsqueeze(1).unsqueeze(1)  # (B,1,1,K)
        query_valid = query_mask.unsqueeze(1).unsqueeze(-1)  # (B,1,Q,1)
        scores = scores.masked_fill(~key_valid, -1.0e4)
        attn = torch.softmax(scores, dim=-1)
        attn = attn * key_valid.to(dtype=attn.dtype)
        attn = attn / attn.sum(dim=-1, keepdim=True).clamp_min(1.0e-6)
        attn = self.attn_drop(attn)
        attn = attn * query_valid.to(dtype=attn.dtype)

        out = torch.matmul(attn, v)  # (B,H,Q,Dh)
        out = out.transpose(1, 2).contiguous().view(bsz, q_len, self.d_model)
        out = out_proj(out)
        return out * query_mask.unsqueeze(-1).to(dtype=out.dtype)

    def forward(
        self,
        *,
        x: torch.Tensor,
        tooth_mask: torch.Tensor,
        centers_world: Optional[torch.Tensor] = None,
        case_occlusal_normal: Optional[torch.Tensor] = None,
        case_occlusal_normal_valid: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Apply one cross-jaw update on tooth-only hidden states.

        Args:
            x: Tooth hidden states `(B, T, D)`.
            tooth_mask: Valid tooth mask `(B, T)`.
            centers_world: Optional input centers in world-space mm `(B, T, 3)`.
                Required only when distance-bias is enabled.
        """
        bsz, num_teeth, _ = x.shape
        half = int(num_teeth // 2)
        valid_mask = tooth_mask.bool()
        mask_f = valid_mask.unsqueeze(-1).to(dtype=x.dtype)

        upper = x[:, :half, :]
        lower = x[:, half:, :]
        upper_mask = valid_mask[:, :half]
        lower_mask = valid_mask[:, half:]
        has_both_jaws = upper_mask.any(dim=1) & lower_mask.any(dim=1)  # (B,)
        has_both_f = has_both_jaws.unsqueeze(-1).unsqueeze(-1).to(dtype=x.dtype)

        pair_feat_u2l = None
        pair_feat_l2u = None
        if self.use_distance_bias:
            if centers_world is None:
                raise ValueError(
                    "cross-jaw distance-bias requires centers_world in model.forward."
                )
            if centers_world.shape[:2] != (bsz, num_teeth) or centers_world.shape[-1] != 3:
                raise ValueError(
                    "centers_world shape must be (B,T,3), "
                    f"got {tuple(centers_world.shape)} for B={bsz}, T={num_teeth}"
                )
            centers_upper = centers_world[:, :half, :]
            centers_lower = centers_world[:, half:, :]
            pair_feat_u2l = self._distance_pair_features(
                centers_upper,
                centers_lower,
                case_occlusal_normal=case_occlusal_normal,
                case_occlusal_normal_valid=case_occlusal_normal_valid,
            )
            pair_feat_l2u = self._distance_pair_features(
                centers_lower,
                centers_upper,
                case_occlusal_normal=case_occlusal_normal,
                case_occlusal_normal_valid=case_occlusal_normal_valid,
            )

        delta_upper = self._cross_attention(
            query_tokens=self.norm_upper(upper),
            key_tokens=self.norm_lower(lower),
            query_mask=upper_mask,
            key_mask=lower_mask,
            out_proj=self.out_upper,
            pair_features=pair_feat_u2l,
        )
        delta_lower = self._cross_attention(
            query_tokens=self.norm_lower(lower),
            key_tokens=self.norm_upper(upper),
            query_mask=lower_mask,
            key_mask=upper_mask,
            out_proj=self.out_lower,
            pair_features=pair_feat_l2u,
        )

        delta_upper = delta_upper * has_both_f
        delta_lower = delta_lower * has_both_f
        x_cross = torch.cat([upper + delta_upper, lower + delta_lower], dim=1)
        x_cross = torch.where(
            has_both_jaws.unsqueeze(-1).unsqueeze(-1), x_cross, x
        )  # per-sample identity
        x_cross = x_cross * mask_f

        ff_delta = self.ff(self.norm_ff(x_cross)) * mask_f
        x_ff = x_cross + ff_delta
        x_out = torch.where(has_both_jaws.unsqueeze(-1).unsqueeze(-1), x_ff, x)
        return x_out * mask_f


class _ToothGraphMessageBlock(nn.Module):
    """
    Small tooth-level message passing block used by v9 graph A/B experiments.

    The block is intentionally fixed-adjacency. In `opposite_only` mode it
    aggregates nearest opposite-jaw teeth. In `multiscale` mode it combines
    same-jaw local, opposite-jaw, and global KNN edges.
    """

    def __init__(
        self,
        d_model: int,
        hidden_dim: int,
        dropout: float,
        edge_mode: Literal["opposite_only", "multiscale"],
        opposite_k: int,
        same_jaw_local_k: int,
        knn_k: int,
        gate_init: float,
    ) -> None:
        super().__init__()
        if d_model <= 0:
            raise ValueError(f"d_model must be > 0, got {d_model}")
        if hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be > 0, got {hidden_dim}")
        if opposite_k <= 0:
            raise ValueError(f"opposite_k must be > 0, got {opposite_k}")
        edge_mode = str(edge_mode).strip().lower()
        if edge_mode not in {"opposite_only", "multiscale"}:
            raise ValueError(
                f"edge_mode must be opposite_only|multiscale, got {edge_mode!r}"
            )
        if same_jaw_local_k <= 0:
            raise ValueError(f"same_jaw_local_k must be > 0, got {same_jaw_local_k}")
        if knn_k <= 0:
            raise ValueError(f"knn_k must be > 0, got {knn_k}")
        if not (0.0 <= float(dropout) < 1.0):
            raise ValueError(f"dropout must be in [0,1), got {dropout}")
        self.d_model = int(d_model)
        self.edge_mode = edge_mode
        self.opposite_k = int(opposite_k)
        self.same_jaw_local_k = int(same_jaw_local_k)
        self.knn_k = int(knn_k)
        # distance, unit vector xyz, edge_type one-hot(3), same/opposite flags
        edge_dim = 9
        self.message_mlp = nn.Sequential(
            nn.Linear(2 * d_model + edge_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
        )
        self.update = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.gate = nn.Parameter(torch.tensor(float(gate_init), dtype=torch.float32))

    @staticmethod
    def _default_jaw_ids(
        *, batch_size: int, num_teeth: int, device: torch.device
    ) -> torch.Tensor:
        half = num_teeth // 2
        row = torch.cat(
            [
                torch.ones((half,), dtype=torch.long, device=device),
                torch.zeros((num_teeth - half,), dtype=torch.long, device=device),
            ],
            dim=0,
        )
        return row.unsqueeze(0).expand(batch_size, -1)

    def _edge_features(
        self,
        *,
        delta: torch.Tensor,
        dist: torch.Tensor,
        edge_type: int,
        same_jaw: torch.Tensor,
        opposite_jaw: torch.Tensor,
    ) -> torch.Tensor:
        unit = delta / dist.unsqueeze(-1)
        edge_type_onehot = torch.zeros(
            (int(dist.numel()), 3), dtype=delta.dtype, device=delta.device
        )
        edge_type_onehot[:, int(edge_type)] = 1.0
        same_flag = same_jaw.to(device=delta.device, dtype=delta.dtype).view(-1, 1)
        opp_flag = opposite_jaw.to(device=delta.device, dtype=delta.dtype).view(-1, 1)
        return torch.cat(
            [dist.unsqueeze(-1), unit, edge_type_onehot, same_flag, opp_flag],
            dim=-1,
        )

    @staticmethod
    def _append_unique_edges(
        bucket: list[tuple[torch.Tensor, torch.Tensor, int]],
        *,
        src_idx: torch.Tensor,
        metric: torch.Tensor,
        edge_type: int,
        k: int,
    ) -> None:
        if int(src_idx.numel()) == 0:
            return
        take_k = min(int(k), int(src_idx.numel()))
        take = torch.topk(metric, k=take_k, largest=False).indices
        bucket.append(
            (
                src_idx.index_select(0, take),
                metric.index_select(0, take),
                int(edge_type),
            )
        )

    def forward(
        self,
        x: torch.Tensor,
        tooth_mask: torch.Tensor,
        centers: torch.Tensor,
        jaw_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, num_teeth, d_model = x.shape
        if d_model != self.d_model:
            raise ValueError(f"Expected D={self.d_model}, got {d_model}")
        mask = tooth_mask.bool()
        if jaw_ids is None:
            jaw_ids = self._default_jaw_ids(
                batch_size=bsz, num_teeth=num_teeth, device=x.device
            )
        jaw_ids = jaw_ids.to(device=x.device, dtype=torch.long)
        centers = centers.to(device=x.device, dtype=x.dtype)
        out = torch.zeros_like(x)
        eps = x.new_tensor(1.0e-6)

        # T is tiny (32), so explicit per-sample loops are clearer and cheap.
        for b in range(bsz):
            valid_idx = torch.nonzero(mask[b], as_tuple=False).squeeze(-1)
            if int(valid_idx.numel()) == 0:
                continue
            for dst in valid_idx.tolist():
                dst_i = int(dst)
                dst_jaw = jaw_ids[b, dst_i]
                edge_specs: list[tuple[torch.Tensor, torch.Tensor, int]] = []

                opp_mask = mask[b] & (jaw_ids[b] != dst_jaw)
                opp_idx = torch.nonzero(opp_mask, as_tuple=False).squeeze(-1)
                if int(opp_idx.numel()) > 0:
                    opp_delta = centers[b, opp_idx] - centers[b, dst_i].unsqueeze(0)
                    opp_dist = torch.linalg.vector_norm(opp_delta, dim=-1).clamp_min(eps)
                    self._append_unique_edges(
                        edge_specs,
                        src_idx=opp_idx,
                        metric=opp_dist,
                        edge_type=1,
                        k=self.opposite_k,
                    )

                if self.edge_mode == "multiscale":
                    same_mask = mask[b] & (jaw_ids[b] == dst_jaw)
                    same_mask[dst_i] = False
                    same_idx = torch.nonzero(same_mask, as_tuple=False).squeeze(-1)
                    if int(same_idx.numel()) > 0:
                        slot_dist = (same_idx.to(dtype=x.dtype) - float(dst_i)).abs()
                        self._append_unique_edges(
                            edge_specs,
                            src_idx=same_idx,
                            metric=slot_dist,
                            edge_type=0,
                            k=self.same_jaw_local_k,
                        )

                    global_mask = mask[b].clone()
                    global_mask[dst_i] = False
                    global_idx = torch.nonzero(global_mask, as_tuple=False).squeeze(-1)
                    if int(global_idx.numel()) > 0:
                        global_delta = (
                            centers[b, global_idx] - centers[b, dst_i].unsqueeze(0)
                        )
                        global_dist = torch.linalg.vector_norm(
                            global_delta, dim=-1
                        ).clamp_min(eps)
                        self._append_unique_edges(
                            edge_specs,
                            src_idx=global_idx,
                            metric=global_dist,
                            edge_type=2,
                            k=self.knn_k,
                        )

                if len(edge_specs) == 0:
                    continue
                src_chunks: list[torch.Tensor] = []
                edge_chunks: list[torch.Tensor] = []
                for src_sel, _metric, edge_type in edge_specs:
                    delta = centers[b, src_sel] - centers[b, dst_i].unsqueeze(0)
                    dist = torch.linalg.vector_norm(delta, dim=-1).clamp_min(eps)
                    same_jaw = jaw_ids[b, src_sel] == dst_jaw
                    opposite_jaw = jaw_ids[b, src_sel] != dst_jaw
                    src_chunks.append(src_sel)
                    edge_chunks.append(
                        self._edge_features(
                            delta=delta,
                            dist=dist,
                            edge_type=edge_type,
                            same_jaw=same_jaw,
                            opposite_jaw=opposite_jaw,
                        )
                    )
                src_all = torch.cat(src_chunks, dim=0)
                edge = torch.cat(edge_chunks, dim=0)
                k = int(src_all.numel())
                dst_feat = x[b, dst_i].unsqueeze(0).expand(k, -1)
                src_feat = x[b, src_all]
                msg = self.message_mlp(torch.cat([dst_feat, src_feat, edge], dim=-1))
                out[b, dst_i] = msg.mean(dim=0)

        out = self.update(out) * mask.unsqueeze(-1).to(dtype=x.dtype)
        gate = torch.sigmoid(self.gate).to(dtype=x.dtype)
        return (x + gate * out) * mask.unsqueeze(-1).to(dtype=x.dtype)


class ToothTransformer(nn.Module):
    """
    Tooth-level decoder for inter-tooth context modeling.

    Decoder modes:
    - `legacy_transformer`: v3-compatible global transformer-only path.
    - `jaw_local_global`: jaw-local Conv1d stack + small global transformer.
    """

    def __init__(
        self,
        num_teeth: int = 32,
        encoder_dim: int = 256,
        d_model: int = 192,
        n_heads: int = 6,
        depth: int = 4,
        decoder_mode: Literal[
            "legacy_transformer", "jaw_local_global"
        ] = "jaw_local_global",
        global_depth: int = 2,
        global_attention_mode: Literal["standard", "spatial_bias"] = "standard",
        decoder_block_schedule: tuple[str, ...] = (),
        spatial_bias_feature_mode: Literal["dist_only", "dist_samejaw"] = "dist_only",
        spatial_bias_hidden: int = 16,
        spatial_bias_init_scale: float = 0.0,
        local_jaw_block_type: Literal["conv1d", "none"] = "conv1d",
        local_jaw_depth: int = 2,
        local_jaw_kernel_size: int = 3,
        local_jaw_dropout: float = 0.1,
        ff_mult: int = 4,
        dropout: float = 0.1,
        use_jaw_embedding: bool = True,
        use_mlp_rot_head: bool = False,
        use_mlp_trans_head: bool = False,
        rot_head_hidden_dims: tuple[int, ...] = (192, 192),
        trans_head_hidden_dims: tuple[int, ...] = (192, 192),
        rot_head_use_raw_token_skip: bool = False,
        trans_head_use_raw_token_skip: bool = False,
        use_occlusal_direction: bool = False,
        use_buccal_direction: bool = False,
        use_direction_pos_mlp: bool = False,
        direction_pos_mlp_hidden: int = 192,
        decoder_use_direction_token_concat: bool = False,
        head_use_direction_skip: bool = False,
        tanh_translation: bool = False,
        use_jaw_tokens: bool = False,
        jaw_token_init_mode: Literal[
            "pooled_plus_learned", "learned_only"
        ] = "pooled_plus_learned",
        jaw_tokens_to_heads: bool = True,
        jaw_token_head_fusion: Literal["concat", "none"] = "concat",
        use_bite_features: bool = False,
        bite_feature_mode: Literal["signed_cm_delta"] = "signed_cm_delta",
        bite_feature_hidden: int = 128,
        use_cross_jaw_attention: bool = False,
        cross_jaw_num_blocks: int = 1,
        cross_jaw_num_heads: int = 4,
        cross_jaw_d_ff: int = 512,
        cross_jaw_dropout: float = 0.0,
        cross_jaw_use_distance_bias: bool = True,
        cross_jaw_alpha_init: float = -2.0,
        cross_jaw_bias_alpha_init: float = -2.0,
        cross_jaw_bias_mlp_hidden: int = 32,
        cross_jaw_bias_feature_mode: Literal[
            "dist_log_inv", "dist_h_v_decomposed"
        ] = "dist_log_inv",
        cross_jaw_locked_query_mode: Literal["normal", "key_value_only"] = "normal",
        tooth_graph_integration_mode: Literal[
            "none", "replace_cross_jaw", "post_decoder_residual"
        ] = "none",
        tooth_graph_layers: int = 2,
        tooth_graph_hidden: int = 256,
        tooth_graph_dropout: float = 0.1,
        tooth_graph_edge_mode: Literal["opposite_only", "multiscale"] = "opposite_only",
        tooth_graph_opposite_k: int = 2,
        tooth_graph_same_jaw_local_k: int = 2,
        tooth_graph_knn_k: int = 4,
        tooth_graph_gate_init: float = -2.0,
        use_locked_teeth_embedding: bool = False,
        hard_lock_outputs: bool = False,
        locked_embedding_init: Literal["zero", "small_normal"] = "zero",
        translation_scale: float = 0.05,
        trans_head_output_init: Literal["default", "zero", "small_normal"] = "default",
        trans_head_output_init_std: float = 1e-3,
        trans_head_zero_init: Optional[bool] = None,
    ) -> None:
        """
        Args:
            num_teeth: Number of tooth slots `T`.
            encoder_dim: Dimension of per-tooth encoder output.
            d_model: Transformer token dimension.
            n_heads: Number of attention heads.
            depth: Legacy transformer depth (`decoder_mode='legacy_transformer'`).
            decoder_mode: Decoder path selector.
            global_depth: Global transformer depth (`decoder_mode='jaw_local_global'`).
            global_attention_mode: Global attention path:
                - `standard`: regular TransformerEncoder
                - `spatial_bias`: custom geometry-aware attention
            decoder_block_schedule: Optional explicit v13 stage order. Empty keeps
                legacy order: all global blocks, then all cross-jaw blocks.
            spatial_bias_feature_mode: Pair features for spatial bias:
                `dist_only|dist_samejaw`.
            spatial_bias_hidden: Hidden width of spatial-bias MLP.
            spatial_bias_init_scale: Initial value for learnable alpha multiplier.
            local_jaw_block_type: Jaw-local block type (`conv1d|none`).
            local_jaw_depth: Number of jaw-local blocks per jaw.
            local_jaw_kernel_size: Conv1d kernel size for jaw-local blocks.
            local_jaw_dropout: Dropout inside jaw-local blocks.
            ff_mult: Feed-forward width multiplier (`dim_ff = d_model * ff_mult`).
            dropout: Dropout probability in transformer layers.
            use_jaw_embedding: Whether to add upper/lower jaw embedding (0/1).
            use_mlp_rot_head: If true, use MLP rotation head instead of single linear.
            use_mlp_trans_head: If true, use MLP translation head instead of single linear.
            rot_head_hidden_dims: Hidden layer sizes for MLP rotation head.
            trans_head_hidden_dims: Hidden layer sizes for MLP translation head.
            rot_head_use_raw_token_skip: If true, append raw token
                `[tooth_code, center_xyz]` to rotation-head input.
            trans_head_use_raw_token_skip: If true, append raw token
                `[tooth_code, center_xyz]` to translation-head input.
            tanh_translation: If true, apply `tanh` to translation head output.
            use_jaw_tokens: Enable upper/lower jaw tokens in global attention path.
            jaw_token_init_mode: Jaw-token init mode:
                `pooled_plus_learned|learned_only`.
            jaw_tokens_to_heads: If true, expose jaw tokens to prediction heads.
            jaw_token_head_fusion: Jaw fusion mode in heads (`concat|none`).
            use_bite_features: Enable bite-feature branch added before global attention.
            bite_feature_mode: Bite-feature mode (`signed_cm_delta` in v1).
            bite_feature_hidden: Hidden width of bite-feature MLP.
            use_cross_jaw_attention: Enable tooth-only cross-jaw attention stack.
            cross_jaw_num_blocks: Number of cross-jaw blocks.
            cross_jaw_num_heads: Attention heads inside each cross-jaw block.
            cross_jaw_d_ff: FFN hidden width in cross-jaw blocks.
            cross_jaw_dropout: Dropout inside cross-jaw blocks.
            cross_jaw_use_distance_bias: Enable world-space distance-bias in cross-jaw attention.
            cross_jaw_alpha_init: Initial logit for per-block residual gate alpha.
            cross_jaw_bias_alpha_init: Initial logit for per-block distance-bias alpha.
            cross_jaw_bias_mlp_hidden: Hidden width of cross-jaw bias MLP.
            cross_jaw_bias_feature_mode: Cross-jaw bias pair-feature mode.
            translation_scale: Always-applied scalar multiplier for translation output.
            trans_head_output_init: Output-layer init mode for translation head:
                `default|zero|small_normal`.
            trans_head_output_init_std: Std for `small_normal` init mode.
            trans_head_zero_init: Legacy alias for compatibility:
                true -> `trans_head_output_init=zero`,
                false -> `trans_head_output_init=default`.

        Raises:
            ValueError: If hyperparameters are inconsistent.
        """
        super().__init__()
        if d_model <= 0:
            raise ValueError(f"d_model must be > 0, got {d_model}")
        if n_heads <= 0:
            raise ValueError(f"n_heads must be > 0, got {n_heads}")
        if d_model % n_heads != 0:
            raise ValueError(
                f"d_model must be divisible by n_heads for MHA, got d_model={d_model}, n_heads={n_heads}"
            )
        if ff_mult <= 0:
            raise ValueError(f"ff_mult must be > 0, got {ff_mult}")
        if not (0.0 <= dropout < 1.0):
            raise ValueError(f"dropout must be in [0, 1), got {dropout}")
        if translation_scale <= 0:
            raise ValueError(f"translation_scale must be > 0, got {translation_scale}")
        if trans_head_output_init_std <= 0:
            raise ValueError(
                f"trans_head_output_init_std must be > 0, got {trans_head_output_init_std}"
            )
        if decoder_mode not in {"legacy_transformer", "jaw_local_global"}:
            raise ValueError(
                f"Unknown decoder_mode={decoder_mode}. Use legacy_transformer|jaw_local_global"
            )
        if global_attention_mode not in {"standard", "spatial_bias"}:
            raise ValueError(
                f"Unknown global_attention_mode={global_attention_mode}. Use standard|spatial_bias"
            )
        if decoder_block_schedule is None:
            decoder_block_schedule = ()
        if isinstance(decoder_block_schedule, str):
            raise ValueError("decoder_block_schedule must be a sequence, not a string")
        decoder_block_schedule = tuple(
            str(token).strip().lower() for token in decoder_block_schedule
        )
        invalid_schedule_tokens = [
            token
            for token in decoder_block_schedule
            if token not in {"global", "cross_jaw"}
        ]
        if invalid_schedule_tokens:
            raise ValueError(
                "decoder_block_schedule contains invalid tokens "
                f"{invalid_schedule_tokens!r}; allowed tokens are global|cross_jaw"
            )
        if len(decoder_block_schedule) > 6:
            raise ValueError(
                "decoder_block_schedule supports at most 6 stages, "
                f"got {len(decoder_block_schedule)}"
            )
        if decoder_block_schedule:
            if decoder_mode != "jaw_local_global":
                raise ValueError(
                    "Non-empty decoder_block_schedule requires "
                    "decoder_mode=jaw_local_global"
                )
            if global_attention_mode != "spatial_bias":
                raise ValueError(
                    "Non-empty decoder_block_schedule currently supports only "
                    "global_attention_mode=spatial_bias"
                )
            if decoder_block_schedule.count("global") != int(global_depth):
                raise ValueError(
                    "decoder_block_schedule global token count must match "
                    f"global_depth={global_depth}, got "
                    f"{decoder_block_schedule.count('global')}"
                )
            if decoder_block_schedule.count("cross_jaw") != int(cross_jaw_num_blocks):
                raise ValueError(
                    "decoder_block_schedule cross_jaw token count must match "
                    f"cross_jaw_num_blocks={cross_jaw_num_blocks}, got "
                    f"{decoder_block_schedule.count('cross_jaw')}"
                )
            if decoder_block_schedule.count("cross_jaw") > 0 and not bool(
                use_cross_jaw_attention
            ):
                raise ValueError(
                    "decoder_block_schedule contains cross_jaw but "
                    "use_cross_jaw_attention=false"
                )
        if spatial_bias_feature_mode not in {"dist_only", "dist_samejaw"}:
            raise ValueError(
                "Unknown spatial_bias_feature_mode="
                f"{spatial_bias_feature_mode}. Use dist_only|dist_samejaw"
            )
        if local_jaw_block_type not in {"conv1d", "none"}:
            raise ValueError(
                f"Unknown local_jaw_block_type={local_jaw_block_type}. Use conv1d|none"
            )
        if depth <= 0:
            raise ValueError(f"depth must be > 0, got {depth}")
        if global_depth <= 0:
            raise ValueError(f"global_depth must be > 0, got {global_depth}")
        if local_jaw_depth < 0:
            raise ValueError(f"local_jaw_depth must be >= 0, got {local_jaw_depth}")
        rot_head_hidden_dims = tuple(int(d) for d in rot_head_hidden_dims)
        trans_head_hidden_dims = tuple(int(d) for d in trans_head_hidden_dims)
        if use_mlp_rot_head and len(rot_head_hidden_dims) == 0:
            raise ValueError(
                "rot_head_hidden_dims must be non-empty when use_mlp_rot_head=True"
            )
        if use_mlp_trans_head and len(trans_head_hidden_dims) == 0:
            raise ValueError(
                "trans_head_hidden_dims must be non-empty when use_mlp_trans_head=True"
            )
        if any(d <= 0 for d in rot_head_hidden_dims):
            raise ValueError(
                f"rot_head_hidden_dims values must be > 0, got {rot_head_hidden_dims}"
            )
        if any(d <= 0 for d in trans_head_hidden_dims):
            raise ValueError(
                f"trans_head_hidden_dims values must be > 0, got {trans_head_hidden_dims}"
            )
        if int(direction_pos_mlp_hidden) <= 0:
            raise ValueError(
                f"direction_pos_mlp_hidden must be > 0, got {direction_pos_mlp_hidden}"
            )
        if int(spatial_bias_hidden) <= 0:
            raise ValueError(
                f"spatial_bias_hidden must be > 0, got {spatial_bias_hidden}"
            )
        if jaw_token_init_mode not in {"pooled_plus_learned", "learned_only"}:
            raise ValueError(
                f"Unknown jaw_token_init_mode={jaw_token_init_mode}. Use pooled_plus_learned|learned_only"
            )
        if jaw_token_head_fusion not in {"concat", "none"}:
            raise ValueError(
                f"Unknown jaw_token_head_fusion={jaw_token_head_fusion}. Use concat|none"
            )
        if bite_feature_mode not in {"signed_cm_delta"}:
            raise ValueError(
                f"Unknown bite_feature_mode={bite_feature_mode}. Use signed_cm_delta"
            )
        if int(bite_feature_hidden) <= 0:
            raise ValueError(
                f"bite_feature_hidden must be > 0, got {bite_feature_hidden}"
            )
        if int(cross_jaw_num_blocks) <= 0:
            raise ValueError(
                f"cross_jaw_num_blocks must be > 0, got {cross_jaw_num_blocks}"
            )
        if int(cross_jaw_num_heads) <= 0:
            raise ValueError(
                f"cross_jaw_num_heads must be > 0, got {cross_jaw_num_heads}"
            )
        if d_model % int(cross_jaw_num_heads) != 0:
            raise ValueError(
                "d_model must be divisible by cross_jaw_num_heads, "
                f"got d_model={d_model}, cross_jaw_num_heads={cross_jaw_num_heads}"
            )
        if int(cross_jaw_d_ff) <= 0:
            raise ValueError(f"cross_jaw_d_ff must be > 0, got {cross_jaw_d_ff}")
        if not (0.0 <= float(cross_jaw_dropout) < 1.0):
            raise ValueError(
                f"cross_jaw_dropout must be in [0,1), got {cross_jaw_dropout}"
            )
        if int(cross_jaw_bias_mlp_hidden) <= 0:
            raise ValueError(
                "cross_jaw_bias_mlp_hidden must be > 0, "
                f"got {cross_jaw_bias_mlp_hidden}"
            )
        cross_jaw_bias_feature_mode = str(cross_jaw_bias_feature_mode).strip().lower()
        if cross_jaw_bias_feature_mode not in {
            "dist_log_inv",
            "dist_h_v_decomposed",
        }:
            raise ValueError(
                "cross_jaw_bias_feature_mode must be one of "
                "dist_log_inv|dist_h_v_decomposed, "
                f"got {cross_jaw_bias_feature_mode!r}"
            )
        cross_jaw_locked_query_mode = str(cross_jaw_locked_query_mode).strip().lower()
        if cross_jaw_locked_query_mode not in {"normal", "key_value_only"}:
            raise ValueError(
                "cross_jaw_locked_query_mode must be one of normal|key_value_only, "
                f"got {cross_jaw_locked_query_mode!r}"
            )
        graph_mode = str(tooth_graph_integration_mode).strip().lower()
        if graph_mode not in {"none", "replace_cross_jaw", "post_decoder_residual"}:
            raise ValueError(
                "tooth_graph_integration_mode must be one of "
                "none|replace_cross_jaw|post_decoder_residual, "
                f"got {tooth_graph_integration_mode!r}"
            )
        if decoder_block_schedule.count("cross_jaw") > 0 and graph_mode == "replace_cross_jaw":
            raise ValueError(
                "decoder_block_schedule contains cross_jaw, but "
                "tooth_graph_integration_mode=replace_cross_jaw disables "
                "cross-jaw blocks."
            )
        if int(tooth_graph_layers) <= 0:
            raise ValueError(f"tooth_graph_layers must be > 0, got {tooth_graph_layers}")
        if int(tooth_graph_hidden) <= 0:
            raise ValueError(f"tooth_graph_hidden must be > 0, got {tooth_graph_hidden}")
        if not (0.0 <= float(tooth_graph_dropout) < 1.0):
            raise ValueError(f"tooth_graph_dropout must be in [0,1), got {tooth_graph_dropout}")
        graph_edge_mode = str(tooth_graph_edge_mode).strip().lower()
        if graph_edge_mode not in {"opposite_only", "multiscale"}:
            raise ValueError(
                "tooth_graph_edge_mode must be one of opposite_only|multiscale, "
                f"got {tooth_graph_edge_mode!r}"
            )
        if int(tooth_graph_opposite_k) <= 0:
            raise ValueError(
                f"tooth_graph_opposite_k must be > 0, got {tooth_graph_opposite_k}"
            )
        if int(tooth_graph_same_jaw_local_k) <= 0:
            raise ValueError(
                "tooth_graph_same_jaw_local_k must be > 0, "
                f"got {tooth_graph_same_jaw_local_k}"
            )
        if int(tooth_graph_knn_k) <= 0:
            raise ValueError(f"tooth_graph_knn_k must be > 0, got {tooth_graph_knn_k}")
        locked_embedding_init = str(locked_embedding_init).strip().lower()
        if locked_embedding_init not in {"zero", "small_normal"}:
            raise ValueError(
                "locked_embedding_init must be one of zero|small_normal, "
                f"got {locked_embedding_init!r}"
            )
        if jaw_token_head_fusion == "concat" and not bool(jaw_tokens_to_heads):
            raise ValueError(
                "jaw_token_head_fusion=concat requires jaw_tokens_to_heads=true"
            )
        uses_new_modules = bool(
            global_attention_mode == "spatial_bias"
            or use_jaw_tokens
            or use_bite_features
            or use_cross_jaw_attention
            or graph_mode != "none"
        )
        if uses_new_modules and decoder_mode != "jaw_local_global":
            raise ValueError(
                "A/B/C/cross-jaw v1 modules require decoder_mode=jaw_local_global, "
                f"got decoder_mode={decoder_mode}"
            )

        self.num_teeth = num_teeth
        self.use_jaw_embedding = use_jaw_embedding
        self.tanh_translation = tanh_translation
        self.translation_scale = float(translation_scale)
        self.decoder_mode = decoder_mode
        self.global_attention_mode = str(global_attention_mode).strip().lower()
        self.decoder_block_schedule = decoder_block_schedule
        schedule_codes = torch.zeros(6, dtype=torch.long)
        for idx, token in enumerate(self.decoder_block_schedule):
            schedule_codes[idx] = 1 if token == "global" else 2
        self.register_buffer(
            "_decoder_schedule_len",
            torch.tensor(len(self.decoder_block_schedule), dtype=torch.long),
            persistent=True,
        )
        self.register_buffer(
            "_decoder_schedule_codes",
            schedule_codes,
            persistent=True,
        )
        self.spatial_bias_feature_mode = str(spatial_bias_feature_mode).strip().lower()
        self.spatial_bias_hidden = int(spatial_bias_hidden)
        self.spatial_bias_init_scale = float(spatial_bias_init_scale)
        self.local_jaw_block_type = local_jaw_block_type
        self.use_mlp_rot_head = use_mlp_rot_head
        self.use_mlp_trans_head = use_mlp_trans_head
        self.rot_head_use_raw_token_skip = bool(rot_head_use_raw_token_skip)
        self.trans_head_use_raw_token_skip = bool(trans_head_use_raw_token_skip)
        self.use_occlusal_direction = bool(use_occlusal_direction)
        self.use_buccal_direction = bool(use_buccal_direction)
        self.use_direction_pos_mlp = bool(use_direction_pos_mlp)
        self.decoder_use_direction_token_concat = bool(
            decoder_use_direction_token_concat
        )
        self.head_use_direction_skip = bool(head_use_direction_skip)
        self.use_jaw_tokens = bool(use_jaw_tokens)
        self.jaw_token_init_mode = str(jaw_token_init_mode).strip().lower()
        self.jaw_tokens_to_heads = bool(jaw_tokens_to_heads)
        self.jaw_token_head_fusion = str(jaw_token_head_fusion).strip().lower()
        self.use_bite_features = bool(use_bite_features)
        self.bite_feature_mode = str(bite_feature_mode).strip().lower()
        self.use_cross_jaw_attention = bool(use_cross_jaw_attention)
        self.cross_jaw_num_blocks = int(cross_jaw_num_blocks)
        self.cross_jaw_num_heads = int(cross_jaw_num_heads)
        self.cross_jaw_d_ff = int(cross_jaw_d_ff)
        self.cross_jaw_dropout = float(cross_jaw_dropout)
        self.cross_jaw_use_distance_bias = bool(cross_jaw_use_distance_bias)
        self.cross_jaw_alpha_init = float(cross_jaw_alpha_init)
        self.cross_jaw_bias_alpha_init = float(cross_jaw_bias_alpha_init)
        self.cross_jaw_bias_mlp_hidden = int(cross_jaw_bias_mlp_hidden)
        self.cross_jaw_bias_feature_mode = cross_jaw_bias_feature_mode
        self.cross_jaw_locked_query_mode = cross_jaw_locked_query_mode
        self._last_cross_jaw_normal_valid_rate: Optional[float] = None
        self.tooth_graph_integration_mode = graph_mode
        self.tooth_graph_layers = int(tooth_graph_layers)
        self.tooth_graph_hidden = int(tooth_graph_hidden)
        self.tooth_graph_dropout = float(tooth_graph_dropout)
        self.tooth_graph_edge_mode = graph_edge_mode
        self.tooth_graph_opposite_k = int(tooth_graph_opposite_k)
        self.tooth_graph_same_jaw_local_k = int(tooth_graph_same_jaw_local_k)
        self.tooth_graph_knn_k = int(tooth_graph_knn_k)
        self.tooth_graph_gate_init = float(tooth_graph_gate_init)
        self.use_locked_teeth_embedding = bool(use_locked_teeth_embedding)
        self.hard_lock_outputs = bool(hard_lock_outputs)
        self.locked_embedding_init = locked_embedding_init
        self.direction_dim = (
            int(self.use_occlusal_direction) * 3 + int(self.use_buccal_direction) * 3
        )
        if self.use_direction_pos_mlp and self.direction_dim == 0:
            raise ValueError(
                "use_direction_pos_mlp=true requires at least one of "
                "use_occlusal_direction/use_buccal_direction."
            )
        if self.head_use_direction_skip and self.direction_dim == 0:
            raise ValueError(
                "head_use_direction_skip=true requires at least one of "
                "use_occlusal_direction/use_buccal_direction."
            )
        self.decoder_token_dim = (
            encoder_dim
            + 3
            + (self.direction_dim if self.decoder_use_direction_token_concat else 0)
        )
        self.head_skip_dim = (
            encoder_dim
            + 3
            + (self.direction_dim if self.head_use_direction_skip else 0)
        )
        self.trans_head_output_init_mode = _resolve_trans_output_init_mode(
            trans_head_output_init=trans_head_output_init,
            trans_head_zero_init=trans_head_zero_init,
        )
        self.trans_head_output_init_std = float(trans_head_output_init_std)

        # Decoder token uses fixed geometry [tooth_code, center_xyz] and optionally directions.
        self.input_proj = nn.Linear(self.decoder_token_dim, d_model)
        self.tooth_id_embedding = nn.Embedding(num_teeth, d_model)
        self.center_pos_mlp = nn.Sequential(
            nn.Linear(3, d_model),
            nn.ReLU(inplace=True),
            nn.Linear(d_model, d_model),
        )
        if self.use_direction_pos_mlp and self.direction_dim > 0:
            self.dir_pos_mlp = nn.Sequential(
                nn.Linear(self.direction_dim, int(direction_pos_mlp_hidden)),
                nn.ReLU(inplace=True),
                nn.Linear(int(direction_pos_mlp_hidden), d_model),
            )
        else:
            self.dir_pos_mlp = None
        if use_jaw_embedding:
            self.jaw_embedding = nn.Embedding(2, d_model)
        else:
            self.jaw_embedding = None
        if self.use_locked_teeth_embedding:
            self.locked_embedding = nn.Parameter(torch.zeros(d_model))
            if self.locked_embedding_init == "small_normal":
                nn.init.normal_(self.locked_embedding, mean=0.0, std=1.0e-3)
        else:
            self.register_parameter("locked_embedding", None)
        if self.use_bite_features:
            self.bite_mlp = nn.Sequential(
                nn.Linear(3, int(bite_feature_hidden)),
                nn.GELU(),
                nn.Linear(int(bite_feature_hidden), d_model),
            )
        else:
            self.bite_mlp = None
        if self.use_jaw_tokens:
            self.jaw_upper_token = nn.Parameter(torch.zeros(d_model))
            self.jaw_lower_token = nn.Parameter(torch.zeros(d_model))
            nn.init.normal_(self.jaw_upper_token, mean=0.0, std=0.02)
            nn.init.normal_(self.jaw_lower_token, mean=0.0, std=0.02)
        else:
            self.jaw_upper_token = None
            self.jaw_lower_token = None

        if decoder_mode == "legacy_transformer":
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=d_model * ff_mult,
                dropout=dropout,
                batch_first=True,
                norm_first=False,
            )
            self.transformer = nn.TransformerEncoder(enc_layer, num_layers=depth)
            self.global_transformer = None
            self.spatial_global_blocks = nn.ModuleList()
        else:
            if self.global_attention_mode == "standard":
                enc_layer = nn.TransformerEncoderLayer(
                    d_model=d_model,
                    nhead=n_heads,
                    dim_feedforward=d_model * ff_mult,
                    dropout=dropout,
                    batch_first=True,
                    norm_first=False,
                )
                self.global_transformer = nn.TransformerEncoder(
                    enc_layer, num_layers=global_depth
                )
                self.spatial_global_blocks = nn.ModuleList()
            else:
                self.global_transformer = None
                self.spatial_global_blocks = nn.ModuleList(
                    [
                        _SpatialBiasTransformerBlock(
                            d_model=d_model,
                            n_heads=n_heads,
                            ff_mult=ff_mult,
                            dropout=dropout,
                            feature_mode=self.spatial_bias_feature_mode,
                            spatial_hidden=self.spatial_bias_hidden,
                            spatial_init_scale=self.spatial_bias_init_scale,
                        )
                        for _ in range(global_depth)
                    ]
                )
            self.transformer = None

        if decoder_mode == "jaw_local_global" and local_jaw_block_type == "conv1d":
            self.upper_local_blocks = nn.ModuleList(
                [
                    _ResidualJawConv1DBlock(
                        d_model=d_model,
                        kernel_size=local_jaw_kernel_size,
                        dropout=local_jaw_dropout,
                    )
                    for _ in range(local_jaw_depth)
                ]
            )
            self.lower_local_blocks = nn.ModuleList(
                [
                    _ResidualJawConv1DBlock(
                        d_model=d_model,
                        kernel_size=local_jaw_kernel_size,
                        dropout=local_jaw_dropout,
                    )
                    for _ in range(local_jaw_depth)
                ]
            )
        else:
            self.upper_local_blocks = nn.ModuleList()
            self.lower_local_blocks = nn.ModuleList()

        effective_use_cross_jaw = bool(
            self.use_cross_jaw_attention
            and self.tooth_graph_integration_mode != "replace_cross_jaw"
        )
        if self.use_cross_jaw_attention and not effective_use_cross_jaw:
            # replace_cross_jaw is a budget-matched A/B: graph block takes the
            # role of cross-jaw attention instead of stacking extra capacity.
            self.use_cross_jaw_attention = False

        if effective_use_cross_jaw:
            self.cross_jaw_blocks = nn.ModuleList(
                [
                    _CrossJawAttentionBlock(
                        d_model=d_model,
                        num_heads=self.cross_jaw_num_heads,
                        d_ff=self.cross_jaw_d_ff,
                        dropout=self.cross_jaw_dropout,
                        use_distance_bias=self.cross_jaw_use_distance_bias,
                        bias_mlp_hidden=self.cross_jaw_bias_mlp_hidden,
                        bias_alpha_init=self.cross_jaw_bias_alpha_init,
                        bias_feature_mode=self.cross_jaw_bias_feature_mode,
                    )
                    for _ in range(self.cross_jaw_num_blocks)
                ]
            )
            self.cross_jaw_gates = nn.ParameterList(
                [
                    nn.Parameter(
                        torch.tensor(self.cross_jaw_alpha_init, dtype=torch.float32)
                    )
                    for _ in range(self.cross_jaw_num_blocks)
                ]
            )
        else:
            self.cross_jaw_blocks = nn.ModuleList()
            self.cross_jaw_gates = nn.ParameterList()

        if self.tooth_graph_integration_mode != "none":
            self.tooth_graph_blocks = nn.ModuleList(
                [
                    _ToothGraphMessageBlock(
                        d_model=d_model,
                        hidden_dim=self.tooth_graph_hidden,
                        dropout=self.tooth_graph_dropout,
                        edge_mode=self.tooth_graph_edge_mode,
                        opposite_k=self.tooth_graph_opposite_k,
                        same_jaw_local_k=self.tooth_graph_same_jaw_local_k,
                        knn_k=self.tooth_graph_knn_k,
                        gate_init=self.tooth_graph_gate_init,
                    )
                    for _ in range(self.tooth_graph_layers)
                ]
            )
        else:
            self.tooth_graph_blocks = nn.ModuleList()

        self.use_jaw_head_concat = bool(
            self.use_jaw_tokens
            and self.jaw_tokens_to_heads
            and self.jaw_token_head_fusion == "concat"
        )
        jaw_head_dim = d_model if self.use_jaw_head_concat else 0
        rot_head_input_dim = (
            d_model
            + jaw_head_dim
            + (self.head_skip_dim if self.rot_head_use_raw_token_skip else 0)
        )
        if use_mlp_rot_head:
            self.rot_head = _build_head_mlp(
                input_dim=rot_head_input_dim,
                hidden_dims=rot_head_hidden_dims,
                out_dim=4,
                dropout=dropout,
            )
        else:
            self.rot_head = nn.Linear(rot_head_input_dim, 4)

        trans_head_input_dim = (
            d_model
            + jaw_head_dim
            + (self.head_skip_dim if self.trans_head_use_raw_token_skip else 0)
        )
        if use_mlp_trans_head:
            self.trans_head = _build_head_mlp(
                input_dim=trans_head_input_dim,
                hidden_dims=trans_head_hidden_dims,
                out_dim=3,
                dropout=dropout,
            )
        else:
            self.trans_head = nn.Linear(trans_head_input_dim, 3)

        _init_last_linear(
            self.trans_head,
            mode=self.trans_head_output_init_mode,
            std=self.trans_head_output_init_std,
        )

    def _default_or_validated_jaw_ids(
        self,
        jaw_ids: Optional[torch.Tensor],
        batch_size: int,
        t: int,
        device: torch.device,
    ) -> torch.Tensor:
        """
        Resolve jaw ids for decoder token construction.

        Behavior:
        - If `jaw_ids is None`, build default slot-based ids:
          first half upper (`1`), second half lower (`0`).
        - If `decoder_mode='jaw_local_global'`, additionally enforce that the
          provided ids follow the same slot ordering, because jaw-local Conv1d
          blocks split the sequence exactly in half.

        Args:
            jaw_ids: Optional jaw-id tensor `(B, T)`.
            batch_size: Current batch size `B`.
            t: Number of tooth slots `T`.
            device: Device used for default tensor creation.

        Returns:
            Jaw-id tensor of shape `(B, T)`.

        Raises:
            ValueError: If provided shape is invalid or jaw ordering is
                incompatible with `jaw_local_global` mode.
        """
        if jaw_ids is None:
            half = t // 2
            return torch.cat(
                [
                    torch.ones((batch_size, half), dtype=torch.long, device=device),
                    torch.zeros(
                        (batch_size, t - half), dtype=torch.long, device=device
                    ),
                ],
                dim=1,
            )
        if jaw_ids.shape != (batch_size, t):
            raise ValueError(
                f"jaw_ids shape must be (B,T)=({batch_size},{t}), got {tuple(jaw_ids.shape)}"
            )
        if self.decoder_mode == "jaw_local_global":
            half = t // 2
            expected = (
                torch.cat(
                    [
                        torch.ones((half,), dtype=jaw_ids.dtype, device=jaw_ids.device),
                        torch.zeros(
                            (t - half,), dtype=jaw_ids.dtype, device=jaw_ids.device
                        ),
                    ],
                    dim=0,
                )
                .unsqueeze(0)
                .expand(batch_size, t)
            )
            if not torch.equal(jaw_ids, expected):
                raise ValueError(
                    "decoder_mode='jaw_local_global' currently requires slot-ordered jaw_ids "
                    "(first half upper=1, second half lower=0)."
                )
        return jaw_ids

    def _apply_jaw_local_blocks(
        self, x: torch.Tensor, tooth_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Apply jaw-local residual blocks independently to upper and lower jaws.

        Args:
            x: Token tensor `(B, T, D)`.
            tooth_mask: Boolean tooth-presence mask `(B, T)`.

        Returns:
            Token tensor `(B, T, D)` after separate upper/lower processing.

        Notes:
            Missing teeth are re-masked after each residual block so padded slots
            do not accumulate arbitrary activations across layers.
        """
        b, t, _ = x.shape
        half = t // 2
        upper = x[:, :half, :]
        lower = x[:, half:, :]
        upper_mask = tooth_mask[:, :half].unsqueeze(-1).to(dtype=x.dtype)
        lower_mask = tooth_mask[:, half:].unsqueeze(-1).to(dtype=x.dtype)

        for block in self.upper_local_blocks:
            upper = block(upper)
            upper = upper * upper_mask
        for block in self.lower_local_blocks:
            lower = block(lower)
            lower = lower * lower_mask

        return torch.cat([upper, lower], dim=1)

    def _compute_jaw_statistics(
        self,
        token_source: torch.Tensor,
        centers: torch.Tensor,
        tooth_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Compute per-jaw pooled tokens, centers of mass and validity flags."""
        b, t, d = token_source.shape
        half = t // 2
        lower_len = t - half

        upper_mask_bool = tooth_mask[:, :half].bool()
        lower_mask_bool = tooth_mask[:, half:].bool()
        upper_mask_f = upper_mask_bool.unsqueeze(-1).to(dtype=token_source.dtype)
        lower_mask_f = lower_mask_bool.unsqueeze(-1).to(dtype=token_source.dtype)

        upper_count = upper_mask_f.sum(dim=1)  # (B, 1)
        lower_count = lower_mask_f.sum(dim=1)  # (B, 1)
        upper_valid = upper_count.squeeze(-1) > 0.0  # (B,)
        lower_valid = lower_count.squeeze(-1) > 0.0  # (B,)

        upper_pool = (token_source[:, :half, :] * upper_mask_f).sum(
            dim=1
        ) / upper_count.clamp(min=1.0)
        lower_pool = (token_source[:, half:, :] * lower_mask_f).sum(
            dim=1
        ) / lower_count.clamp(min=1.0)

        centers_upper = centers[:, :half, :]
        centers_lower = centers[:, half:, :]
        upper_mask_center = upper_mask_bool.unsqueeze(-1).to(dtype=centers.dtype)
        lower_mask_center = lower_mask_bool.unsqueeze(-1).to(dtype=centers.dtype)
        upper_cm = (centers_upper * upper_mask_center).sum(dim=1) / upper_count.to(
            dtype=centers.dtype
        ).clamp(min=1.0)
        lower_cm = (centers_lower * lower_mask_center).sum(dim=1) / lower_count.to(
            dtype=centers.dtype
        ).clamp(min=1.0)

        upper_pool = torch.where(
            upper_valid.unsqueeze(-1),
            upper_pool,
            torch.zeros_like(upper_pool),
        )
        lower_pool = torch.where(
            lower_valid.unsqueeze(-1),
            lower_pool,
            torch.zeros_like(lower_pool),
        )
        upper_cm = torch.where(
            upper_valid.unsqueeze(-1),
            upper_cm,
            torch.zeros_like(upper_cm),
        )
        lower_cm = torch.where(
            lower_valid.unsqueeze(-1),
            lower_cm,
            torch.zeros_like(lower_cm),
        )
        return {
            "upper_pool": upper_pool,  # (B, D)
            "lower_pool": lower_pool,  # (B, D)
            "upper_cm": upper_cm,  # (B, 3)
            "lower_cm": lower_cm,  # (B, 3)
            "upper_valid": upper_valid,  # (B,)
            "lower_valid": lower_valid,  # (B,)
            "half": torch.tensor(half, device=token_source.device, dtype=torch.long),
            "lower_len": torch.tensor(
                lower_len, device=token_source.device, dtype=torch.long
            ),
        }

    def _compute_case_occlusal_normals(
        self,
        *,
        occlusal_dirs: Optional[torch.Tensor],
        tooth_mask: torch.Tensor,
    ) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Compute one sign-aligned input-frame occlusal normal per case."""
        if (
            occlusal_dirs is None
            or occlusal_dirs.ndim != 3
            or occlusal_dirs.shape[-1] != 3
        ):
            return None, None

        bsz, num_teeth, _ = occlusal_dirs.shape
        if tooth_mask.shape[:2] != (bsz, num_teeth):
            raise ValueError(
                "tooth_mask shape must match occlusal_dirs first dims, "
                f"got mask={tuple(tooth_mask.shape)}, dirs={tuple(occlusal_dirs.shape)}"
            )

        dirs = occlusal_dirs
        valid = tooth_mask.bool() & torch.isfinite(dirs).all(dim=-1)
        dir_norms = torch.linalg.vector_norm(dirs, dim=-1)
        valid = valid & (dir_norms > 1.0e-6)

        normals = dirs.new_zeros((bsz, 3))
        normal_valid = torch.zeros((bsz,), dtype=torch.bool, device=dirs.device)
        for b_idx in range(bsz):
            idx = torch.nonzero(valid[b_idx], as_tuple=False).flatten()
            if int(idx.numel()) == 0:
                continue
            case_dirs = F.normalize(dirs[b_idx, idx], dim=-1, eps=1.0e-8)
            ref = case_dirs[0]
            sign = torch.where(
                (case_dirs * ref.unsqueeze(0)).sum(dim=-1, keepdim=True) < 0.0,
                -torch.ones_like(case_dirs[:, :1]),
                torch.ones_like(case_dirs[:, :1]),
            )
            mean_dir = (case_dirs * sign).mean(dim=0)
            mean_norm = torch.linalg.vector_norm(mean_dir)
            if (
                bool(torch.isfinite(mean_norm).item())
                and float(mean_norm.item()) > 1.0e-6
            ):
                normals[b_idx] = mean_dir / mean_norm.clamp_min(1.0e-8)
                normal_valid[b_idx] = True
        return normals, normal_valid

    def forward(
        self,
        tooth_codes: torch.Tensor,
        centers: torch.Tensor,
        tooth_mask: torch.Tensor,
        tooth_ids: Optional[torch.Tensor] = None,
        jaw_ids: Optional[torch.Tensor] = None,
        occlusal_dirs: Optional[torch.Tensor] = None,
        buccal_dirs: Optional[torch.Tensor] = None,
        centers_world: Optional[torch.Tensor] = None,
        locked_teeth_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            tooth_codes: Per-tooth latent codes `(B, T, Denc)`.
            centers: Tooth centers `(B, T, 3)` used as geometric positional signal.
            tooth_mask: Presence mask `(B, T)`, where `True` means tooth exists.
            tooth_ids: Optional tooth slot ids `(B, T)`. If omitted, `0..T-1` is used.
            jaw_ids: Optional jaw ids `(B, T)` with values in `{0,1}`.
            centers_world: Optional tooth centers `(B, T, 3)` in world-space mm.
                Required only when cross-jaw distance-bias is enabled.
            locked_teeth_mask: Optional bool mask `(B,T)` for fixed teeth.

        Returns:
            Dictionary with:
            - `rotations`: normalized quaternions `(B, T, 4)`
            - `translations`: scaled translation vectors `(B, T, 3)`
            - `hidden`: decoder hidden states `(B, T, d_model)`
        """
        b, t, _ = tooth_codes.shape
        if tooth_ids is None:
            tooth_ids = (
                torch.arange(t, device=tooth_codes.device).unsqueeze(0).expand(b, t)
            )
        jaw_ids = self._default_or_validated_jaw_ids(
            jaw_ids=jaw_ids, batch_size=b, t=t, device=tooth_codes.device
        )
        if locked_teeth_mask is None:
            locked_teeth_mask_bool = torch.zeros(
                (b, t), dtype=torch.bool, device=tooth_codes.device
            )
        else:
            if locked_teeth_mask.shape != (b, t):
                raise ValueError(
                    f"locked_teeth_mask shape must be (B,T)=({b},{t}), "
                    f"got {tuple(locked_teeth_mask.shape)}"
                )
            locked_teeth_mask_bool = locked_teeth_mask.to(
                device=tooth_codes.device, dtype=torch.bool
            ) & tooth_mask.bool()

        dir_parts = []
        if self.use_occlusal_direction:
            if occlusal_dirs is None:
                raise ValueError("Model expects occlusal_dirs but input is None.")
            if occlusal_dirs.shape[:2] != (b, t) or occlusal_dirs.shape[-1] != 3:
                raise ValueError(
                    f"occlusal_dirs shape must be (B,T,3)=({b},{t},3), got {tuple(occlusal_dirs.shape)}"
                )
            dir_parts.append(occlusal_dirs)
        if self.use_buccal_direction:
            if buccal_dirs is None:
                raise ValueError("Model expects buccal_dirs but input is None.")
            if buccal_dirs.shape[:2] != (b, t) or buccal_dirs.shape[-1] != 3:
                raise ValueError(
                    f"buccal_dirs shape must be (B,T,3)=({b},{t},3), got {tuple(buccal_dirs.shape)}"
                )
            dir_parts.append(buccal_dirs)
        if len(dir_parts) > 0:
            dir_feat = torch.cat(dir_parts, dim=-1)
        else:
            dir_feat = centers.new_zeros((b, t, 0))

        decoder_token = torch.cat(
            [tooth_codes, centers]
            + (
                [dir_feat]
                if (self.decoder_use_direction_token_concat and self.direction_dim > 0)
                else []
            ),
            dim=-1,
        )
        head_skip_token = torch.cat(
            [tooth_codes, centers]
            + (
                [dir_feat]
                if (self.head_use_direction_skip and self.direction_dim > 0)
                else []
            ),
            dim=-1,
        )

        x = self.input_proj(decoder_token)
        x = x + self.tooth_id_embedding(tooth_ids)
        x = x + self.center_pos_mlp(centers)
        if self.dir_pos_mlp is not None and self.direction_dim > 0:
            x = x + self.dir_pos_mlp(dir_feat)
        if self.jaw_embedding is not None:
            x = x + self.jaw_embedding(jaw_ids)
        if self.locked_embedding is not None:
            x = x + locked_teeth_mask_bool.unsqueeze(-1).to(dtype=x.dtype) * self.locked_embedding
        if self.use_bite_features and self.bite_mlp is not None:
            jaw_stats_pre = self._compute_jaw_statistics(
                token_source=x,
                centers=centers,
                tooth_mask=tooth_mask.bool(),
            )
            half = int(jaw_stats_pre["half"].item())
            lower_len = int(jaw_stats_pre["lower_len"].item())
            upper_cm = jaw_stats_pre["upper_cm"]
            lower_cm = jaw_stats_pre["lower_cm"]
            upper_delta = upper_cm - lower_cm
            lower_delta = lower_cm - upper_cm
            bite_vec = torch.cat(
                [
                    upper_delta.unsqueeze(1).expand(-1, half, -1),
                    lower_delta.unsqueeze(1).expand(-1, lower_len, -1),
                ],
                dim=1,
            )
            both_valid = (
                (jaw_stats_pre["upper_valid"] & jaw_stats_pre["lower_valid"])
                .unsqueeze(-1)
                .unsqueeze(-1)
            )
            bite_vec = torch.where(
                both_valid,
                bite_vec,
                torch.zeros_like(bite_vec),
            )
            x = x + self.bite_mlp(bite_vec)

        key_padding_mask = ~tooth_mask.bool()
        mask_f = tooth_mask.unsqueeze(-1).to(dtype=x.dtype)
        # Keep padded slots exactly zero before attention blocks.
        x = x * mask_f
        cross_jaw_contribution: Optional[torch.Tensor] = None
        jaw_upper_hidden_norm: Optional[torch.Tensor] = None
        jaw_lower_hidden_norm: Optional[torch.Tensor] = None
        jaw_token_hidden_norm_mean: Optional[torch.Tensor] = None
        jaw_token_hidden_norm_ratio_to_tooth: Optional[torch.Tensor] = None
        if self.decoder_mode == "legacy_transformer":
            h = self.transformer(x, src_key_padding_mask=key_padding_mask)
            jaw_for_teeth = None
        else:
            x_local = x
            if self.local_jaw_block_type == "conv1d":
                x_local = self._apply_jaw_local_blocks(
                    x_local, tooth_mask=tooth_mask.bool()
                )
            x_local = x_local * mask_f

            def _relative_stage_delta(
                h_before: torch.Tensor, h_after: torch.Tensor
            ) -> torch.Tensor:
                valid_mask = tooth_mask.bool().unsqueeze(-1).to(dtype=h_after.dtype)
                delta = (h_after - h_before) * valid_mask
                base = h_before * valid_mask
                delta_norm = torch.linalg.vector_norm(delta.reshape(b, -1), dim=-1)
                base_norm = torch.linalg.vector_norm(base.reshape(b, -1), dim=-1)
                per_sample = delta_norm / (base_norm + 1.0e-8)
                has_valid = tooth_mask.bool().any(dim=1)
                per_sample = torch.where(
                    has_valid, per_sample, torch.zeros_like(per_sample)
                )
                return per_sample.mean()

            def _run_global_stage(
                token_source: torch.Tensor,
                *,
                global_block_idx: Optional[int],
            ) -> tuple[
                torch.Tensor,
                Optional[torch.Tensor],
                Optional[torch.Tensor],
                Optional[torch.Tensor],
                Optional[torch.Tensor],
                Optional[torch.Tensor],
            ]:
                token_mask_global = tooth_mask.bool()
                centers_global = centers
                jaw_ids_global = jaw_ids
                upper_valid_local = None
                lower_valid_local = None
                if self.use_jaw_tokens:
                    if self.jaw_upper_token is None or self.jaw_lower_token is None:
                        raise RuntimeError("Jaw-token parameters are not initialized.")
                    jaw_stats = self._compute_jaw_statistics(
                        token_source=token_source,
                        centers=centers,
                        tooth_mask=tooth_mask.bool(),
                    )
                    half = int(jaw_stats["half"].item())
                    lower_len = int(jaw_stats["lower_len"].item())
                    upper_valid_local = jaw_stats["upper_valid"]
                    lower_valid_local = jaw_stats["lower_valid"]
                    if self.jaw_token_init_mode == "pooled_plus_learned":
                        upper_jaw_token = (
                            jaw_stats["upper_pool"]
                            + self.jaw_upper_token.unsqueeze(0)
                        )
                        lower_jaw_token = (
                            jaw_stats["lower_pool"]
                            + self.jaw_lower_token.unsqueeze(0)
                        )
                    else:
                        upper_jaw_token = self.jaw_upper_token.unsqueeze(0).expand(
                            b, -1
                        )
                        lower_jaw_token = self.jaw_lower_token.unsqueeze(0).expand(
                            b, -1
                        )
                    x_global_local = torch.cat(
                        [
                            token_source[:, :half, :],
                            upper_jaw_token.unsqueeze(1),
                            token_source[:, half:, :],
                            lower_jaw_token.unsqueeze(1),
                        ],
                        dim=1,
                    )
                    token_mask_global = torch.cat(
                        [
                            tooth_mask[:, :half].bool(),
                            upper_valid_local.unsqueeze(1),
                            tooth_mask[:, half:].bool(),
                            lower_valid_local.unsqueeze(1),
                        ],
                        dim=1,
                    )
                    centers_global = torch.cat(
                        [
                            centers[:, :half, :],
                            jaw_stats["upper_cm"].unsqueeze(1),
                            centers[:, half:, :],
                            jaw_stats["lower_cm"].unsqueeze(1),
                        ],
                        dim=1,
                    )
                    jaw_ids_global = torch.cat(
                        [
                            jaw_ids[:, :half],
                            torch.ones(
                                (b, 1), dtype=jaw_ids.dtype, device=jaw_ids.device
                            ),
                            jaw_ids[:, half:],
                            torch.zeros(
                                (b, 1), dtype=jaw_ids.dtype, device=jaw_ids.device
                            ),
                        ],
                        dim=1,
                    )
                else:
                    x_global_local = token_source

                if self.global_attention_mode == "standard":
                    h_global_local = self.global_transformer(
                        x_global_local,
                        src_key_padding_mask=~token_mask_global,
                    )
                else:
                    h_global_local = x_global_local
                    if global_block_idx is None:
                        blocks = self.spatial_global_blocks
                    else:
                        blocks = [self.spatial_global_blocks[global_block_idx]]
                    for block in blocks:
                        h_global_local = block(
                            x=h_global_local,
                            token_mask=token_mask_global,
                            centers=centers_global,
                            jaw_ids=jaw_ids_global,
                        )
                h_global_local = h_global_local * token_mask_global.unsqueeze(-1).to(
                    dtype=h_global_local.dtype
                )

                if not self.use_jaw_tokens:
                    return h_global_local, None, None, None, None, None

                half = t // 2
                lower_len = t - half
                upper_jaw_idx = half
                lower_start = half + 1
                lower_jaw_idx = lower_start + lower_len
                upper_hidden = h_global_local[:, upper_jaw_idx, :]
                lower_hidden = h_global_local[:, lower_jaw_idx, :]
                upper_hidden = upper_hidden * upper_valid_local.unsqueeze(-1).to(
                    dtype=upper_hidden.dtype
                )
                lower_hidden = lower_hidden * lower_valid_local.unsqueeze(-1).to(
                    dtype=lower_hidden.dtype
                )
                tooth_hidden = torch.cat(
                    [
                        h_global_local[:, :half, :],
                        h_global_local[:, lower_start:lower_jaw_idx, :],
                    ],
                    dim=1,
                )
                if self.use_jaw_head_concat:
                    jaw_context = torch.cat(
                        [
                            upper_hidden.unsqueeze(1).expand(-1, half, -1),
                            lower_hidden.unsqueeze(1).expand(-1, lower_len, -1),
                        ],
                        dim=1,
                    )
                else:
                    jaw_context = None
                return (
                    tooth_hidden,
                    jaw_context,
                    upper_hidden,
                    lower_hidden,
                    upper_valid_local,
                    lower_valid_local,
                )

            run_cross_jaw = self.use_cross_jaw_attention and len(self.cross_jaw_blocks) > 0
            case_occlusal_normal = None
            case_occlusal_normal_valid = None
            if run_cross_jaw and self.cross_jaw_use_distance_bias:
                if centers_world is None:
                    raise ValueError(
                        "use_cross_jaw_attention=true with cross_jaw_use_distance_bias=true "
                        "requires centers_world in model forward."
                    )
                if centers_world.shape[:2] != (b, t) or centers_world.shape[-1] != 3:
                    raise ValueError(
                        "centers_world shape must be (B,T,3)="
                        f"({b},{t},3), got {tuple(centers_world.shape)}"
                    )
                if self.cross_jaw_bias_feature_mode == "dist_h_v_decomposed":
                    case_occlusal_normal, case_occlusal_normal_valid = (
                        self._compute_case_occlusal_normals(
                            occlusal_dirs=occlusal_dirs,
                            tooth_mask=tooth_mask.bool(),
                        )
                    )

            def _run_cross_jaw_stage(
                token_source: torch.Tensor,
                *,
                cross_jaw_block_idx: int,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                # cross_jaw_blocks[i] corresponds to the i-th cross_jaw token
                # occurrence in decoder_block_schedule, not an absolute layer name.
                block = self.cross_jaw_blocks[cross_jaw_block_idx]
                gate_param = self.cross_jaw_gates[cross_jaw_block_idx]
                h_candidate = block(
                    x=token_source,
                    tooth_mask=tooth_mask.bool(),
                    centers_world=centers_world,
                    case_occlusal_normal=case_occlusal_normal,
                    case_occlusal_normal_valid=case_occlusal_normal_valid,
                )
                gate = torch.sigmoid(gate_param).to(dtype=token_source.dtype)
                h_next = token_source + gate * (h_candidate - token_source)
                if self.cross_jaw_locked_query_mode == "key_value_only":
                    locked = locked_teeth_mask_bool.unsqueeze(-1)
                    h_next = torch.where(locked, token_source, h_next)
                return h_next, _relative_stage_delta(token_source, h_next)

            if run_cross_jaw and case_occlusal_normal_valid is not None:
                self._last_cross_jaw_normal_valid_rate = float(
                    case_occlusal_normal_valid.detach()
                    .to(dtype=torch.float32)
                    .mean()
                    .cpu()
                    .item()
                )
            elif run_cross_jaw and self.cross_jaw_bias_feature_mode == "dist_h_v_decomposed":
                self._last_cross_jaw_normal_valid_rate = 0.0
            else:
                self._last_cross_jaw_normal_valid_rate = None

            jaw_upper_hidden = None
            jaw_lower_hidden = None
            upper_valid = None
            lower_valid = None
            if not self.decoder_block_schedule:
                (
                    h,
                    jaw_for_teeth,
                    jaw_upper_hidden,
                    jaw_lower_hidden,
                    upper_valid,
                    lower_valid,
                ) = _run_global_stage(x_local, global_block_idx=None)
                if run_cross_jaw:
                    h_base = h
                    h_cross = h
                    for cross_idx in range(len(self.cross_jaw_blocks)):
                        h_cross, _ = _run_cross_jaw_stage(
                            h_cross, cross_jaw_block_idx=cross_idx
                        )
                    cross_jaw_contribution = _relative_stage_delta(h_base, h_cross)
                    h = h_cross
                else:
                    cross_jaw_contribution = None
            else:
                h = x_local
                jaw_for_teeth = None
                global_idx = 0
                cross_idx = 0
                cross_contribs: list[torch.Tensor] = []
                for stage_token in self.decoder_block_schedule:
                    if stage_token == "global":
                        (
                            h,
                            jaw_for_teeth,
                            jaw_upper_hidden,
                            jaw_lower_hidden,
                            upper_valid,
                            lower_valid,
                        ) = _run_global_stage(h, global_block_idx=global_idx)
                        global_idx += 1
                    elif stage_token == "cross_jaw":
                        h, stage_contribution = _run_cross_jaw_stage(
                            h, cross_jaw_block_idx=cross_idx
                        )
                        cross_contribs.append(stage_contribution)
                        cross_idx += 1
                    else:
                        raise RuntimeError(
                            f"Unexpected decoder schedule token {stage_token!r}"
                        )
                if cross_contribs:
                    cross_jaw_contribution = torch.stack(cross_contribs).mean()
                else:
                    cross_jaw_contribution = None

            if jaw_upper_hidden is not None and jaw_lower_hidden is not None:
                upper_norms = torch.linalg.vector_norm(jaw_upper_hidden, dim=-1)
                lower_norms = torch.linalg.vector_norm(jaw_lower_hidden, dim=-1)
                zero = h.new_tensor(0.0)
                if upper_valid is not None and bool(upper_valid.any().item()):
                    jaw_upper_hidden_norm = upper_norms[upper_valid].mean()
                else:
                    jaw_upper_hidden_norm = zero
                if lower_valid is not None and bool(lower_valid.any().item()):
                    jaw_lower_hidden_norm = lower_norms[lower_valid].mean()
                else:
                    jaw_lower_hidden_norm = zero
                valid_jaw_norms = []
                if upper_valid is not None and bool(upper_valid.any().item()):
                    valid_jaw_norms.append(upper_norms[upper_valid])
                if lower_valid is not None and bool(lower_valid.any().item()):
                    valid_jaw_norms.append(lower_norms[lower_valid])
                if valid_jaw_norms:
                    jaw_token_hidden_norm_mean = torch.cat(valid_jaw_norms).mean()
                else:
                    jaw_token_hidden_norm_mean = zero
                tooth_norms = torch.linalg.vector_norm(h, dim=-1)
                valid_tooth_norms = tooth_norms[tooth_mask.bool()]
                if int(valid_tooth_norms.numel()) > 0:
                    tooth_norm_mean = valid_tooth_norms.mean()
                else:
                    tooth_norm_mean = zero
                jaw_token_hidden_norm_ratio_to_tooth = (
                    jaw_token_hidden_norm_mean / (tooth_norm_mean + 1.0e-8)
                )
            if (
                self.tooth_graph_integration_mode
                in {"replace_cross_jaw", "post_decoder_residual"}
                and len(self.tooth_graph_blocks) > 0
            ):
                graph_centers = centers_world if centers_world is not None else centers
                for block in self.tooth_graph_blocks:
                    h = block(
                        x=h,
                        tooth_mask=tooth_mask.bool(),
                        centers=graph_centers,
                        jaw_ids=jaw_ids,
                    )
        # Keep padded slots zero after attention blocks as well.
        h = h * mask_f

        h_for_heads = (
            torch.cat([h, jaw_for_teeth], dim=-1)
            if (self.use_jaw_head_concat and jaw_for_teeth is not None)
            else h
        )

        rot_head_in = (
            torch.cat([h_for_heads, head_skip_token], dim=-1)
            if self.rot_head_use_raw_token_skip
            else h_for_heads
        )
        trans_head_in = (
            torch.cat([h_for_heads, head_skip_token], dim=-1)
            if self.trans_head_use_raw_token_skip
            else h_for_heads
        )

        raw_rotations = F.normalize(self.rot_head(rot_head_in), dim=-1, eps=1e-8)
        raw_translations = self.trans_head(trans_head_in)
        if self.tanh_translation:
            raw_translations = torch.tanh(raw_translations)
        raw_translations = raw_translations * self.translation_scale
        rotations = raw_rotations
        translations = raw_translations
        if self.hard_lock_outputs and bool(locked_teeth_mask_bool.any().item()):
            lock = locked_teeth_mask_bool.unsqueeze(-1)
            identity_q = torch.zeros_like(rotations)
            identity_q[..., 0] = 1.0
            rotations = torch.where(lock, identity_q, rotations)
            translations = torch.where(lock, torch.zeros_like(translations), translations)
        out: Dict[str, torch.Tensor] = {
            "rotations": rotations,
            "translations": translations,
            "raw_rotations": raw_rotations,
            "raw_translations": raw_translations,
            "hidden": h,
        }
        if self.locked_embedding is not None:
            out["locked_embedding_norm"] = torch.linalg.vector_norm(self.locked_embedding)
        if cross_jaw_contribution is not None:
            out["cross_jaw_contribution"] = cross_jaw_contribution
        if jaw_upper_hidden_norm is not None:
            out["jaw_upper_hidden_norm"] = jaw_upper_hidden_norm
        if jaw_lower_hidden_norm is not None:
            out["jaw_lower_hidden_norm"] = jaw_lower_hidden_norm
        if jaw_token_hidden_norm_mean is not None:
            out["jaw_token_hidden_norm_mean"] = jaw_token_hidden_norm_mean
        if jaw_token_hidden_norm_ratio_to_tooth is not None:
            out["jaw_token_hidden_norm_ratio_to_tooth"] = (
                jaw_token_hidden_norm_ratio_to_tooth
            )
        if self._last_cross_jaw_normal_valid_rate is not None:
            out["cross_jaw_normal_valid_rate"] = h.new_tensor(
                float(self._last_cross_jaw_normal_valid_rate)
            )
        return out

    def get_cross_jaw_diagnostics(self) -> Dict[str, float]:
        """
        Return scalar diagnostics for cross-jaw gates and bias strengths.
        """
        out: Dict[str, float] = {}
        if not self.use_cross_jaw_attention:
            return out
        for idx, gate_param in enumerate(self.cross_jaw_gates):
            out[f"alpha_gate_{idx}"] = float(
                torch.sigmoid(gate_param.detach().cpu()).item()
            )
        for idx, block in enumerate(self.cross_jaw_blocks):
            if block.bias_alpha is not None:
                out[f"bias_alpha_{idx}"] = float(
                    torch.sigmoid(block.bias_alpha.detach().cpu()).item()
                )
        return out


class PNPPToothTransformer(nn.Module):
    """
    End-to-end alignment model:
    per-tooth PointNext-like encoder -> tooth-level decoder -> `(q, t)` heads.

    The model expects per-tooth centered and sampled point clouds.
    """

    def __init__(
        self,
        num_teeth: int = 32,
        num_points: int = 1024,
        encoder_dim: int = 256,
        pointnext_sa1_npoint: int = 256,
        pointnext_sa2_npoint: int = 64,
        pointnext_k_neighbors: int = 32,
        pointnext_stage_dims: tuple[int, int] = (128, 256),
        pointnext_blocks_per_stage: tuple[int, int] = (2, 2),
        pointnext_expansion_ratio: float = 4.0,
        pointnext_dropout: float = 0.1,
        d_model: int = 192,
        n_heads: int = 6,
        depth: int = 4,
        decoder_mode: Literal[
            "legacy_transformer", "jaw_local_global"
        ] = "jaw_local_global",
        global_depth: int = 2,
        global_attention_mode: Literal["standard", "spatial_bias"] = "standard",
        decoder_block_schedule: tuple[str, ...] = (),
        spatial_bias_feature_mode: Literal["dist_only", "dist_samejaw"] = "dist_only",
        spatial_bias_hidden: int = 16,
        spatial_bias_init_scale: float = 0.0,
        local_jaw_block_type: Literal["conv1d", "none"] = "conv1d",
        local_jaw_depth: int = 2,
        local_jaw_kernel_size: int = 3,
        local_jaw_dropout: float = 0.1,
        ff_mult: int = 4,
        dropout: float = 0.1,
        use_jaw_embedding: bool = True,
        use_mlp_rot_head: bool = False,
        use_mlp_trans_head: bool = False,
        rot_head_hidden_dims: tuple[int, ...] = (192, 192),
        trans_head_hidden_dims: tuple[int, ...] = (192, 192),
        rot_head_use_raw_token_skip: bool = False,
        trans_head_use_raw_token_skip: bool = False,
        use_occlusal_direction: bool = False,
        use_buccal_direction: bool = False,
        use_direction_pos_mlp: bool = False,
        direction_pos_mlp_hidden: int = 192,
        decoder_use_direction_token_concat: bool = False,
        head_use_direction_skip: bool = False,
        tanh_translation: bool = False,
        use_jaw_tokens: bool = False,
        jaw_token_init_mode: Literal[
            "pooled_plus_learned", "learned_only"
        ] = "pooled_plus_learned",
        jaw_tokens_to_heads: bool = True,
        jaw_token_head_fusion: Literal["concat", "none"] = "concat",
        use_bite_features: bool = False,
        bite_feature_mode: Literal["signed_cm_delta"] = "signed_cm_delta",
        bite_feature_hidden: int = 128,
        use_cross_jaw_attention: bool = False,
        cross_jaw_num_blocks: int = 1,
        cross_jaw_num_heads: int = 4,
        cross_jaw_d_ff: int = 512,
        cross_jaw_dropout: float = 0.0,
        cross_jaw_use_distance_bias: bool = True,
        cross_jaw_alpha_init: float = -2.0,
        cross_jaw_bias_alpha_init: float = -2.0,
        cross_jaw_bias_mlp_hidden: int = 32,
        cross_jaw_bias_feature_mode: Literal[
            "dist_log_inv", "dist_h_v_decomposed"
        ] = "dist_log_inv",
        cross_jaw_locked_query_mode: Literal["normal", "key_value_only"] = "normal",
        tooth_graph_integration_mode: Literal[
            "none", "replace_cross_jaw", "post_decoder_residual"
        ] = "none",
        tooth_graph_layers: int = 2,
        tooth_graph_hidden: int = 256,
        tooth_graph_dropout: float = 0.1,
        tooth_graph_edge_mode: Literal["opposite_only", "multiscale"] = "opposite_only",
        tooth_graph_opposite_k: int = 2,
        tooth_graph_same_jaw_local_k: int = 2,
        tooth_graph_knn_k: int = 4,
        tooth_graph_gate_init: float = -2.0,
        use_locked_teeth_embedding: bool = False,
        hard_lock_outputs: bool = False,
        locked_embedding_init: Literal["zero", "small_normal"] = "zero",
        translation_scale: float = 0.05,
        trans_head_output_init: Literal["default", "zero", "small_normal"] = "default",
        trans_head_output_init_std: float = 1e-3,
        trans_head_zero_init: Optional[bool] = None,
    ) -> None:
        """
        Args:
            num_teeth: Number of tooth slots `T`.
            num_points: Number of sampled points per tooth `P`.
            encoder_dim: Output dimension of PointNext encoder.
            pointnext_sa1_npoint: Number of centroids in PointNext stage-1.
            pointnext_sa2_npoint: Number of centroids in PointNext stage-2.
            pointnext_k_neighbors: KNN neighborhood size for both stages.
            pointnext_stage_dims: Feature widths after stage-1 and stage-2.
            pointnext_blocks_per_stage: Residual MLP block counts per stage.
            pointnext_expansion_ratio: Expansion ratio inside residual MLP blocks.
            pointnext_dropout: Dropout inside PointNext encoder blocks/head.
            d_model: Decoder token dimension.
            n_heads: Number of attention heads.
            depth: Legacy global transformer depth.
            decoder_mode: Decoder mode selector.
            global_depth: Global transformer depth for jaw-local decoder mode.
            global_attention_mode: Global attention implementation:
                `standard|spatial_bias`.
            decoder_block_schedule: Optional explicit v13 global/cross-jaw stage
                order. Empty keeps legacy decoder order.
            spatial_bias_feature_mode: Pair-feature mode for spatial bias:
                `dist_only|dist_samejaw`.
            spatial_bias_hidden: Hidden width for spatial-bias MLP.
            spatial_bias_init_scale: Initial value for learnable spatial alpha.
            local_jaw_block_type: Jaw-local block type (`conv1d|none`).
            local_jaw_depth: Number of jaw-local blocks per jaw.
            local_jaw_kernel_size: Conv1d kernel size for jaw-local blocks.
            local_jaw_dropout: Dropout inside jaw-local blocks.
            ff_mult: Transformer FFN multiplier.
            dropout: Transformer dropout.
            use_jaw_embedding: Whether to add jaw embedding in decoder tokens.
            use_mlp_rot_head: If true, use MLP rotation head instead of single linear.
            use_mlp_trans_head: If true, use MLP translation head instead of single linear.
            rot_head_hidden_dims: Hidden layer sizes for MLP rotation head.
            trans_head_hidden_dims: Hidden layer sizes for MLP translation head.
            rot_head_use_raw_token_skip: If true, append raw token to rotation-head input.
            trans_head_use_raw_token_skip: If true, append raw token to translation-head input.
            tanh_translation: If true, apply tanh before translation scaling.
            use_jaw_tokens: Enable upper/lower jaw tokens in global attention path.
            jaw_token_init_mode: Jaw-token init mode:
                `pooled_plus_learned|learned_only`.
            jaw_tokens_to_heads: If true, expose jaw-token context to prediction heads.
            jaw_token_head_fusion: Jaw fusion mode in heads (`concat|none`).
            use_bite_features: Enable bite-feature branch added before global attention.
            bite_feature_mode: Bite-feature mode (`signed_cm_delta` in v1).
            bite_feature_hidden: Hidden width of bite-feature MLP.
            use_cross_jaw_attention: Enable tooth-only cross-jaw attention stack.
            cross_jaw_num_blocks: Number of cross-jaw blocks.
            cross_jaw_num_heads: Heads in each cross-jaw block.
            cross_jaw_d_ff: FFN hidden width in cross-jaw blocks.
            cross_jaw_dropout: Dropout inside cross-jaw blocks.
            cross_jaw_use_distance_bias: Enable world-space distance-bias features.
            cross_jaw_alpha_init: Initial residual gate alpha (logit) for each block.
            cross_jaw_bias_alpha_init: Initial distance-bias alpha (logit) for each block.
            cross_jaw_bias_mlp_hidden: Hidden width for per-head distance-bias MLP.
            cross_jaw_bias_feature_mode: Cross-jaw bias pair-feature mode.
            translation_scale: Always-applied scalar multiplier for translation output.
            trans_head_output_init: Translation output init mode.
            trans_head_output_init_std: Std for `small_normal` init mode.
            trans_head_zero_init: Legacy alias for translation output init.

        Raises:
            ValueError: If basic shape-related hyperparameters are invalid.
        """
        super().__init__()
        if num_teeth <= 0:
            raise ValueError(f"num_teeth must be > 0, got {num_teeth}")
        if num_points <= 0:
            raise ValueError(f"num_points must be > 0, got {num_points}")
        self.num_teeth = num_teeth
        self.num_points = num_points
        self.encoder_dim = encoder_dim

        self.tooth_encoder = PointNextToothEncoder(
            code_dim=encoder_dim,
            sa1_npoint=pointnext_sa1_npoint,
            sa2_npoint=pointnext_sa2_npoint,
            k_neighbors=pointnext_k_neighbors,
            stage_dims=pointnext_stage_dims,
            blocks_per_stage=pointnext_blocks_per_stage,
            expansion_ratio=pointnext_expansion_ratio,
            dropout=pointnext_dropout,
        )
        self.tooth_decoder = ToothTransformer(
            num_teeth=num_teeth,
            encoder_dim=encoder_dim,
            d_model=d_model,
            n_heads=n_heads,
            depth=depth,
            decoder_mode=decoder_mode,
            global_depth=global_depth,
            global_attention_mode=global_attention_mode,
            decoder_block_schedule=decoder_block_schedule,
            spatial_bias_feature_mode=spatial_bias_feature_mode,
            spatial_bias_hidden=spatial_bias_hidden,
            spatial_bias_init_scale=spatial_bias_init_scale,
            local_jaw_block_type=local_jaw_block_type,
            local_jaw_depth=local_jaw_depth,
            local_jaw_kernel_size=local_jaw_kernel_size,
            local_jaw_dropout=local_jaw_dropout,
            ff_mult=ff_mult,
            dropout=dropout,
            use_jaw_embedding=use_jaw_embedding,
            use_mlp_rot_head=use_mlp_rot_head,
            use_mlp_trans_head=use_mlp_trans_head,
            rot_head_hidden_dims=rot_head_hidden_dims,
            trans_head_hidden_dims=trans_head_hidden_dims,
            rot_head_use_raw_token_skip=rot_head_use_raw_token_skip,
            trans_head_use_raw_token_skip=trans_head_use_raw_token_skip,
            use_occlusal_direction=use_occlusal_direction,
            use_buccal_direction=use_buccal_direction,
            use_direction_pos_mlp=use_direction_pos_mlp,
            direction_pos_mlp_hidden=direction_pos_mlp_hidden,
            decoder_use_direction_token_concat=decoder_use_direction_token_concat,
            head_use_direction_skip=head_use_direction_skip,
            tanh_translation=tanh_translation,
            use_jaw_tokens=use_jaw_tokens,
            jaw_token_init_mode=jaw_token_init_mode,
            jaw_tokens_to_heads=jaw_tokens_to_heads,
            jaw_token_head_fusion=jaw_token_head_fusion,
            use_bite_features=use_bite_features,
            bite_feature_mode=bite_feature_mode,
            bite_feature_hidden=bite_feature_hidden,
            use_cross_jaw_attention=use_cross_jaw_attention,
            cross_jaw_num_blocks=cross_jaw_num_blocks,
            cross_jaw_num_heads=cross_jaw_num_heads,
            cross_jaw_d_ff=cross_jaw_d_ff,
            cross_jaw_dropout=cross_jaw_dropout,
            cross_jaw_use_distance_bias=cross_jaw_use_distance_bias,
            cross_jaw_alpha_init=cross_jaw_alpha_init,
            cross_jaw_bias_alpha_init=cross_jaw_bias_alpha_init,
            cross_jaw_bias_mlp_hidden=cross_jaw_bias_mlp_hidden,
            cross_jaw_bias_feature_mode=cross_jaw_bias_feature_mode,
            cross_jaw_locked_query_mode=cross_jaw_locked_query_mode,
            tooth_graph_integration_mode=tooth_graph_integration_mode,
            tooth_graph_layers=tooth_graph_layers,
            tooth_graph_hidden=tooth_graph_hidden,
            tooth_graph_dropout=tooth_graph_dropout,
            tooth_graph_edge_mode=tooth_graph_edge_mode,
            tooth_graph_opposite_k=tooth_graph_opposite_k,
            tooth_graph_same_jaw_local_k=tooth_graph_same_jaw_local_k,
            tooth_graph_knn_k=tooth_graph_knn_k,
            tooth_graph_gate_init=tooth_graph_gate_init,
            use_locked_teeth_embedding=use_locked_teeth_embedding,
            hard_lock_outputs=hard_lock_outputs,
            locked_embedding_init=locked_embedding_init,
            translation_scale=translation_scale,
            trans_head_output_init=trans_head_output_init,
            trans_head_output_init_std=trans_head_output_init_std,
            trans_head_zero_init=trans_head_zero_init,
        )

    def forward(
        self,
        sampled_centered_pcds: torch.Tensor,
        centers: torch.Tensor,
        tooth_mask: torch.Tensor,
        centers_world: Optional[torch.Tensor] = None,
        tooth_ids: Optional[torch.Tensor] = None,
        jaw_ids: Optional[torch.Tensor] = None,
        occlusal_dirs: Optional[torch.Tensor] = None,
        buccal_dirs: Optional[torch.Tensor] = None,
        locked_teeth_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            sampled_centered_pcds: Centered tooth clouds `(B, T, P, 3)`.
            centers: Tooth centers in normalized/global space `(B, T, 3)`.
            tooth_mask: Presence mask `(B, T)`, `True` for available teeth.
            centers_world: Optional tooth centers in world-space mm `(B, T, 3)`.
            tooth_ids: Optional tooth slot ids `(B, T)`.
            jaw_ids: Optional jaw ids `(B, T)`.

        Returns:
            Dictionary from `ToothTransformer.forward` with rotation/translation heads.

        Raises:
            ValueError: If input tensor shapes do not match model settings
                (`T`, `P`, coordinate channels).
        """
        b, t, p, c = sampled_centered_pcds.shape
        if t != self.num_teeth:
            raise ValueError(f"Expected T={self.num_teeth}, got T={t}")
        if p != self.num_points:
            raise ValueError(f"Expected P={self.num_points}, got P={p}")
        if c != 3:
            raise ValueError(f"Expected channel size 3, got {c}")

        # Encode only valid teeth to avoid contaminating encoder BatchNorm
        # running statistics with zero-filled missing slots.
        tooth_clouds = sampled_centered_pcds.view(b * t, p, 3)
        flat_mask = tooth_mask.view(b * t).bool()
        tooth_codes_flat = sampled_centered_pcds.new_zeros((b * t, self.encoder_dim))
        if bool(flat_mask.any().item()):
            valid_clouds = tooth_clouds[flat_mask]
            valid_codes = self.tooth_encoder(valid_clouds)
            tooth_codes_flat[flat_mask] = valid_codes
        tooth_codes = tooth_codes_flat.view(b, t, self.encoder_dim)
        return self.tooth_decoder(
            tooth_codes=tooth_codes,
            centers=centers,
            centers_world=centers_world,
            tooth_mask=tooth_mask,
            tooth_ids=tooth_ids,
            jaw_ids=jaw_ids,
            occlusal_dirs=occlusal_dirs,
            buccal_dirs=buccal_dirs,
            locked_teeth_mask=locked_teeth_mask,
        )

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        schedule_len_key = "tooth_decoder._decoder_schedule_len"
        schedule_codes_key = "tooth_decoder._decoder_schedule_codes"
        current_len = self.tooth_decoder._decoder_schedule_len.detach().cpu()
        current_codes = self.tooth_decoder._decoder_schedule_codes.detach().cpu()
        has_schedule_fingerprint = (
            schedule_len_key in state_dict and schedule_codes_key in state_dict
        )
        if has_schedule_fingerprint:
            ckpt_len = state_dict[schedule_len_key].detach().cpu()
            ckpt_codes = state_dict[schedule_codes_key].detach().cpu()
            if not (
                torch.equal(ckpt_len, current_len)
                and torch.equal(ckpt_codes, current_codes)
            ):
                raise RuntimeError(
                    "Checkpoint/model mismatch in decoder_block_schedule. "
                    f"Runtime schedule={self.tooth_decoder.decoder_block_schedule!r}; "
                    "use the checkpoint's original config/snapshot, or train the "
                    "requested schedule from scratch."
                )
        elif self.tooth_decoder.decoder_block_schedule:
            raise RuntimeError(
                "Checkpoint has no decoder_block_schedule fingerprint, so it is "
                "treated as legacy schedule=[]. Runtime requested "
                f"{self.tooth_decoder.decoder_block_schedule!r}. Use a matching "
                "v13 checkpoint or train this schedule from scratch."
            )
        elif strict:
            # Old v12/v13-legacy checkpoints predate the fingerprint. Treat them
            # as legacy [] by filling the expected buffers before strict loading.
            state_dict = dict(state_dict)
            state_dict[schedule_len_key] = self.tooth_decoder._decoder_schedule_len
            state_dict[schedule_codes_key] = self.tooth_decoder._decoder_schedule_codes
        try:
            return super().load_state_dict(
                state_dict, strict=strict, assign=assign
            )
        except RuntimeError as exc:
            msg = str(exc)
            if (
                "cross_jaw_blocks" in msg
                and "bias_mlp.0.weight" in msg
                and "size mismatch" in msg
            ):
                mode = getattr(
                    self.tooth_decoder, "cross_jaw_bias_feature_mode", "unknown"
                )
                raise RuntimeError(
                    "Checkpoint/model mismatch in cross-jaw distance-bias MLP. "
                    f"Runtime model.cross_jaw_bias_feature_mode={mode!r} changes "
                    "the first bias MLP input dimension. Use the checkpoint's "
                    "original config/snapshot, or train the requested mode from scratch."
                ) from exc
            raise

    def get_cross_jaw_diagnostics(self) -> Dict[str, float]:
        """
        Return tooth-decoder cross-jaw scalar diagnostics.
        """
        return self.tooth_decoder.get_cross_jaw_diagnostics()

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Literal, Optional

import warnings
import math
import yaml


@dataclass(frozen=True)
class PreprocessingConfig:
    """
    Preprocessing section of YAML config.

    This config controls conversion from raw per-tooth point clouds to fixed-shape
    model tensors consumed by encoder/transformer.

    Attributes:
        num_teeth: Number of tooth slots per case (typically 32).
        num_points: Target sampled points per tooth.
        use_fps: Enable farthest point sampling.
        max_candidates_fps: Optional candidate cap before FPS for speed.
        random_start_fps: Randomize first FPS centroid.
        center_each_tooth: Subtract per-tooth centroid from sampled cloud.
        normalize: Enable case-level normalization.
        normalization_method: Case normalization formula (`current|minmax|zscore`).
        normalization_mode: Legacy sub-mode for `current` method (`none|fixed|unit_sphere`).
        fixed_scale: Constant scale for `current+fixed`.
        tooth_ids_order: Optional explicit slot-to-tooth-id order.
            If omitted, dataset path resolves defaults (usually 1..num_teeth).
    """

    num_teeth: int = 32  # Number of tooth slots per case (typically 32)
    num_points: int = 1024  # Target points per tooth after preprocessing
    use_fps: bool = True  # Enable farthest point sampling (FPS)
    max_candidates_fps: Optional[int] = (
        None  # Optional FPS speed cap; None = no cap (use all points)
    )
    random_start_fps: bool = True  # Random first point for FPS
    center_each_tooth: bool = True  # Subtract per-tooth centroid from sampled cloud
    normalize: bool = True  # Enable coordinate normalization step
    normalization_method: str = (
        "current"  # Normalization formula: current|minmax|zscore
    )
    normalization_mode: str = (
        "fixed"  # Used only when normalization_method=current: none|fixed|unit_sphere
    )
    fixed_scale: float = (
        80.0  # Used only for normalization_method=current and normalization_mode=fixed
    )
    tooth_ids_order: Optional[list[int]] = (
        None  # Optional slot-to-tooth-id mapping; None -> default order
    )
    direction_orthonorm_mode: Literal["off", "check", "repair"] = (
        "repair"  # Direction sanitation: off|check|repair
    )
    direction_unit_norm: bool = (
        True  # Re-normalize direction vectors to unit length after load/repair
    )
    direction_eps_norm: float = 1.0e-6  # Epsilon for near-zero direction norm checks
    direction_eps_orth: float = (
        1.0e-4  # Allowed absolute dot(occlusal, buccal) before repair/fail
    )
    direction_on_fail: Literal["zero", "error"] = (
        "zero"  # Policy on invalid direction vectors after sanitation
    )
    direction_anisotropic_policy: Literal["forbid", "transform"] = (
        "forbid"  # Behavior for minmax/zscore normalization
    )


@dataclass(frozen=True)
class ModelConfig:
    """
    Model architecture section of YAML config.

    Attributes:
        num_teeth: Number of tooth tokens (must match preprocessing slots).
        num_points: Points per tooth expected by encoder.
        encoder_dim: Output feature size of per-tooth PointNext encoder.
        pointnext_sa1_npoint: Number of sampled centroids in PointNext stage-1.
        pointnext_sa2_npoint: Number of sampled centroids in PointNext stage-2.
        pointnext_k_neighbors: KNN size used in both PointNext set-abstraction stages.
        pointnext_stage_dims: Feature dims after stage-1 and stage-2.
        pointnext_blocks_per_stage: Residual MLP block counts per stage.
        pointnext_expansion_ratio: Expansion ratio inside residual MLP blocks.
        pointnext_dropout: Dropout used in PointNext encoder.
        d_model: Transformer token width after input projection.
        n_heads: Number of attention heads (`d_model % n_heads == 0`).
        depth: Legacy transformer depth, used only when
            `decoder_mode='legacy_transformer'`.
        decoder_mode: Decoder pipeline mode:
            - `legacy_transformer`: v3-compatible global transformer decoder
            - `jaw_local_global`: jaw-local conv blocks + small global transformer
        global_depth: Number of global transformer layers for
            `decoder_mode='jaw_local_global'`.
        global_attention_mode: Global attention implementation:
            - `standard`: native TransformerEncoder path
            - `spatial_bias`: geometry-aware custom attention with bias logits
        spatial_bias_feature_mode: Pair-feature mode for spatial bias:
            - `dist_only`: Euclidean pairwise distance only
            - `dist_samejaw`: distance + same-jaw indicator
        spatial_bias_hidden: Hidden width of spatial-bias MLP.
        spatial_bias_init_scale: Initial value for learnable spatial-bias alpha.
        local_jaw_block_type: Local jaw-context block type for
            `decoder_mode='jaw_local_global'` (`conv1d|none`).
        local_jaw_depth: Number of local jaw blocks per jaw
            when `local_jaw_block_type='conv1d'`.
        local_jaw_kernel_size: Conv1d kernel size for jaw-local blocks.
        local_jaw_dropout: Dropout inside jaw-local conv blocks.
        ff_mult: Feed-forward expansion multiplier in transformer blocks.
        dropout: Transformer dropout probability.
        use_jaw_embedding: Whether to add jaw-id embedding to tooth token.
        use_mlp_rot_head: If true, use MLP rotation head instead of single linear.
        use_mlp_trans_head: If true, use MLP translation head instead of single linear.
        rot_head_hidden_dims: Hidden layer sizes for MLP rotation head.
        trans_head_hidden_dims: Hidden layer sizes for MLP translation head.
        rot_head_use_raw_token_skip: If true, append raw token
            `[tooth_code, center_xyz]` to rotation-head input.
        trans_head_use_raw_token_skip: If true, append raw token
            `[tooth_code, center_xyz]` to translation-head input.
        tanh_translation: If true, translation head output is passed through
            `tanh` to bound values to `[-1, 1]` in normalized space.
        use_jaw_tokens: Enable two jaw summary tokens in global attention.
        jaw_token_init_mode: Jaw-token initialization mode:
            `pooled_plus_learned|learned_only`.
        jaw_tokens_to_heads: If true, expose jaw tokens to prediction heads.
        jaw_token_head_fusion: Head fusion mode for jaw tokens (`concat|none`).
        use_bite_features: Enable bite feature branch added to tooth tokens.
        bite_feature_mode: Bite feature mode (`signed_cm_delta` in v1).
        bite_feature_hidden: Hidden width of bite-feature MLP.
        use_cross_jaw_attention: Enable tooth-only cross-jaw attention stack.
        cross_jaw_num_blocks: Number of cross-jaw blocks in decoder.
        cross_jaw_num_heads: Attention heads in each cross-jaw block.
        cross_jaw_d_ff: FFN hidden width in each cross-jaw block.
        cross_jaw_dropout: Dropout probability inside cross-jaw blocks.
        cross_jaw_use_distance_bias: Enable world-space distance-bias in cross-jaw attention.
        cross_jaw_alpha_init: Initial residual gate alpha (logit) per block.
        cross_jaw_bias_alpha_init: Initial distance-bias alpha (logit) per block.
        cross_jaw_bias_mlp_hidden: Hidden width of per-head distance-bias MLP.
        cross_jaw_bias_feature_mode: Cross-jaw bias features:
            `dist_log_inv|dist_h_v_decomposed`.
        translation_scale: Scalar multiplier applied to translation head output
            (always applied, with or without tanh).
        trans_head_output_init: Output-layer initialization mode for translation
            head (`default|zero|small_normal`).
        trans_head_output_init_std: Std used only when
            `trans_head_output_init=small_normal`.
        trans_head_zero_init: Legacy alias kept for compatibility:
            - true -> trans_head_output_init=zero
            - false -> trans_head_output_init=default
    """

    num_teeth: int = 32  # Must match preprocessing.num_teeth (and be > 0)
    num_points: int = 1024  # Must match preprocessing.num_points (and be > 0)
    encoder_dim: int = 256  # ENCODER (PointNext): output feature size per tooth
    pointnext_sa1_npoint: int = 256  # ENCODER: sampled centroids count in stage-1
    pointnext_sa2_npoint: int = 64  # ENCODER: sampled centroids count in stage-2
    pointnext_k_neighbors: int = 32  # ENCODER: kNN neighborhood size in both stages
    pointnext_stage_dims: tuple[int, int] = (
        128,
        256,
    )  # ENCODER: (stage1_dim, stage2_dim)
    pointnext_blocks_per_stage: tuple[int, int] = (
        2,
        2,
    )  # ENCODER: residual blocks per stage
    pointnext_expansion_ratio: float = (
        4.0  # ENCODER: hidden expansion ratio in residual MLP block
    )
    pointnext_dropout: float = 0.1  # ENCODER: dropout in PointNext encoder
    d_model: int = 192  # DECODER (ToothTransformer): token width after input projection
    n_heads: int = (
        6  # DECODER: multi-head attention heads; require d_model % n_heads == 0
    )
    depth: int = (
        4  # DECODER LEGACY: global transformer depth when decoder_mode=legacy_transformer
    )
    decoder_mode: Literal["legacy_transformer", "jaw_local_global"] = (
        "jaw_local_global"  # DECODER mode
    )
    global_depth: int = (
        2  # DECODER NEW: global transformer depth when decoder_mode=jaw_local_global
    )
    global_attention_mode: Literal["standard", "spatial_bias"] = (
        "standard"  # DECODER NEW: global attention path
    )
    decoder_block_schedule: tuple[str, ...] = (
        ()
    )  # v13: explicit global/cross_jaw execution order; empty keeps legacy order
    spatial_bias_feature_mode: Literal["dist_only", "dist_samejaw"] = (
        "dist_only"  # Spatial-bias pair feature mode
    )
    spatial_bias_hidden: int = 16  # Spatial-bias MLP hidden width
    spatial_bias_init_scale: float = (
        0.0  # Initial value of learnable spatial-bias alpha
    )
    local_jaw_block_type: Literal["conv1d", "none"] = (
        "conv1d"  # DECODER NEW: local jaw block type
    )
    local_jaw_depth: int = 2  # DECODER NEW: number of local jaw blocks per jaw
    local_jaw_kernel_size: int = (
        3  # DECODER NEW: kernel size for jaw-local Conv1d blocks
    )
    local_jaw_dropout: float = (
        0.1  # DECODER NEW: dropout inside jaw-local Conv1d blocks
    )
    ff_mult: int = 4  # DECODER: feed-forward width multiplier (> 0)
    dropout: float = 0.1  # DECODER: dropout in transformer layers, range [0, 1)
    use_jaw_embedding: bool = (
        True  # DECODER: add upper/lower jaw embedding to tooth token
    )
    use_mlp_rot_head: bool = (
        False  # DECODER HEAD: use MLP rotation head instead of single Linear
    )
    use_mlp_trans_head: bool = (
        False  # DECODER HEAD: use MLP translation head instead of single Linear
    )
    rot_head_hidden_dims: tuple[int, ...] = (
        192,
        192,
    )  # DECODER HEAD: hidden sizes for MLP rotation head
    trans_head_hidden_dims: tuple[int, ...] = (
        192,
        192,
    )  # DECODER HEAD: hidden sizes for MLP translation head
    rot_head_use_raw_token_skip: bool = (
        False  # DECODER HEAD: append raw token to rotation-head input
    )
    trans_head_use_raw_token_skip: bool = (
        False  # DECODER HEAD: append raw token to translation-head input
    )
    use_occlusal_direction: bool = (
        False  # DIRECTION INPUT: include occlusal direction vector from dataset
    )
    use_buccal_direction: bool = (
        False  # DIRECTION INPUT: include buccal direction vector from dataset
    )
    use_direction_pos_mlp: bool = (
        False  # DIRECTION INPUT: add separate dir_pos_mlp branch into decoder tokens
    )
    direction_pos_mlp_hidden: int = (
        192  # DIRECTION INPUT: hidden width inside dir_pos_mlp
    )
    decoder_use_direction_token_concat: bool = (
        False  # DIRECTION INPUT: append directions into raw decoder token
    )
    head_use_direction_skip: bool = (
        False  # DIRECTION INPUT: append directions to head raw-skip path
    )
    tanh_translation: bool = (
        False  # DECODER: apply tanh on translation head output to bound range [-1, 1]
    )
    use_jaw_tokens: bool = False  # DECODER NEW: add jaw summary tokens
    jaw_token_init_mode: Literal["pooled_plus_learned", "learned_only"] = (
        "pooled_plus_learned"  # Jaw token initialization policy
    )
    jaw_tokens_to_heads: bool = (
        True  # DECODER NEW: expose jaw tokens to prediction heads
    )
    jaw_token_head_fusion: Literal["concat", "none"] = (
        "concat"  # Jaw token fusion strategy in prediction heads
    )
    use_bite_features: bool = False  # DECODER NEW: add bite features into tooth tokens
    bite_feature_mode: Literal["signed_cm_delta"] = (
        "signed_cm_delta"  # Bite feature mode (v1)
    )
    bite_feature_hidden: int = 128  # Bite-feature MLP hidden width
    use_cross_jaw_attention: bool = (
        False  # DECODER NEW: add tooth-only cross-jaw attention stack
    )
    cross_jaw_num_blocks: int = 1  # DECODER NEW: number of cross-jaw blocks
    cross_jaw_num_heads: int = 4  # DECODER NEW: heads in cross-jaw attention
    cross_jaw_d_ff: int = 512  # DECODER NEW: FFN hidden size in cross-jaw block
    cross_jaw_dropout: float = 0.0  # DECODER NEW: dropout in cross-jaw block
    cross_jaw_use_distance_bias: bool = (
        True  # DECODER NEW: use world-space distance bias in cross-jaw attention
    )
    cross_jaw_alpha_init: float = (
        -2.0  # DECODER NEW: initial residual gate alpha logit
    )
    cross_jaw_bias_alpha_init: float = (
        -2.0  # DECODER NEW: initial distance-bias alpha logit
    )
    cross_jaw_bias_mlp_hidden: int = (
        32  # DECODER NEW: hidden width for per-head distance-bias MLP
    )
    cross_jaw_bias_feature_mode: Literal["dist_log_inv", "dist_h_v_decomposed"] = (
        "dist_log_inv"  # DECODER NEW: cross-jaw bias pair features
    )
    cross_jaw_locked_query_mode: Literal["normal", "key_value_only"] = (
        "normal"  # v14: locked teeth can ignore cross-jaw residual updates
    )
    tooth_graph_integration_mode: Literal[
        "none", "replace_cross_jaw", "post_decoder_residual"
    ] = "none"  # v9 graph mode; default keeps v8_2 behavior
    tooth_graph_layers: int = 2  # Number of graph message-passing layers
    tooth_graph_hidden: int = 256  # Hidden width inside graph MLPs
    tooth_graph_dropout: float = 0.1  # Dropout inside graph branch
    tooth_graph_edge_mode: Literal["opposite_only", "multiscale"] = (
        "opposite_only"  # v9 graph edges: opposite_only|multiscale
    )
    tooth_graph_opposite_k: int = 2  # Opposite-jaw nearest neighbors per tooth
    tooth_graph_same_jaw_local_k: int = 2  # Same-jaw local slot neighbors per tooth
    tooth_graph_knn_k: int = 4  # Global center-KNN candidates per tooth
    tooth_graph_gate_init: float = -2.0  # Residual gate logit for graph update
    use_locked_teeth_embedding: bool = (
        False  # v12: add trainable locked-tooth token offset where mask is true
    )
    hard_lock_outputs: bool = (
        False  # v12: force locked teeth output to identity after raw heads
    )
    locked_embedding_init: Literal["zero", "small_normal"] = (
        "zero"  # v12: zero keeps all-false locked mask a strict no-op
    )
    translation_scale: float = (
        0.05  # DECODER: always-applied scalar multiplier for translation output
    )
    trans_head_output_init: Literal["default", "zero", "small_normal"] = (
        "default"  # DECODER HEAD: trans output init mode
    )
    trans_head_output_init_std: float = (
        1.0e-3  # DECODER HEAD: std for small_normal init mode
    )
    trans_head_zero_init: Optional[bool] = (
        None  # LEGACY alias: true->zero, false->default
    )

    def __post_init__(self) -> None:
        """
        Validate and normalize trans-head init settings.

        Compatibility behavior:
        - If legacy `trans_head_zero_init` is provided and enum is left at
          `default`, enum is inferred from the legacy flag.
        - If both are provided and conflict, this method raises.
        """
        if int(self.encoder_dim) <= 0:
            raise ValueError(f"model.encoder_dim must be > 0, got {self.encoder_dim}")
        if int(self.pointnext_sa1_npoint) <= 0:
            raise ValueError(
                f"model.pointnext_sa1_npoint must be > 0, got {self.pointnext_sa1_npoint}"
            )
        if int(self.pointnext_sa2_npoint) <= 0:
            raise ValueError(
                f"model.pointnext_sa2_npoint must be > 0, got {self.pointnext_sa2_npoint}"
            )
        if int(self.pointnext_k_neighbors) <= 0:
            raise ValueError(
                f"model.pointnext_k_neighbors must be > 0, got {self.pointnext_k_neighbors}"
            )
        stage_dims = tuple(int(v) for v in self.pointnext_stage_dims)
        if len(stage_dims) != 2 or any(v <= 0 for v in stage_dims):
            raise ValueError(
                "model.pointnext_stage_dims must contain exactly two positive integers, "
                f"got {self.pointnext_stage_dims}"
            )
        blocks_per_stage = tuple(int(v) for v in self.pointnext_blocks_per_stage)
        if len(blocks_per_stage) != 2 or any(v < 0 for v in blocks_per_stage):
            raise ValueError(
                "model.pointnext_blocks_per_stage must contain exactly two non-negative integers, "
                f"got {self.pointnext_blocks_per_stage}"
            )
        if float(self.pointnext_expansion_ratio) <= 1.0:
            raise ValueError(
                "model.pointnext_expansion_ratio must be > 1.0, "
                f"got {self.pointnext_expansion_ratio}"
            )
        if not (0.0 <= float(self.pointnext_dropout) < 1.0):
            raise ValueError(
                f"model.pointnext_dropout must be in [0,1), got {self.pointnext_dropout}"
            )
        object.__setattr__(self, "pointnext_stage_dims", stage_dims)
        object.__setattr__(self, "pointnext_blocks_per_stage", blocks_per_stage)

        mode = str(self.trans_head_output_init).strip().lower()
        allowed = {"default", "zero", "small_normal"}
        if mode not in allowed:
            raise ValueError(
                f"model.trans_head_output_init must be one of {sorted(allowed)}, got {self.trans_head_output_init}"
            )
        if float(self.trans_head_output_init_std) <= 0.0:
            raise ValueError(
                f"model.trans_head_output_init_std must be > 0, got {self.trans_head_output_init_std}"
            )
        if int(self.direction_pos_mlp_hidden) <= 0:
            raise ValueError(
                f"model.direction_pos_mlp_hidden must be > 0, got {self.direction_pos_mlp_hidden}"
            )
        if bool(self.use_direction_pos_mlp) and not (
            bool(self.use_occlusal_direction) or bool(self.use_buccal_direction)
        ):
            raise ValueError(
                "model.use_direction_pos_mlp=true requires at least one of "
                "model.use_occlusal_direction/model.use_buccal_direction to be true."
            )
        if bool(self.head_use_direction_skip) and not (
            bool(self.use_occlusal_direction) or bool(self.use_buccal_direction)
        ):
            raise ValueError(
                "model.head_use_direction_skip=true requires at least one of "
                "model.use_occlusal_direction/model.use_buccal_direction to be true."
            )

        if int(self.spatial_bias_hidden) <= 0:
            raise ValueError(
                f"model.spatial_bias_hidden must be > 0, got {self.spatial_bias_hidden}"
            )
        float(self.spatial_bias_init_scale)
        schedule_raw = self.decoder_block_schedule
        if schedule_raw is None:
            schedule = ()
        elif isinstance(schedule_raw, str):
            raise ValueError(
                "model.decoder_block_schedule must be a list/tuple of tokens, "
                "not a string."
            )
        else:
            schedule = tuple(str(token).strip().lower() for token in schedule_raw)
        allowed_schedule_tokens = {"global", "cross_jaw"}
        invalid_schedule_tokens = [
            token for token in schedule if token not in allowed_schedule_tokens
        ]
        if invalid_schedule_tokens:
            raise ValueError(
                "model.decoder_block_schedule contains invalid tokens "
                f"{invalid_schedule_tokens!r}; allowed tokens are "
                f"{sorted(allowed_schedule_tokens)}"
            )
        if len(schedule) > 6:
            raise ValueError(
                "model.decoder_block_schedule supports at most 6 stages, "
                f"got {len(schedule)}"
            )
        if schedule:
            if self.decoder_mode != "jaw_local_global":
                raise ValueError(
                    "Non-empty model.decoder_block_schedule requires "
                    "model.decoder_mode=jaw_local_global."
                )
            if self.global_attention_mode != "spatial_bias":
                raise ValueError(
                    "Non-empty model.decoder_block_schedule currently supports only "
                    "model.global_attention_mode=spatial_bias."
                )
            if schedule.count("global") != int(self.global_depth):
                raise ValueError(
                    "model.decoder_block_schedule global token count must match "
                    f"model.global_depth={self.global_depth}, got "
                    f"{schedule.count('global')}"
                )
            if schedule.count("cross_jaw") != int(self.cross_jaw_num_blocks):
                raise ValueError(
                    "model.decoder_block_schedule cross_jaw token count must match "
                    f"model.cross_jaw_num_blocks={self.cross_jaw_num_blocks}, got "
                    f"{schedule.count('cross_jaw')}"
                )
            if schedule.count("cross_jaw") > 0 and not bool(
                self.use_cross_jaw_attention
            ):
                raise ValueError(
                    "model.decoder_block_schedule contains cross_jaw but "
                    "model.use_cross_jaw_attention=false."
                )
        object.__setattr__(self, "decoder_block_schedule", schedule)
        if int(self.bite_feature_hidden) <= 0:
            raise ValueError(
                f"model.bite_feature_hidden must be > 0, got {self.bite_feature_hidden}"
            )
        if int(self.cross_jaw_num_blocks) <= 0:
            raise ValueError(
                "model.cross_jaw_num_blocks must be > 0, "
                f"got {self.cross_jaw_num_blocks}"
            )
        if int(self.cross_jaw_num_heads) <= 0:
            raise ValueError(
                "model.cross_jaw_num_heads must be > 0, "
                f"got {self.cross_jaw_num_heads}"
            )
        if int(self.d_model) % int(self.cross_jaw_num_heads) != 0:
            raise ValueError(
                "model.d_model must be divisible by model.cross_jaw_num_heads, "
                f"got d_model={self.d_model}, cross_jaw_num_heads={self.cross_jaw_num_heads}"
            )
        if int(self.cross_jaw_d_ff) <= 0:
            raise ValueError(
                f"model.cross_jaw_d_ff must be > 0, got {self.cross_jaw_d_ff}"
            )
        if not (0.0 <= float(self.cross_jaw_dropout) < 1.0):
            raise ValueError(
                "model.cross_jaw_dropout must be in [0,1), "
                f"got {self.cross_jaw_dropout}"
            )
        if int(self.cross_jaw_bias_mlp_hidden) <= 0:
            raise ValueError(
                "model.cross_jaw_bias_mlp_hidden must be > 0, "
                f"got {self.cross_jaw_bias_mlp_hidden}"
            )
        cross_jaw_bias_feature_mode = (
            str(self.cross_jaw_bias_feature_mode).strip().lower()
        )
        allowed_cross_jaw_bias_feature_modes = {
            "dist_log_inv",
            "dist_h_v_decomposed",
        }
        if cross_jaw_bias_feature_mode not in allowed_cross_jaw_bias_feature_modes:
            raise ValueError(
                "model.cross_jaw_bias_feature_mode must be one of "
                f"{sorted(allowed_cross_jaw_bias_feature_modes)}, "
                f"got {self.cross_jaw_bias_feature_mode!r}"
            )
        object.__setattr__(
            self, "cross_jaw_bias_feature_mode", cross_jaw_bias_feature_mode
        )
        cross_jaw_locked_query_mode = (
            str(self.cross_jaw_locked_query_mode).strip().lower()
        )
        if cross_jaw_locked_query_mode not in {"normal", "key_value_only"}:
            raise ValueError(
                "model.cross_jaw_locked_query_mode must be one of "
                "normal|key_value_only, "
                f"got {self.cross_jaw_locked_query_mode!r}"
            )
        object.__setattr__(
            self, "cross_jaw_locked_query_mode", cross_jaw_locked_query_mode
        )
        graph_mode = str(self.tooth_graph_integration_mode).strip().lower()
        allowed_graph_modes = {"none", "replace_cross_jaw", "post_decoder_residual"}
        if graph_mode not in allowed_graph_modes:
            raise ValueError(
                "model.tooth_graph_integration_mode must be one of "
                f"{sorted(allowed_graph_modes)}, got {self.tooth_graph_integration_mode!r}"
            )
        object.__setattr__(self, "tooth_graph_integration_mode", graph_mode)
        if (
            self.decoder_block_schedule.count("cross_jaw") > 0
            and graph_mode == "replace_cross_jaw"
        ):
            raise ValueError(
                "model.decoder_block_schedule contains cross_jaw, but "
                "model.tooth_graph_integration_mode=replace_cross_jaw disables "
                "cross-jaw blocks."
            )
        if int(self.tooth_graph_layers) <= 0:
            raise ValueError(
                f"model.tooth_graph_layers must be > 0, got {self.tooth_graph_layers}"
            )
        if int(self.tooth_graph_hidden) <= 0:
            raise ValueError(
                f"model.tooth_graph_hidden must be > 0, got {self.tooth_graph_hidden}"
            )
        if not (0.0 <= float(self.tooth_graph_dropout) < 1.0):
            raise ValueError(
                f"model.tooth_graph_dropout must be in [0,1), got {self.tooth_graph_dropout}"
            )
        graph_edge_mode = str(self.tooth_graph_edge_mode).strip().lower()
        allowed_graph_edge_modes = {"opposite_only", "multiscale"}
        if graph_edge_mode not in allowed_graph_edge_modes:
            raise ValueError(
                "model.tooth_graph_edge_mode must be one of "
                f"{sorted(allowed_graph_edge_modes)}, got {self.tooth_graph_edge_mode!r}"
            )
        object.__setattr__(self, "tooth_graph_edge_mode", graph_edge_mode)
        if int(self.tooth_graph_opposite_k) <= 0:
            raise ValueError(
                "model.tooth_graph_opposite_k must be > 0, "
                f"got {self.tooth_graph_opposite_k}"
            )
        if int(self.tooth_graph_same_jaw_local_k) <= 0:
            raise ValueError(
                "model.tooth_graph_same_jaw_local_k must be > 0, "
                f"got {self.tooth_graph_same_jaw_local_k}"
            )
        if int(self.tooth_graph_knn_k) <= 0:
            raise ValueError(
                f"model.tooth_graph_knn_k must be > 0, got {self.tooth_graph_knn_k}"
            )
        locked_embedding_init = str(self.locked_embedding_init).strip().lower()
        if locked_embedding_init not in {"zero", "small_normal"}:
            raise ValueError(
                "model.locked_embedding_init must be one of zero|small_normal, "
                f"got {self.locked_embedding_init!r}"
            )
        object.__setattr__(self, "locked_embedding_init", locked_embedding_init)
        if self.jaw_token_head_fusion == "concat" and (not self.jaw_tokens_to_heads):
            raise ValueError(
                "model.jaw_token_head_fusion=concat requires model.jaw_tokens_to_heads=true"
            )

        uses_new_ab = bool(
            self.global_attention_mode == "spatial_bias"
            or self.use_jaw_tokens
            or self.use_bite_features
            or self.use_cross_jaw_attention
            or graph_mode != "none"
        )
        if uses_new_ab and self.decoder_mode != "jaw_local_global":
            raise ValueError(
                "A/B/C/cross-jaw v1 modules require model.decoder_mode=jaw_local_global. "
                f"Got decoder_mode={self.decoder_mode}."
            )

        legacy = self.trans_head_zero_init
        if legacy is not None:
            legacy_mode = "zero" if bool(legacy) else "default"
            if mode == "default":
                mode = legacy_mode
            elif mode != legacy_mode:
                raise ValueError(
                    "Conflicting model fields: trans_head_output_init="
                    f"{mode} vs trans_head_zero_init={legacy}."
                )
        object.__setattr__(self, "trans_head_output_init", mode)


@dataclass(frozen=True)
class LossConfig:
    """Configuration of weighted training loss terms and metric variants.

    NOTE:
    - If `w_rot`/`w_trans` are omitted in YAML, defaults 0.5/0.5 are used,
      so rotation/translation terms remain enabled unless explicitly set to 0.

    Attributes:
        use_pointwise: Global pointwise-loss switch. If `False`, pointwise is
            disabled and `training.pointwise_*` parameters are ignored.
        use_bite_tight: Enable cross-jaw bite-tight loss branch.
        use_difficulty_weighting: Enable anti-collapse tooth-level weighting
            for rotation/translation losses.
        difficulty_weighting_mode: Difficulty signal routing mode:
            - `shared`: legacy combined weight from shift+angle can be applied
              to both rot/trans terms.
            - `split_terms`: angle affects only rotation term, shift affects
              only translation term.
        difficulty_use_shift: Include center-shift-based difficulty signal.
        difficulty_use_angle: Include rotation-angle-based difficulty signal.
        difficulty_apply_to_rot: Apply difficulty weights to rotation loss.
        difficulty_apply_to_trans: Apply difficulty weights to translation loss.
        difficulty_shift_threshold_mm: Shift threshold (mm) where ramp starts.
        difficulty_shift_ramp_mm: Shift ramp length (mm) for smooth weighting.
        difficulty_shift_gain: Additive gain for shift score in final weight.
        difficulty_angle_threshold_deg: Angle threshold (deg) where ramp starts.
        difficulty_angle_ramp_deg: Angle ramp length (deg) for smooth weighting.
        difficulty_angle_gain: Additive gain for angle score in final weight.
        difficulty_weight_min: Lower clamp bound for per-tooth weight.
        difficulty_weight_max: Upper clamp bound for per-tooth weight.
        difficulty_normalize_mean_one: Normalize masked mean tooth weight to 1.
        normalize_effective_term_weights_mean_one: If `True`, normalize final
            rot/trans per-tooth weights to masked mean 1 **after** social-six
            multiplication, stabilizing effective loss scale across batches.
        use_social_six_weighting: Enable social-six weighting policy for
            rotation/translation loss terms.
        social_six_mul: Weight multiplier for social-six teeth (`>= 1`).
        social_six_apply_to_rot: Apply social-six weights to rotation loss.
        social_six_apply_to_trans: Apply social-six weights to translation loss.
        social_six_tooth_ids_upper: Upper-arch social-six tooth ids.
        social_six_tooth_ids_lower: Lower-arch social-six tooth ids.
        social_six_fallback_to_slots_if_no_labels: If `True`, fallback to
            Zadora-style slot ranges `[5:11]` and `[21:27]` when
            `tooth_label_ids` are unavailable.
        w_rot: Weight of quaternion rotation loss.
        w_trans: Weight of translation loss.
        w_collision: Weight of collision penalty.
        bite_eps_mm: Allowed tightening vs GT before bite penalty starts.
        bite_c_min_mm: Absolute floor for target clearance in mm.
        bite_candidate_m: Candidate nearest-neighbor count per side.
        bite_top_k_pairs: Number of strongest violating pairs per case.
        bite_pair_nn_k: Number of smallest NN distances for pair proxy.
        bite_max_points_per_tooth: Point cap per tooth for bite proxy.
        rot_mode: Rotation metric (`geodesic|cosine_square`).
        trans_mode: Translation metric (`l1|l2`).
        collision_margin: Safety threshold for collision penalty.
        collision_max_points_per_tooth: Subsample size used in collision term.
    """

    use_pointwise: bool = (
        False  # Global pointwise-loss switch (training.pointwise_* is ignored when False)
    )
    use_bite_tight: bool = (
        False  # Enable cross-jaw bite-tight penalty branch
    )
    use_difficulty_weighting: bool = (
        True  # Enable anti-collapse tooth weighting from GT shift/angle
    )
    difficulty_weighting_mode: str = (
        "shared"  # shared|split_terms difficulty routing for rot/trans terms
    )
    difficulty_use_shift: bool = True  # Use GT center shift in mm as difficulty signal
    difficulty_use_angle: bool = (
        True  # Use GT rotation angle in deg as difficulty signal
    )
    difficulty_apply_to_rot: bool = (
        True  # Apply difficulty weights to rotation loss term
    )
    difficulty_apply_to_trans: bool = (
        True  # Apply difficulty weights to translation loss term
    )
    difficulty_shift_threshold_mm: float = (
        0.5  # Shift threshold (mm) where smooth ramp starts
    )
    difficulty_shift_ramp_mm: float = 0.5  # Shift smooth-ramp length in mm (> 0)
    difficulty_shift_gain: float = 1.0  # Additive gain for normalized shift score
    difficulty_angle_threshold_deg: float = (
        5.0  # Angle threshold (deg) where smooth ramp starts
    )
    difficulty_angle_ramp_deg: float = 5.0  # Angle smooth-ramp length in deg (> 0)
    difficulty_angle_gain: float = 1.0  # Additive gain for normalized angle score
    difficulty_weight_min: float = 1.0  # Lower clamp for final per-tooth weight
    difficulty_weight_max: float = 3.0  # Upper clamp for final per-tooth weight
    difficulty_normalize_mean_one: bool = True  # Normalize masked mean weight to ~1.0
    normalize_effective_term_weights_mean_one: bool = (
        True  # Re-normalize final rot/trans tooth weights after social-six multiplication
    )
    use_social_six_weighting: bool = (
        True  # Enable social-six weighting policy for rot/trans losses
    )
    social_six_mul: float = 3.0  # Multiplier for social-six teeth (>= 1)
    social_six_apply_to_rot: bool = True  # Apply social-six weighting to rotation loss
    social_six_apply_to_trans: bool = (
        True  # Apply social-six weighting to translation loss
    )
    social_six_tooth_ids_upper: tuple[int, ...] = (
        6,
        7,
        8,
        9,
        10,
        11,
    )  # Upper social-six tooth ids
    social_six_tooth_ids_lower: tuple[int, ...] = (
        22,
        23,
        24,
        25,
        26,
        27,
    )  # Lower social-six tooth ids
    social_six_fallback_to_slots_if_no_labels: bool = (
        True  # Fallback to slot ranges if tooth labels are absent
    )
    w_rot: float = 0.5  # Weight of rotation loss term (set 0 to disable)
    w_trans: float = 0.5  # Weight of translation loss term (set 0 to disable)
    w_collision: float = 0.0  # Weight of collision term (set 0 to disable)
    bite_eps_mm: float = 0.10  # Allowed tightening vs GT before penalty starts
    bite_c_min_mm: float = 0.10  # Absolute floor for target clearance
    bite_candidate_m: int = 2  # Nearest candidates per side (upper->lower, lower->upper)
    bite_top_k_pairs: int = 4  # Number of strongest violating pairs used in reduction
    bite_pair_nn_k: int = 8  # k-smallest NN points per pair for clearance proxy
    bite_max_points_per_tooth: int = (
        128  # Deterministic point cap per tooth for bite proxy speed
    )
    use_bite_horizontal_vector: bool = (
        False  # Enable relative horizontal upper/lower bite-vector loss
    )
    w_bite_horizontal_vector: float = 0.0  # Weight for horizontal bite-vector loss
    bite_horizontal_norm_mm: float = 1.0  # Smooth-L1 normalization for vector error
    bite_horizontal_candidate_m: int = 2  # Symmetric nearest target pairs per side
    bite_horizontal_target_pair_max_mm: float = (
        15.0  # Ignore target pairs farther apart in projected horizontal plane
    )
    use_asymmetric_shift_progress: bool = (
        False  # Enable world-mm anti-undershoot progress loss
    )
    w_asymmetric_shift_progress: float = 0.0  # Outer weight for asymmetric progress loss
    asymmetric_shift_under_weight: float = (
        2.0  # Multiplier for undershoot errors before outer weight
    )
    asymmetric_shift_over_weight: float = (
        1.0  # Multiplier for overshoot errors before outer weight
    )
    asymmetric_shift_norm_mm: float = 1.0  # Smooth-L1 normalization in world mm
    asymmetric_shift_min_target_mm: float = (
        0.5  # Ignore near-static target shifts below this magnitude
    )
    locked_tooth_loss_multiplier: float = (
        1.0  # Extra raw rot/trans loss multiplier for locked teeth
    )
    locked_supervision_mode: Literal["regular", "replace_identity"] = (
        "regular"  # v14: regular v13 stacking or movable-only + identity branch
    )
    use_locked_identity_loss: bool = False  # Enable dedicated raw locked identity loss
    w_locked_identity: float = 0.0  # Outer weight for dedicated locked identity loss
    locked_identity_trans_norm_mm: float = 1.0  # Smooth-L1 center normalization
    locked_identity_rot_norm_deg: float = 5.0  # Smooth-L1 rotation normalization
    locked_identity_trans_weight: float = 1.0  # Inside locked identity branch
    locked_identity_rot_weight: float = 0.3  # Inside locked identity branch
    use_hard_locked_geometry_for_bite_collision: bool = (
        False  # Use identity-locked geometry in bite/collision auxiliary losses
    )
    use_asymmetric_rot_progress: bool = False  # SO(3) axis-progress anti-undershoot
    w_asymmetric_rot_progress: float = 0.0  # Outer weight for rotation progress branch
    asymmetric_rot_under_weight: float = 2.0  # Undershoot branch multiplier
    asymmetric_rot_over_weight: float = 1.0  # Overshoot branch multiplier
    asymmetric_rot_norm_deg: float = 5.0  # Smooth-L1 normalization in degrees
    asymmetric_rot_min_target_deg: float = 3.0  # Ignore tiny/noisy target rotations
    asymm_progress_schedule: Literal["constant", "warmup_hold_decay"] = (
        "constant"  # Epoch schedule for asymmetric shift/rotation outer weights
    )
    asymm_progress_start_epoch: int = (
        1  # First epoch where warmup_hold_decay can become non-zero
    )
    asymm_progress_warmup_epochs: int = (
        0  # Ramp duration from 0 to configured asymm weights; 0 = immediate
    )
    asymm_progress_decay_start_epoch: int = (
        0  # First decay epoch; <=0 disables decay and holds full scale
    )
    asymm_progress_decay_epochs: int = (
        0  # Decay duration from scale 1 to final_scale; 0 = immediate decay
    )
    asymm_progress_final_scale: float = (
        1.0  # Final multiplier after decay; 1 keeps full configured weights
    )
    use_asymmetric_zone_multipliers: bool = False  # Optional zone multipliers
    asymm_zone_anterior_multiplier: float = 1.3
    asymm_zone_premolar_multiplier: float = 1.0
    asymm_zone_molar_multiplier: float = 0.7
    rot_mode: str = "geodesic"  # Rotation loss: geodesic|cosine_square
    trans_mode: str = "l2"  # Translation loss: l1|l2
    collision_margin: float = 0.2  # Safe distance threshold for collision penalty
    collision_max_points_per_tooth: int = (
        256  # Point subsample per tooth for collision speed
    )
    use_locked_neighbor_collision: bool = (
        False  # Target same-jaw locked-neighbor clearance during training
    )
    w_locked_neighbor_collision: float = 0.0  # Outer weight for locked-neighbor loss
    locked_neighbor_collision_mode: Literal["target_aware", "fixed_margin"] = (
        "target_aware"  # target_aware tracks GT contact; fixed_margin enforces floor
    )
    locked_neighbor_collision_margin_mm: float = (
        0.10  # Fixed-margin clearance target in world mm
    )
    locked_neighbor_collision_eps_mm: float = (
        0.03  # Target-aware slack: predicted may be this much tighter than GT
    )
    locked_neighbor_collision_c_min_mm: float = (
        0.02  # Target-aware minimum clearance target in world mm
    )
    locked_neighbor_collision_slot_radius: int = (
        2  # Same-jaw slot radius around locked teeth
    )
    locked_neighbor_collision_pair_nn_k: int = (
        8  # k-smallest NN distances for clearance proxy
    )
    locked_neighbor_collision_max_points_per_tooth: int = (
        128  # Deterministic point cap per tooth for locked-neighbor loss
    )
    locked_neighbor_collision_sampling_mode: Literal[
        "deterministic_stride", "random"
    ] = "deterministic_stride"
    use_intra_arch_neighbor_contact: bool = (
        False  # Same-jaw neighbor contact metrics/loss for movable-movable contacts
    )
    w_intra_arch_neighbor_contact: float = 0.0  # Outer weight for intra-arch contact
    intra_arch_contact_mode: Literal["target_aware", "fixed_margin"] = (
        "target_aware"  # target_aware tracks GT contact; fixed_margin enforces floor
    )
    intra_arch_contact_use_close_penalty: bool = (
        True  # Penalize predicted contact tighter than target threshold
    )
    intra_arch_contact_use_open_penalty: bool = (
        False  # Penalize predicted contact opened beyond GT + open_eps
    )
    intra_arch_contact_close_weight: float = 1.0
    intra_arch_contact_open_weight: float = 0.25
    intra_arch_contact_margin_mm: float = 0.10  # fixed_margin close threshold
    intra_arch_contact_close_eps_mm: float = 0.03  # target-aware close slack
    intra_arch_contact_open_eps_mm: float = 0.10  # target-aware open slack
    intra_arch_contact_c_min_mm: float = 0.02  # close threshold floor
    intra_arch_contact_slot_radius: int = 1  # Same-jaw slot distance
    intra_arch_contact_pair_nn_k: int = 8  # k-smallest NN distances for loss proxy
    intra_arch_contact_max_points_per_tooth: int = 128
    intra_arch_contact_sampling_mode: Literal[
        "deterministic_stride", "random"
    ] = "deterministic_stride"
    intra_arch_contact_include_movable_movable: bool = True
    intra_arch_contact_include_locked_movable: bool = (
        False  # Default false: locked-movable is owned by locked_neighbor_collision
    )
    intra_arch_contact_include_locked_locked_in_metrics: bool = True
    use_occlusal_projection_overlap: bool = (
        False  # Legacy v9 proxy: match predicted vs GT occlusal projection overlap
    )
    w_occlusal_projection_overlap: float = 0.0  # Smooth-L1 overlap proxy weight
    use_occlusal_distance_uniformity: bool = (
        False  # Legacy v9 proxy: match predicted vs GT occlusal NN-distance mean
    )
    w_occlusal_distance_uniformity: float = 0.0  # Smooth-L1 uniformity proxy weight
    occlusal_projection_tau_mm: float = 0.07  # OCC-style overlap/contact threshold
    occlusal_candidate_m: int = 2  # Opposite-jaw nearest candidates per side
    occlusal_pair_nn_k: int = 8  # k-smallest NN distances for uniformity proxy
    occlusal_max_points_per_tooth: int = 128  # Deterministic point cap per tooth
    use_paper_l_uni: bool = False  # v10 paper-like L_uni = L_ant + w_pior * L_pior
    w_paper_l_uni: float = 0.0  # Effective paper L_uni weight after warmup target
    paper_l_uni_start_epoch: int = 20  # First epoch where paper L_uni can be non-zero
    paper_l_uni_warmup_epochs: int = 20  # Linear warmup duration for w_paper_l_uni
    paper_l_uni_w_pior: float = 2.0  # Posterior term multiplier inside L_uni
    paper_l_ant_center_weight: float = 1.0  # L_ant center term weight
    paper_l_ant_peak_weight: float = 1.0  # L_ant incisal/peak point term weight
    paper_l_ant_axis_weight: float = 1.0  # L_ant axis cosine term weight
    paper_l_ant_center_norm_mm: float = 1.0  # Center-error normalization in mm
    paper_l_ant_peak_norm_mm: float = 1.0  # Peak-error normalization in mm
    paper_l_pior_var_norm_mm2: float = 0.10  # Posterior vertical variance normalization in mm^2
    paper_l_pior_projection_tau_mm: float = 0.07  # Lateral projected contact range
    paper_l_pior_distance_mode: Literal[
        "normal_axis", "euclidean_3d", "projected_2d"
    ] = "normal_axis"  # Distance value used for posterior variance
    paper_l_pior_candidate_m: int = 2  # Nearest opposite-jaw candidate count
    paper_l_pior_max_points_per_tooth: int = 128  # Point cap for posterior term
    paper_l_ant_tooth_ids_upper: tuple[int, ...] = (6, 7, 8, 9, 10, 11)
    paper_l_ant_tooth_ids_lower: tuple[int, ...] = (22, 23, 24, 25, 26, 27)

    def __post_init__(self) -> None:
        """Validate difficulty/social-six configuration."""
        difficulty_mode = str(self.difficulty_weighting_mode).strip().lower()
        if difficulty_mode not in {"shared", "split_terms"}:
            raise ValueError(
                "loss.difficulty_weighting_mode must be one of shared|split_terms, "
                f"got {self.difficulty_weighting_mode!r}"
            )
        object.__setattr__(self, "difficulty_weighting_mode", difficulty_mode)
        if float(self.social_six_mul) < 1.0:
            raise ValueError(
                f"loss.social_six_mul must be >= 1, got {self.social_six_mul}"
            )
        if float(self.bite_eps_mm) < 0.0:
            raise ValueError(
                f"loss.bite_eps_mm must be >= 0, got {self.bite_eps_mm}"
            )
        if float(self.bite_c_min_mm) < 0.0:
            raise ValueError(
                f"loss.bite_c_min_mm must be >= 0, got {self.bite_c_min_mm}"
            )
        if int(self.bite_candidate_m) <= 0:
            raise ValueError(
                f"loss.bite_candidate_m must be > 0, got {self.bite_candidate_m}"
            )
        if int(self.bite_top_k_pairs) <= 0:
            raise ValueError(
                f"loss.bite_top_k_pairs must be > 0, got {self.bite_top_k_pairs}"
            )
        if int(self.bite_pair_nn_k) <= 0:
            raise ValueError(
                f"loss.bite_pair_nn_k must be > 0, got {self.bite_pair_nn_k}"
            )
        if int(self.bite_max_points_per_tooth) <= 0:
            raise ValueError(
                "loss.bite_max_points_per_tooth must be > 0, "
                f"got {self.bite_max_points_per_tooth}"
            )
        if float(self.w_bite_horizontal_vector) < 0.0:
            raise ValueError(
                "loss.w_bite_horizontal_vector must be >= 0, "
                f"got {self.w_bite_horizontal_vector}"
            )
        if float(self.bite_horizontal_norm_mm) <= 0.0:
            raise ValueError(
                "loss.bite_horizontal_norm_mm must be > 0, "
                f"got {self.bite_horizontal_norm_mm}"
            )
        if int(self.bite_horizontal_candidate_m) <= 0:
            raise ValueError(
                "loss.bite_horizontal_candidate_m must be > 0, "
                f"got {self.bite_horizontal_candidate_m}"
            )
        if float(self.bite_horizontal_target_pair_max_mm) <= 0.0:
            raise ValueError(
                "loss.bite_horizontal_target_pair_max_mm must be > 0, "
                f"got {self.bite_horizontal_target_pair_max_mm}"
            )
        if float(self.w_asymmetric_shift_progress) < 0.0:
            raise ValueError(
                "loss.w_asymmetric_shift_progress must be >= 0, "
                f"got {self.w_asymmetric_shift_progress}"
            )
        if float(self.asymmetric_shift_under_weight) < 0.0:
            raise ValueError(
                "loss.asymmetric_shift_under_weight must be >= 0, "
                f"got {self.asymmetric_shift_under_weight}"
            )
        if float(self.asymmetric_shift_over_weight) < 0.0:
            raise ValueError(
                "loss.asymmetric_shift_over_weight must be >= 0, "
                f"got {self.asymmetric_shift_over_weight}"
            )
        if float(self.asymmetric_shift_norm_mm) <= 0.0:
            raise ValueError(
                "loss.asymmetric_shift_norm_mm must be > 0, "
                f"got {self.asymmetric_shift_norm_mm}"
            )
        if float(self.asymmetric_shift_min_target_mm) < 0.0:
            raise ValueError(
                "loss.asymmetric_shift_min_target_mm must be >= 0, "
                f"got {self.asymmetric_shift_min_target_mm}"
            )
        if float(self.locked_tooth_loss_multiplier) < 0.0:
            raise ValueError(
                "loss.locked_tooth_loss_multiplier must be >= 0, "
                f"got {self.locked_tooth_loss_multiplier}"
            )
        locked_supervision_mode = str(self.locked_supervision_mode).strip().lower()
        if locked_supervision_mode not in {"regular", "replace_identity"}:
            raise ValueError(
                "loss.locked_supervision_mode must be one of "
                "regular|replace_identity, "
                f"got {self.locked_supervision_mode!r}"
            )
        object.__setattr__(
            self, "locked_supervision_mode", locked_supervision_mode
        )
        if float(self.w_locked_identity) < 0.0:
            raise ValueError(
                "loss.w_locked_identity must be >= 0, "
                f"got {self.w_locked_identity}"
            )
        if float(self.locked_identity_trans_norm_mm) <= 0.0:
            raise ValueError(
                "loss.locked_identity_trans_norm_mm must be > 0, "
                f"got {self.locked_identity_trans_norm_mm}"
            )
        if float(self.locked_identity_rot_norm_deg) <= 0.0:
            raise ValueError(
                "loss.locked_identity_rot_norm_deg must be > 0, "
                f"got {self.locked_identity_rot_norm_deg}"
            )
        if float(self.locked_identity_trans_weight) < 0.0:
            raise ValueError(
                "loss.locked_identity_trans_weight must be >= 0, "
                f"got {self.locked_identity_trans_weight}"
            )
        if float(self.locked_identity_rot_weight) < 0.0:
            raise ValueError(
                "loss.locked_identity_rot_weight must be >= 0, "
                f"got {self.locked_identity_rot_weight}"
            )
        if float(self.w_asymmetric_rot_progress) < 0.0:
            raise ValueError(
                "loss.w_asymmetric_rot_progress must be >= 0, "
                f"got {self.w_asymmetric_rot_progress}"
            )
        if float(self.asymmetric_rot_under_weight) < 0.0:
            raise ValueError(
                "loss.asymmetric_rot_under_weight must be >= 0, "
                f"got {self.asymmetric_rot_under_weight}"
            )
        if float(self.asymmetric_rot_over_weight) < 0.0:
            raise ValueError(
                "loss.asymmetric_rot_over_weight must be >= 0, "
                f"got {self.asymmetric_rot_over_weight}"
            )
        if float(self.asymmetric_rot_norm_deg) <= 0.0:
            raise ValueError(
                "loss.asymmetric_rot_norm_deg must be > 0, "
                f"got {self.asymmetric_rot_norm_deg}"
            )
        if float(self.asymmetric_rot_min_target_deg) < 0.0:
            raise ValueError(
                "loss.asymmetric_rot_min_target_deg must be >= 0, "
                f"got {self.asymmetric_rot_min_target_deg}"
            )
        asymm_schedule = str(self.asymm_progress_schedule).strip().lower()
        if asymm_schedule not in {"constant", "warmup_hold_decay"}:
            raise ValueError(
                "loss.asymm_progress_schedule must be one of "
                "constant|warmup_hold_decay, "
                f"got {self.asymm_progress_schedule!r}"
            )
        object.__setattr__(self, "asymm_progress_schedule", asymm_schedule)
        if int(self.asymm_progress_start_epoch) < 1:
            raise ValueError(
                "loss.asymm_progress_start_epoch must be >= 1, "
                f"got {self.asymm_progress_start_epoch}"
            )
        if int(self.asymm_progress_warmup_epochs) < 0:
            raise ValueError(
                "loss.asymm_progress_warmup_epochs must be >= 0, "
                f"got {self.asymm_progress_warmup_epochs}"
            )
        if int(self.asymm_progress_decay_start_epoch) < 0:
            raise ValueError(
                "loss.asymm_progress_decay_start_epoch must be >= 0, "
                f"got {self.asymm_progress_decay_start_epoch}"
            )
        if int(self.asymm_progress_decay_epochs) < 0:
            raise ValueError(
                "loss.asymm_progress_decay_epochs must be >= 0, "
                f"got {self.asymm_progress_decay_epochs}"
            )
        if float(self.asymm_progress_final_scale) < 0.0:
            raise ValueError(
                "loss.asymm_progress_final_scale must be >= 0, "
                f"got {self.asymm_progress_final_scale}"
            )
        for name in (
            "asymm_zone_anterior_multiplier",
            "asymm_zone_premolar_multiplier",
            "asymm_zone_molar_multiplier",
        ):
            if float(getattr(self, name)) < 0.0:
                raise ValueError(f"loss.{name} must be >= 0, got {getattr(self, name)}")
        if float(self.w_locked_neighbor_collision) < 0.0:
            raise ValueError(
                "loss.w_locked_neighbor_collision must be >= 0, "
                f"got {self.w_locked_neighbor_collision}"
            )
        ln_mode = str(self.locked_neighbor_collision_mode).strip().lower()
        if ln_mode not in {"target_aware", "fixed_margin"}:
            raise ValueError(
                "loss.locked_neighbor_collision_mode must be one of "
                "target_aware|fixed_margin, "
                f"got {self.locked_neighbor_collision_mode!r}"
            )
        object.__setattr__(self, "locked_neighbor_collision_mode", ln_mode)
        ln_sampling = str(self.locked_neighbor_collision_sampling_mode).strip().lower()
        if ln_sampling not in {"deterministic_stride", "random"}:
            raise ValueError(
                "loss.locked_neighbor_collision_sampling_mode must be one of "
                "deterministic_stride|random, "
                f"got {self.locked_neighbor_collision_sampling_mode!r}"
            )
        object.__setattr__(
            self, "locked_neighbor_collision_sampling_mode", ln_sampling
        )
        for name in (
            "locked_neighbor_collision_margin_mm",
            "locked_neighbor_collision_eps_mm",
            "locked_neighbor_collision_c_min_mm",
        ):
            if float(getattr(self, name)) < 0.0:
                raise ValueError(f"loss.{name} must be >= 0, got {getattr(self, name)}")
        for name in (
            "locked_neighbor_collision_slot_radius",
            "locked_neighbor_collision_pair_nn_k",
            "locked_neighbor_collision_max_points_per_tooth",
        ):
            if int(getattr(self, name)) <= 0:
                raise ValueError(f"loss.{name} must be > 0, got {getattr(self, name)}")
        if float(self.w_intra_arch_neighbor_contact) < 0.0:
            raise ValueError(
                "loss.w_intra_arch_neighbor_contact must be >= 0, "
                f"got {self.w_intra_arch_neighbor_contact}"
            )
        intra_mode = str(self.intra_arch_contact_mode).strip().lower()
        if intra_mode not in {"target_aware", "fixed_margin"}:
            raise ValueError(
                "loss.intra_arch_contact_mode must be one of "
                "target_aware|fixed_margin, "
                f"got {self.intra_arch_contact_mode!r}"
            )
        object.__setattr__(self, "intra_arch_contact_mode", intra_mode)
        intra_sampling = str(self.intra_arch_contact_sampling_mode).strip().lower()
        if intra_sampling not in {"deterministic_stride", "random"}:
            raise ValueError(
                "loss.intra_arch_contact_sampling_mode must be one of "
                "deterministic_stride|random, "
                f"got {self.intra_arch_contact_sampling_mode!r}"
            )
        object.__setattr__(self, "intra_arch_contact_sampling_mode", intra_sampling)
        for name in (
            "intra_arch_contact_close_weight",
            "intra_arch_contact_open_weight",
            "intra_arch_contact_margin_mm",
            "intra_arch_contact_close_eps_mm",
            "intra_arch_contact_open_eps_mm",
            "intra_arch_contact_c_min_mm",
        ):
            if float(getattr(self, name)) < 0.0:
                raise ValueError(f"loss.{name} must be >= 0, got {getattr(self, name)}")
        for name in (
            "intra_arch_contact_slot_radius",
            "intra_arch_contact_pair_nn_k",
            "intra_arch_contact_max_points_per_tooth",
        ):
            if int(getattr(self, name)) <= 0:
                raise ValueError(f"loss.{name} must be > 0, got {getattr(self, name)}")
        for name in (
            "w_occlusal_projection_overlap",
            "w_occlusal_distance_uniformity",
            "w_paper_l_uni",
        ):
            if float(getattr(self, name)) < 0.0:
                raise ValueError(f"loss.{name} must be >= 0, got {getattr(self, name)}")
        if float(self.occlusal_projection_tau_mm) < 0.0:
            raise ValueError(
                "loss.occlusal_projection_tau_mm must be >= 0, "
                f"got {self.occlusal_projection_tau_mm}"
            )
        if int(self.occlusal_candidate_m) <= 0:
            raise ValueError(
                f"loss.occlusal_candidate_m must be > 0, got {self.occlusal_candidate_m}"
            )
        if int(self.occlusal_pair_nn_k) <= 0:
            raise ValueError(
                f"loss.occlusal_pair_nn_k must be > 0, got {self.occlusal_pair_nn_k}"
            )
        if int(self.occlusal_max_points_per_tooth) <= 0:
            raise ValueError(
                "loss.occlusal_max_points_per_tooth must be > 0, "
                f"got {self.occlusal_max_points_per_tooth}"
            )
        if int(self.paper_l_uni_start_epoch) < 1:
            raise ValueError(
                "loss.paper_l_uni_start_epoch must be >= 1, "
                f"got {self.paper_l_uni_start_epoch}"
            )
        if int(self.paper_l_uni_warmup_epochs) < 0:
            raise ValueError(
                "loss.paper_l_uni_warmup_epochs must be >= 0, "
                f"got {self.paper_l_uni_warmup_epochs}"
            )
        for name in (
            "paper_l_ant_center_weight",
            "paper_l_ant_peak_weight",
            "paper_l_ant_axis_weight",
        ):
            if float(getattr(self, name)) < 0.0:
                raise ValueError(f"loss.{name} must be >= 0, got {getattr(self, name)}")
        for name in (
            "paper_l_uni_w_pior",
            "paper_l_ant_center_norm_mm",
            "paper_l_ant_peak_norm_mm",
            "paper_l_pior_var_norm_mm2",
            "paper_l_pior_projection_tau_mm",
        ):
            if float(getattr(self, name)) <= 0.0:
                raise ValueError(f"loss.{name} must be > 0, got {getattr(self, name)}")
        if int(self.paper_l_pior_candidate_m) <= 0:
            raise ValueError(
                "loss.paper_l_pior_candidate_m must be > 0, "
                f"got {self.paper_l_pior_candidate_m}"
            )
        if int(self.paper_l_pior_max_points_per_tooth) <= 0:
            raise ValueError(
                "loss.paper_l_pior_max_points_per_tooth must be > 0, "
                f"got {self.paper_l_pior_max_points_per_tooth}"
            )
        distance_mode = str(self.paper_l_pior_distance_mode).strip().lower()
        if distance_mode not in {"normal_axis", "euclidean_3d", "projected_2d"}:
            raise ValueError(
                "loss.paper_l_pior_distance_mode must be one of "
                "normal_axis|euclidean_3d|projected_2d, "
                f"got {self.paper_l_pior_distance_mode!r}"
            )
        object.__setattr__(self, "paper_l_pior_distance_mode", distance_mode)

        upper = tuple(int(v) for v in self.social_six_tooth_ids_upper)
        lower = tuple(int(v) for v in self.social_six_tooth_ids_lower)
        if self.use_social_six_weighting and len(upper) == 0 and len(lower) == 0:
            raise ValueError(
                "loss.use_social_six_weighting=true requires non-empty social_six_tooth_ids_upper or social_six_tooth_ids_lower"
            )
        object.__setattr__(self, "social_six_tooth_ids_upper", upper)
        object.__setattr__(self, "social_six_tooth_ids_lower", lower)
        object.__setattr__(
            self,
            "paper_l_ant_tooth_ids_upper",
            tuple(int(v) for v in self.paper_l_ant_tooth_ids_upper),
        )
        object.__setattr__(
            self,
            "paper_l_ant_tooth_ids_lower",
            tuple(int(v) for v in self.paper_l_ant_tooth_ids_lower),
        )


@dataclass(frozen=True)
class RuntimeConfig:
    """Runtime settings.

    Notes:
        - `seed` is used by both training and inference scripts.
        - `batch_size/min_points_per_tooth/max_points_per_tooth` are used by
          synthetic inference mode in `inference_real.py`.

    Attributes:
        seed: Global random seed.
        batch_size: Synthetic inference batch size.
        min_points_per_tooth: Synthetic generator minimum points per tooth.
        max_points_per_tooth: Synthetic generator maximum points per tooth.
        output_space: Inference translation output space:
            - `normalized`: keep model output as-is
            - `world`: apply full denormalization (`*scale + shift`)
        export_revision_json: If true, export predicted transforms as GT-style
            revision JSON (`R,b` matrices in world coordinates).
        revision_json_subdir: Subdirectory under inference output dir for
            predicted revision JSON files.
        case_json_subdir: Subdirectory under inference output dir for
            per-case prediction/evaluation JSON payloads.
        export_target_revision_json: If true, `inference_with_gt.py` also
            exports target transforms as GT-style revision JSON.
        target_revision_json_subdir: Subdirectory under inference output dir
            for target revision JSON files.
        use_train_snapshot: If true, inference rebuilds model/loss/preprocessing
            from training `config_snapshot.json`.
        train_run_id: Train run folder id under `train_logs/` and `checkpoints/`
            (for example `20260319_233813`).
        config_snapshot_path: Optional explicit path to `config_snapshot.json`.
            If set, it overrides automatic `<train_logs>/<run_id>/config_snapshot.json`.
        checkpoint_path: Optional explicit checkpoint path in config.
            If set, it overrides run-based checkpoint resolution.
        checkpoint_kind: Which run checkpoint to use when resolving by run id:
            `best|best_task|best_task_2|best_task_3|last`.
        use_case_split: If true, load case ids from split file and
            override `dataset.case_ids` for inference.
        case_split_subset: Which subset from split file to use:
            `train|val|all`.
        case_split_run_id: Optional run id used to resolve
            `<training.log_dir>/<run_id>/training_case_split.json (fallback: case_split.json)`.
            If not set, falls back to `train_run_id`.
        case_split_path: Optional explicit split-file path.
            If set, it overrides run-id based resolution.
    """

    seed: int = 7  # Random seed for reproducibility
    batch_size: int = 2  # Synthetic inference only: number of synthetic cases per batch
    min_points_per_tooth: int = (
        1200  # Synthetic inference only: minimum raw points per tooth
    )
    max_points_per_tooth: int = (
        3500  # Synthetic inference only: maximum raw points per tooth
    )
    output_space: Literal["normalized", "world"] = (
        "world"  # Inference translation output space
    )
    export_revision_json: bool = (
        False  # Inference export: predicted GT-style revision JSON (`R,b` in world)
    )
    revision_json_subdir: str = (
        "revision_json_pred"  # Output subdir for predicted revision JSON files
    )
    case_json_subdir: str = (
        "case_json"  # Output subdir for per-case prediction/evaluation payload JSON
    )
    export_target_revision_json: bool = (
        False  # With-GT export: also write target revision JSON files
    )
    target_revision_json_subdir: str = (
        "revision_json_target"  # Output subdir for target revision JSON files
    )
    use_train_snapshot: bool = (
        False  # Inference: rebuild model/preprocess/loss sections from train config_snapshot
    )
    train_run_id: Optional[str] = (
        None  # Train run id for resolving snapshot/checkpoint, e.g. 20260319_233813
    )
    config_snapshot_path: Optional[str] = (
        None  # Optional explicit config_snapshot.json path
    )
    checkpoint_path: Optional[str] = (
        None  # Optional explicit checkpoint path from config
    )
    checkpoint_kind: Literal["best", "best_task", "best_task_2", "best_task_3", "last"] = (
        "best"  # Run checkpoint selector when using train_run_id
    )
    use_case_split: bool = (
        False  # Inference: load case ids from split file and override dataset.case_ids
    )
    case_split_subset: Literal["train", "val", "all"] = (
        "all"  # case_split subset selector
    )
    case_split_run_id: Optional[str] = (
        None  # Optional run id for resolving split file under training.log_dir
    )
    case_split_path: Optional[str] = None  # Optional explicit split-file path


@dataclass(frozen=True)
class DatasetConfig:
    """Configuration for real-data loading from parsed Reference folders.

    Notes:
        - One training sample = one case + one selected revision file.
        - `revision_filename` selects which revision is used as target now.
        - If `data_root` is relative, it is resolved from module folder.
        - Data source can be:
          - `raw`: parse `.xyz`/`revision*.json` on-the-fly (legacy behavior)
          - `precomputed`: load already preprocessed tensors from disk.

    Attributes:
        source: Data source mode (`raw|precomputed`).
        use_real_data: Inference switch (`False` synthetic, `True` real data).
        data_root: Root folder with parsed case directories.
        precomputed_root: Root folder with precomputed `.pt` samples.
        enforce_preprocess_hash: Validate precomputed sample hash against expected hash.
        expected_preprocess_hash: Optional explicit expected hash.
            If `None`, hash is derived from current preprocessing config.
        xyz_dir_name: Per-case folder with tooth clouds (`*.xyz`) when
            `xyz_location_mode` includes `subdir`.
        xyz_location_mode: Where to find input tooth clouds:
            `subdir|case_root|auto`.
        revisions_dir_name: Per-case folder with `revision*.json` when
            `revision_location_mode` includes `subdir`.
        revision_location_mode: Where to find revision target JSON:
            `subdir|case_root|auto`.
        revision_filename: Selected revision file for supervised targets.
        tooth_directions_dir_name: Per-case folder for direction JSON when
            `tooth_directions_location_mode` includes `subdir`.
        tooth_directions_location_mode: Where to find direction JSON:
            `subdir|case_root|auto`.
        recursive_case_search: Enable nested case discovery (for variants).
        case_ids: Optional explicit case id list (relative paths).
        max_cases: Optional cap on discovered cases.
        val_fraction: Train/validation split ratio.
        split_seed: Seed for deterministic train/val split.
        batch_size: DataLoader batch size.
        num_workers: Number of DataLoader worker processes.
        pin_memory: Enable DataLoader pinned memory.
        shuffle_train: Shuffle training samples each epoch.
        drop_last_train: Drop last incomplete training batch.
        use_case_hardness_sampler: Enable train-only weighted sampling that
            shows cases with larger target movements more often.
        case_hardness_*: Controls for converting per-case target motion into
            sampler weights.
    """

    source: Literal["raw", "precomputed"] = (
        "raw"  # Dataset source: raw parsing or precomputed tensors
    )
    use_real_data: bool = (
        True  # inference_real.py switch: False=synthetic, True=real dataset
    )
    data_root: str = "../inputs/dataset"  # Root with parsed case folders
    precomputed_root: str = (
        "../inputs/precomputed/pnnext_v15_v4"  # Root with offline precomputed .pt samples
    )
    enforce_preprocess_hash: bool = (
        True  # Validate precomputed hash against expected/current preprocessing hash
    )
    expected_preprocess_hash: Optional[str] = (
        None  # Optional explicit expected precompute hash (None -> auto from cfg)
    )
    xyz_dir_name: str = "xyz_obs"  # Input clouds folder inside each case
    xyz_location_mode: Literal["subdir", "case_root", "auto"] = (
        "subdir"  # Where to discover input xyz: <case>/<xyz_dir_name> | <case>/*.xyz | auto
    )
    revisions_dir_name: str = "revisions"  # Folder with revision*.json transforms
    revision_location_mode: Literal["subdir", "case_root", "auto"] = (
        "subdir"  # Where to discover revision file: <case>/<revisions_dir_name>/<revision_filename> | <case>/<revision_filename> | auto
    )
    revision_filename: str = "revision1.json"  # Target revision used for supervision
    use_tooth_directions: bool = (
        False  # Enable loading per-tooth occlusal/buccal directions from JSON
    )
    tooth_directions_dir_name: str = (
        "revisions"  # Folder with direction JSON when tooth_directions_location_mode includes subdir
    )
    tooth_directions_location_mode: Literal["subdir", "case_root", "auto"] = (
        "subdir"  # Where to discover direction JSON: <case>/<tooth_directions_dir_name>/<tooth_directions_filename> | <case>/<tooth_directions_filename> | auto
    )
    tooth_directions_filename: str = (
        "tooth_directions.json"  # Filename searched in each case revisions folder
    )
    tooth_directions_required: bool = (
        False  # true -> fail if direction JSON is missing/unreadable for a case
    )
    direction_log_mode: Literal["summary", "detailed", "off"] = (
        "summary"  # Direction sanitation logging: summary=end-of-epoch aggregate, detailed=per-case, off=no sanitation logs
    )
    missing_revision_target_policy: Literal["ignore", "identity", "error"] = (
        "identity"  # Missing revision transform policy for input-present teeth: ignore|identity|error
    )
    tooth_direction_tooth_key_aliases: tuple[str, ...] = (
        "tooth_id",
        "tooth",
        "id",
        "toothId",
        "name",
        "label",
    )  # Tooth-id key aliases
    tooth_direction_occlusal_key_aliases: tuple[str, ...] = (
        "occlusal",
        "occlusal_dir",
        "occlusal_direction",
        "occlusalVector",
        "occlusal_vector",
    )  # Occlusal vector key aliases
    tooth_direction_buccal_key_aliases: tuple[str, ...] = (
        "buccal",
        "buccal_dir",
        "buccal_direction",
        "buccalVector",
        "buccal_vector",
    )  # Buccal vector key aliases
    recursive_case_search: bool = (
        True  # True -> also supports nested variants like case/v1
    )
    case_ids: Optional[list[str]] = (
        None  # Optional explicit case list; None = all discovered cases
    )
    max_cases: Optional[int] = None  # Optional hard cap on discovered cases; None = all
    val_fraction: float = 0.2  # Validation split ratio (0 disables val split)
    split_seed: int = 7  # Deterministic train/val split seed
    batch_size: int = 2  # DataLoader batch size for real-data mode
    num_workers: int = 0  # DataLoader worker processes
    pin_memory: bool = True  # Pin host memory for faster CUDA transfers
    shuffle_train: bool = True  # Shuffle training dataset each epoch
    drop_last_train: bool = False  # Drop final incomplete train batch
    use_case_hardness_sampler: bool = (
        False  # Train only: sample high-motion cases more often via WeightedRandomSampler
    )
    case_hardness_shift_p90_mm: float = (
        2.5  # Case shift p90 scale in mm; values near this are considered hard
    )
    case_hardness_angle_p90_deg: float = (
        20.0  # Case rotation-angle p90 scale in degrees
    )
    case_hardness_alpha: float = 0.5  # Strength of hardness -> sampling weight
    case_hardness_weight_min: float = 1.0  # Lower clamp for per-case sampler weights
    case_hardness_weight_max: float = 2.0  # Upper clamp for per-case sampler weights
    use_mirror_augmentation: bool = False
    mirror_probability: float = 0.5
    mirror_algorithm_version: int = 1
    use_target_pose_augmentation: bool = (
        False  # v9 train-only: synthesize constrained initial poses from target pose
    )
    target_aug_probability: float = 0.0  # Per-sample probability for target-pose aug
    target_aug_rot_deg: float = 10.0  # Max random synthetic rotation angle in degrees
    target_aug_trans_sigma_mm: float = 0.3  # Gaussian synthetic translation std in mm
    target_aug_collision_filter: bool = True  # Reject synthetic poses with cheap collisions
    target_aug_collision_center_threshold_mm: float = (
        0.5  # Center-distance threshold for cheap target-aug collision rejection
    )
    target_aug_arch_regularize: bool = True  # Legacy alias for simple shift clamp
    target_aug_max_retries: int = 8  # Rejection-sampling attempts before fallback
    target_aug_max_arch_shift_mm: float = 2.2  # Max synthetic center shift norm in mm
    target_aug_constraint_mode: Literal[
        "simple_center_filter", "arch_gap_only", "arch_gap_collision_light"
    ] = "simple_center_filter"  # v10 online target-aug constraint policy
    target_aug_arch_reference_mode: Literal[
        "target", "input"
    ] = "target"  # Arch polyline source for constrained augmentation
    target_aug_gap_threshold_mm: float = 2.35  # Max allowed adjacent arch gap
    target_aug_max_arch_deviation_mm: float = 2.2  # Max deviation from target arch
    target_aug_arch_fit_mode: Literal["polyline"] = "polyline"  # Arch fit mode
    target_aug_repair_iters: int = 2  # Cheap arch/collision repair iterations
    target_aug_collision_nn_threshold_mm: float = 0.10  # Light point-cloud collision threshold
    target_aug_collision_max_points_per_tooth: int = 128  # Point cap for light collision proxy
    use_locked_teeth_augmentation: bool = (
        False  # v12 train-only: synthesize fixed-anchor teeth
    )
    locked_aug_probability: float = 0.0  # Probability to apply locked-teeth aug
    locked_aug_order: Literal["after_target_aug", "preselect_before_target_aug"] = (
        "after_target_aug"  # Select locks after target aug (old) or preselect fixed anchors before it
    )
    locked_aug_max_teeth: int = 3  # Max locked teeth per augmented sample
    locked_aug_count_mode: Literal["max_teeth", "categorical"] = (
        "max_teeth"  # max_teeth keeps v12_n1 behavior; categorical samples 1..max
    )
    locked_aug_count_probs: tuple[float, ...] = (
        0.50,
        0.30,
        0.20,
    )
    locked_aug_bridge_probability: float = 0.20  # Prefer contiguous same-jaw span
    locked_aug_bridge_count_probs: tuple[float, ...] = (
        0.0,
        0.60,
        0.40,
    )
    locked_aug_sampling_mode: Literal["uniform", "anatomical_weighted"] = (
        "uniform"  # uniform|anatomical_weighted posterior-biased sampling
    )
    locked_aug_jaw_sampling_mode: Literal[
        "any", "balanced", "upper_only", "lower_only"
    ] = "any"
    locked_aug_upper_probability: float = 0.50
    locked_aug_anterior_sampling_weight: float = 0.25
    locked_aug_premolar_sampling_weight: float = 1.25
    locked_aug_molar_sampling_weight: float = 2.0
    locked_aug_motion_filter: Literal[
        "low_motion",
        "medium_motion",
        "unrestricted",
        "mixed_low_medium",
        "mixed_low_medium_strong",
    ] = "medium_motion"  # Candidate filter based on current target motion
    locked_aug_low_motion_probability: float = 0.50
    locked_aug_medium_motion_probability: float = 0.33
    locked_aug_mixed_medium_excludes_low: bool = True
    locked_aug_mixed_fallback_to_medium: bool = True
    locked_aug_low_motion_shift_mm: float = 0.2
    locked_aug_low_motion_rot_deg: float = 2.0
    locked_aug_medium_motion_shift_mm: float = 2.0
    locked_aug_medium_motion_rot_deg: float = 15.0
    locked_aug_strong_motion_shift_mm: float = 1.0
    locked_aug_strong_motion_rot_deg: float = 10.0
    locked_aug_collision_filter: bool = False
    locked_aug_anterior_ids_upper: tuple[int, ...] = (7, 8, 9, 10, 11, 12)
    locked_aug_anterior_ids_lower: tuple[int, ...] = (23, 24, 25, 26, 27, 28)
    locked_aug_premolar_ids_upper: tuple[int, ...] = (5, 6, 13, 14)
    locked_aug_premolar_ids_lower: tuple[int, ...] = (21, 22, 29, 30)
    locked_aug_molar_ids_upper: tuple[int, ...] = (1, 2, 3, 4, 15, 16)
    locked_aug_molar_ids_lower: tuple[int, ...] = (17, 18, 19, 20, 31, 32)


@dataclass(frozen=True)
class TrainingConfig:
    """Training-loop configuration shared by `train.py`.

    Notes:
        - `device` can be "cpu", "cuda", "cuda:0", etc.
        - `use_amp` is active only on CUDA devices.
        - Set `grad_clip_norm` to `null` in YAML to disable clipping.
        - Pointwise loss warmup is controlled by:
          `pointwise_warmup_start`, `pointwise_warmup_epochs`,
          and `pointwise_target_weight`.
        - Bite-tight loss warmup is controlled by:
          `bite_tight_warmup_start`, `bite_tight_warmup_epochs`,
          and `bite_tight_target_weight`.

    Attributes:
        epochs: Number of training epochs.
        optimizer_name: Optimizer type (`adamw|adam|sgd`) when auto-created.
        learning_rate: Optimizer learning rate.
        weight_decay: Optimizer weight decay.
        optimizer_momentum: SGD momentum value.
        optimizer_nesterov: Enable Nesterov momentum for SGD.
        grad_clip_norm: Optional gradient max-norm (None disables clipping).
        scheduler_name: Learning-rate scheduler mode (`none|plateau|cosine|step`).
        scheduler_patience: Plateau scheduler patience in validation checks.
        scheduler_factor: Plateau scheduler multiplicative LR decay factor.
        scheduler_min_lr: Minimum LR floor for scheduler decays.
        scheduler_t_max: Cosine scheduler cycle length in epochs.
            If None, defaults to `epochs`.
        scheduler_step_size: Step scheduler period in epochs.
        scheduler_gamma: Step scheduler multiplicative LR decay factor.
        device: Runtime torch device string.
        use_amp: Enable mixed precision on CUDA.
        log_every_n_steps: Train-step console log period.
        validate_every_n_epochs: Validation frequency.
        checkpoint_dir: Checkpoint directory.
        save_best: Save checkpoint with best validation loss.
        save_last: Save latest checkpoint each epoch.
        log_dir: Run-log root directory.
        run_name: Optional fixed run id (timestamp if None).
        early_stopping_enabled: Enable early stopping by validation total loss.
        early_stopping_patience: Number of consecutive validation checks without
            improvement in `val_loss_total` before training stops early.
        pointwise_warmup_start: First epoch where pointwise weight may be non-zero.
        pointwise_warmup_epochs: Linear warmup length for pointwise weight.
        pointwise_target_weight: Final pointwise weight (`None` disables pointwise loss).
            Used only when `loss.use_pointwise=true`.
        bite_tight_warmup_start: First epoch where bite-tight weight may be non-zero.
        bite_tight_warmup_epochs: Linear warmup length for bite-tight weight.
        bite_tight_target_weight: Final bite-tight weight (`None` disables bite-tight loss).
            Used only when `loss.use_bite_tight=true`.
        save_best_task: Save additional checkpoint selected by validation task score.
        save_best_task_2: Save additional checkpoint selected by cross-jaw-aware task score.
        task_score_weights: Weighted terms used by validation task score.
        task_score_normalizers: Denominators for validation task score terms.
        task_score_2_weights: Weighted terms used by validation task_score_2.
        task_score_2_normalizers: Denominators for validation task_score_2 terms.
        task_score_2_cross_jaw_target_min_dist_p10_mm: Minimum desired p10 of
            case-level cross-jaw global minimum distances for one-sided penalty.
        task_score_2_cross_jaw_collision_threshold_mm: Threshold used to log
            validation inter-arch collision rate.
        task_score_2_cross_jaw_max_points_per_tooth: Point cap for train-time
            validation cross-jaw metrics.
        task_score_identity_shift_mm_threshold: Non-identity target-shift threshold (mm).
        task_score_identity_rot_deg_threshold: Non-identity target-rotation threshold (deg).
        use_case_split: If true, load train/val case ids from external split file.
        case_split_path: Path to external split file (`training_case_split.json` or legacy `case_split.json`).
        case_split_strict: If true, fail when split file contains case ids that are not present in dataset.
        use_aug_jitter: Enable train-only point jitter augmentation.
        aug_jitter_sigma: Std of Gaussian jitter in normalized coordinates.
        aug_jitter_clip: Per-coordinate clamp value for jitter noise.
        aug_jitter_p_apply: Probability to apply jitter per sample in batch.
        use_center_jitter: Enable train-only center jitter augmentation.
        center_jitter_sigma_mm: Std of Gaussian center jitter in world-space mm.
        center_jitter_clip_mm: Per-coordinate clamp for center jitter in mm.
        center_jitter_p_apply: Probability to apply center jitter per sample.
        center_jitter_exclude_locked: Leave locked centers and target deltas unchanged.
    """

    epochs: int = 20  # Number of training epochs
    optimizer_name: Literal["adamw", "adam", "sgd"] = (
        "adamw"  # Optimizer used when fit() creates optimizer
    )
    learning_rate: float = 1.0e-4  # Optimizer learning rate
    weight_decay: float = 1.0e-4  # Optimizer weight decay
    optimizer_momentum: float = 0.9  # SGD momentum (ignored by Adam/AdamW)
    optimizer_nesterov: bool = False  # Use Nesterov momentum for SGD
    grad_clip_norm: Optional[float] = (
        None  # Gradient clipping max-norm; None = disabled
    )
    scheduler_name: Literal["none", "plateau", "cosine", "step"] = (
        "none"  # LR scheduler mode: none|plateau|cosine|step
    )
    scheduler_patience: int = (
        5  # Plateau scheduler: validation checks without improvement before decay
    )
    scheduler_factor: float = (
        0.5  # Plateau scheduler: multiplicative decay factor in (0, 1)
    )
    scheduler_min_lr: float = 1.0e-6  # Scheduler LR floor (>= 0)
    scheduler_t_max: Optional[int] = (
        None  # Cosine scheduler cycle length in epochs; None -> use training.epochs
    )
    scheduler_step_size: int = 10  # Step scheduler period in epochs (> 0)
    scheduler_gamma: float = 0.5  # Step scheduler multiplicative factor in (0, 1)
    device: str = "cuda"  # Training device: cpu|cuda|cuda:0
    use_amp: bool = False  # Enable mixed precision on CUDA
    log_every_n_steps: int = 20  # Console logging period for train steps
    validate_every_n_epochs: int = 1  # Validation frequency in epochs
    checkpoint_dir: str = (
        "checkpoints"  # Checkpoint folder (relative to module root if not absolute)
    )
    save_best: bool = True  # Save best checkpoint by validation loss
    save_last: bool = True  # Save latest checkpoint each epoch
    log_dir: str = "train_logs"  # Log root (relative to module root if not absolute)
    run_name: Optional[str] = (
        None  # Optional fixed run folder name; None = auto timestamp
    )
    resume_from_checkpoint: Optional[str] = None
    resume_source_run_dir: Optional[str] = None  # Required for legacy checkpoints
    warm_start_from_checkpoint: Optional[str] = None  # Load only model weights into a new run
    early_stopping_enabled: bool = False  # Enable early stopping by val_loss_total
    early_stopping_patience: int = (
        10  # Validation checks without improvement before early stop
    )
    pointwise_warmup_start: int = 1  # First epoch where pointwise loss can be non-zero
    pointwise_warmup_epochs: int = 0  # Linear ramp length in epochs; 0 = no ramp
    pointwise_target_weight: Optional[float] = (
        None  # Final pointwise weight; None disables pointwise loss
    )
    bite_tight_warmup_start: int = 4  # First epoch where bite-tight loss can become non-zero
    bite_tight_warmup_epochs: int = 6  # Linear warmup length for bite-tight weight
    bite_tight_target_weight: Optional[float] = (
        None  # Final bite-tight weight; None disables bite-tight branch
    )
    locked_neighbor_collision_warmup_start: int = (
        5  # First epoch where locked-neighbor collision can become non-zero
    )
    locked_neighbor_collision_warmup_epochs: int = (
        15  # Linear warmup length for locked-neighbor collision weight
    )
    intra_arch_contact_warmup_start: int = (
        5  # First epoch where intra-arch contact can become non-zero
    )
    intra_arch_contact_warmup_epochs: int = (
        15  # Linear warmup length for intra-arch contact weight
    )
    save_best_task: bool = (
        True  # Save extra best_task.pt checkpoint by validation task_score
    )
    save_best_task_2: bool = (
        True  # Save extra best_task_2.pt checkpoint by validation task_score_2
    )
    save_best_task_3: bool = (
        False  # v10: save extra best_task_3.pt with occlusal/paper-geometry-aware selector
    )
    task_score_weights: Dict[str, float] = field(
        default_factory=lambda: {
            "rot_mean": 0.30,
            "center_mean": 0.30,
            "rot_p90": 0.20,
            "center_p90": 0.20,
        }
    )  # Task score weights by term
    task_score_normalizers: Dict[str, float] = field(
        default_factory=lambda: {
            "rot_mean_deg": 5.0,
            "center_mean_mm": 1.0,
            "rot_p90_deg": 10.0,
            "center_p90_mm": 2.0,
        }
    )  # Task score normalizers by term
    task_score_2_weights: Dict[str, float] = field(
        default_factory=lambda: {
            "rot_mean": 0.25,
            "center_mean": 0.25,
            "rot_p90": 0.20,
            "center_p90": 0.20,
            "cross_jaw_min_dist_p10": 0.10,
            "collision_rate": 0.00,
        }
    )  # Cross-jaw-aware task_score_2 weights by term
    task_score_2_normalizers: Dict[str, float] = field(
        default_factory=lambda: {
            "rot_mean_deg": 5.0,
            "center_mean_mm": 1.0,
            "rot_p90_deg": 10.0,
            "center_p90_mm": 2.0,
            "cross_jaw_min_dist_p10_mm": 0.20,
            "collision_rate": 0.30,
        }
    )  # Cross-jaw-aware task_score_2 normalizers by term
    task_score_3_weights: Dict[str, float] = field(
        default_factory=lambda: {
            "rot_mean": 0.22,
            "center_mean": 0.22,
            "rot_p90": 0.16,
            "center_p90": 0.16,
            "cross_jaw_min_dist_p10": 0.08,
            "collision_rate": 0.04,
            "occlusal_overlap_diff": 0.04,
            "occlusal_uniformity_diff": 0.04,
            "paper_l_uni_metric": 0.04,
        }
    )  # v10 occlusal/paper-geometry-aware task_score_3 weights
    task_score_3_normalizers: Dict[str, float] = field(
        default_factory=lambda: {
            "rot_mean_deg": 5.0,
            "center_mean_mm": 1.0,
            "rot_p90_deg": 10.0,
            "center_p90_mm": 2.0,
            "cross_jaw_min_dist_p10_mm": 0.20,
            "collision_rate": 0.30,
            "occlusal_overlap_diff": 0.25,
            "occlusal_uniformity_diff_mm": 0.50,
            "paper_l_uni_metric": 1.0,
        }
    )  # v10 task_score_3 normalizers by term
    task_score_2_cross_jaw_target_min_dist_p10_mm: float = (
        0.20  # Desired lower-tail cross-jaw minimum distance in mm
    )
    task_score_2_cross_jaw_collision_threshold_mm: float = (
        0.10  # Validation collision-rate threshold in mm
    )
    task_score_2_cross_jaw_max_points_per_tooth: int = (
        128  # Point cap for train-time cross-jaw validation metrics
    )
    task_score_identity_shift_mm_threshold: float = (
        0.5  # Non-identity threshold: target shift >= this mm
    )
    task_score_identity_rot_deg_threshold: float = (
        3.0  # Non-identity threshold: target rot-from-identity >= this deg
    )
    use_case_split: bool = (
        False  # true -> use external train/val split file from training.case_split_path
    )
    case_split_path: Optional[str] = (
        None  # External split file path (`training_case_split.json` or legacy `case_split.json`)
    )
    case_split_strict: bool = (
        True  # true -> unknown case ids in external split raise error; false -> skip with warning
    )
    use_aug_jitter: bool = (
        False  # Train-only augmentation: add jitter to sampled centered points
    )
    aug_jitter_sigma: float = 0.0025  # Train jitter std in normalized coordinates
    aug_jitter_clip: float = (
        0.06  # Train jitter per-coordinate clamp in normalized coordinates
    )
    aug_jitter_p_apply: float = 0.8  # Train jitter probability per sample
    use_center_jitter: bool = (
        False  # Train-only augmentation: add jitter to centers (mm-first)
    )
    center_jitter_sigma_mm: float = 0.25  # Center jitter std in world-space mm
    center_jitter_clip_mm: float = 0.75  # Center jitter per-coordinate clamp in mm
    center_jitter_p_apply: float = 0.5  # Center jitter probability per sample
    center_jitter_exclude_locked: bool = False  # Preserve fixed anchors; false keeps legacy behavior

    def __post_init__(self) -> None:
        """Validate and normalize scheduler settings."""
        if self.warm_start_from_checkpoint:
            if self.resume_from_checkpoint:
                raise ValueError("Warm start and resume are mutually exclusive")
            if not self.run_name:
                raise ValueError("Warm start requires an explicit training.run_name")
        if self.resume_from_checkpoint and not self.save_last:
            raise ValueError("Resume requires training.save_last=true")
        scheduler_name = str(self.scheduler_name).strip().lower()
        allowed_scheduler_names = {"none", "plateau", "cosine", "step"}
        if scheduler_name not in allowed_scheduler_names:
            raise ValueError(
                "training.scheduler_name must be one of "
                f"{sorted(allowed_scheduler_names)}, got {self.scheduler_name}"
            )
        object.__setattr__(self, "scheduler_name", scheduler_name)

        patience = int(self.scheduler_patience)
        if patience < 0:
            raise ValueError(
                f"training.scheduler_patience must be >= 0, got {patience}"
            )
        object.__setattr__(self, "scheduler_patience", patience)

        factor = float(self.scheduler_factor)
        if not (0.0 < factor < 1.0):
            raise ValueError(
                f"training.scheduler_factor must be in (0, 1), got {factor}"
            )
        object.__setattr__(self, "scheduler_factor", factor)

        min_lr = float(self.scheduler_min_lr)
        if min_lr < 0.0:
            raise ValueError(f"training.scheduler_min_lr must be >= 0, got {min_lr}")
        object.__setattr__(self, "scheduler_min_lr", min_lr)

        step_size = int(self.scheduler_step_size)
        if step_size <= 0:
            raise ValueError(
                f"training.scheduler_step_size must be > 0, got {step_size}"
            )
        object.__setattr__(self, "scheduler_step_size", step_size)

        gamma = float(self.scheduler_gamma)
        if not (0.0 < gamma < 1.0):
            raise ValueError(f"training.scheduler_gamma must be in (0, 1), got {gamma}")
        object.__setattr__(self, "scheduler_gamma", gamma)

        if self.scheduler_t_max is not None:
            t_max = int(self.scheduler_t_max)
            if t_max <= 0:
                raise ValueError(
                    f"training.scheduler_t_max must be > 0 when provided, got {t_max}"
                )
            object.__setattr__(self, "scheduler_t_max", t_max)

        if int(self.pointwise_warmup_start) < 1:
            raise ValueError(
                f"training.pointwise_warmup_start must be >= 1, got {self.pointwise_warmup_start}"
            )
        if int(self.pointwise_warmup_epochs) < 0:
            raise ValueError(
                f"training.pointwise_warmup_epochs must be >= 0, got {self.pointwise_warmup_epochs}"
            )
        if int(self.bite_tight_warmup_start) < 1:
            raise ValueError(
                "training.bite_tight_warmup_start must be >= 1, "
                f"got {self.bite_tight_warmup_start}"
            )
        if int(self.bite_tight_warmup_epochs) < 0:
            raise ValueError(
                "training.bite_tight_warmup_epochs must be >= 0, "
                f"got {self.bite_tight_warmup_epochs}"
            )
        if int(self.locked_neighbor_collision_warmup_start) < 1:
            raise ValueError(
                "training.locked_neighbor_collision_warmup_start must be >= 1, "
                f"got {self.locked_neighbor_collision_warmup_start}"
            )
        if int(self.locked_neighbor_collision_warmup_epochs) < 0:
            raise ValueError(
                "training.locked_neighbor_collision_warmup_epochs must be >= 0, "
                f"got {self.locked_neighbor_collision_warmup_epochs}"
            )
        if int(self.intra_arch_contact_warmup_start) < 1:
            raise ValueError(
                "training.intra_arch_contact_warmup_start must be >= 1, "
                f"got {self.intra_arch_contact_warmup_start}"
            )
        if int(self.intra_arch_contact_warmup_epochs) < 0:
            raise ValueError(
                "training.intra_arch_contact_warmup_epochs must be >= 0, "
                f"got {self.intra_arch_contact_warmup_epochs}"
            )
        shift_thr = float(self.task_score_identity_shift_mm_threshold)
        if shift_thr < 0.0:
            raise ValueError(
                "training.task_score_identity_shift_mm_threshold must be >= 0, "
                f"got {self.task_score_identity_shift_mm_threshold}"
            )
        object.__setattr__(self, "task_score_identity_shift_mm_threshold", shift_thr)

        rot_thr = float(self.task_score_identity_rot_deg_threshold)
        if rot_thr < 0.0:
            raise ValueError(
                "training.task_score_identity_rot_deg_threshold must be >= 0, "
                f"got {self.task_score_identity_rot_deg_threshold}"
            )
        object.__setattr__(self, "task_score_identity_rot_deg_threshold", rot_thr)

        required_weight_keys = ("rot_mean", "center_mean", "rot_p90", "center_p90")
        required_norm_keys = (
            "rot_mean_deg",
            "center_mean_mm",
            "rot_p90_deg",
            "center_p90_mm",
        )

        raw_weights = dict(self.task_score_weights or {})
        weight_keys = set(raw_weights.keys())
        if weight_keys != set(required_weight_keys):
            raise ValueError(
                "training.task_score_weights must contain exactly keys "
                f"{list(required_weight_keys)}, got {sorted(weight_keys)}"
            )
        weights: Dict[str, float] = {}
        for key in required_weight_keys:
            val = float(raw_weights[key])
            if val < 0.0:
                raise ValueError(
                    f"training.task_score_weights.{key} must be >= 0, got {val}"
                )
            weights[key] = val
        if sum(weights.values()) <= 0.0:
            raise ValueError(
                "training.task_score_weights sum must be > 0. "
                f"Got {weights}."
            )
        object.__setattr__(self, "task_score_weights", weights)

        raw_norms = dict(self.task_score_normalizers or {})
        norm_keys = set(raw_norms.keys())
        if norm_keys != set(required_norm_keys):
            raise ValueError(
                "training.task_score_normalizers must contain exactly keys "
                f"{list(required_norm_keys)}, got {sorted(norm_keys)}"
            )
        norms: Dict[str, float] = {}
        for key in required_norm_keys:
            val = float(raw_norms[key])
            if val <= 0.0:
                raise ValueError(
                    f"training.task_score_normalizers.{key} must be > 0, got {val}"
                )
            norms[key] = val
        object.__setattr__(self, "task_score_normalizers", norms)

        required_weight_2_keys = (
            "rot_mean",
            "center_mean",
            "rot_p90",
            "center_p90",
            "cross_jaw_min_dist_p10",
            "collision_rate",
        )
        required_norm_2_keys = (
            "rot_mean_deg",
            "center_mean_mm",
            "rot_p90_deg",
            "center_p90_mm",
            "cross_jaw_min_dist_p10_mm",
            "collision_rate",
        )
        raw_weights_2 = dict(self.task_score_2_weights or {})
        weight_2_keys = set(raw_weights_2.keys())
        if weight_2_keys != set(required_weight_2_keys):
            raise ValueError(
                "training.task_score_2_weights must contain exactly keys "
                f"{list(required_weight_2_keys)}, got {sorted(weight_2_keys)}"
            )
        weights_2: Dict[str, float] = {}
        for key in required_weight_2_keys:
            val = float(raw_weights_2[key])
            if val < 0.0:
                raise ValueError(
                    f"training.task_score_2_weights.{key} must be >= 0, got {val}"
                )
            weights_2[key] = val
        if sum(weights_2.values()) <= 0.0:
            raise ValueError(
                "training.task_score_2_weights sum must be > 0. "
                f"Got {weights_2}."
            )
        object.__setattr__(self, "task_score_2_weights", weights_2)

        raw_norms_2 = dict(self.task_score_2_normalizers or {})
        norm_2_keys = set(raw_norms_2.keys())
        if norm_2_keys != set(required_norm_2_keys):
            raise ValueError(
                "training.task_score_2_normalizers must contain exactly keys "
                f"{list(required_norm_2_keys)}, got {sorted(norm_2_keys)}"
            )
        norms_2: Dict[str, float] = {}
        for key in required_norm_2_keys:
            val = float(raw_norms_2[key])
            if val <= 0.0:
                raise ValueError(
                    f"training.task_score_2_normalizers.{key} must be > 0, got {val}"
                )
            norms_2[key] = val
        object.__setattr__(self, "task_score_2_normalizers", norms_2)

        required_weight_3_keys = (
            "rot_mean",
            "center_mean",
            "rot_p90",
            "center_p90",
            "cross_jaw_min_dist_p10",
            "collision_rate",
            "occlusal_overlap_diff",
            "occlusal_uniformity_diff",
            "paper_l_uni_metric",
        )
        required_norm_3_keys = (
            "rot_mean_deg",
            "center_mean_mm",
            "rot_p90_deg",
            "center_p90_mm",
            "cross_jaw_min_dist_p10_mm",
            "collision_rate",
            "occlusal_overlap_diff",
            "occlusal_uniformity_diff_mm",
            "paper_l_uni_metric",
        )
        raw_weights_3 = dict(self.task_score_3_weights or {})
        weight_3_keys = set(raw_weights_3.keys())
        if weight_3_keys != set(required_weight_3_keys):
            raise ValueError(
                "training.task_score_3_weights must contain exactly keys "
                f"{list(required_weight_3_keys)}, got {sorted(weight_3_keys)}"
            )
        weights_3: Dict[str, float] = {}
        for key in required_weight_3_keys:
            val = float(raw_weights_3[key])
            if val < 0.0:
                raise ValueError(
                    f"training.task_score_3_weights.{key} must be >= 0, got {val}"
                )
            weights_3[key] = val
        if sum(weights_3.values()) <= 0.0:
            raise ValueError(
                "training.task_score_3_weights sum must be > 0. "
                f"Got {weights_3}."
            )
        object.__setattr__(self, "task_score_3_weights", weights_3)

        raw_norms_3 = dict(self.task_score_3_normalizers or {})
        norm_3_keys = set(raw_norms_3.keys())
        if norm_3_keys != set(required_norm_3_keys):
            raise ValueError(
                "training.task_score_3_normalizers must contain exactly keys "
                f"{list(required_norm_3_keys)}, got {sorted(norm_3_keys)}"
            )
        norms_3: Dict[str, float] = {}
        for key in required_norm_3_keys:
            val = float(raw_norms_3[key])
            if val <= 0.0:
                raise ValueError(
                    f"training.task_score_3_normalizers.{key} must be > 0, got {val}"
                )
            norms_3[key] = val
        object.__setattr__(self, "task_score_3_normalizers", norms_3)

        target_p10 = float(self.task_score_2_cross_jaw_target_min_dist_p10_mm)
        if target_p10 < 0.0:
            raise ValueError(
                "training.task_score_2_cross_jaw_target_min_dist_p10_mm must be >= 0, "
                f"got {self.task_score_2_cross_jaw_target_min_dist_p10_mm}"
            )
        object.__setattr__(
            self, "task_score_2_cross_jaw_target_min_dist_p10_mm", target_p10
        )

        collision_thr = float(self.task_score_2_cross_jaw_collision_threshold_mm)
        if collision_thr < 0.0:
            raise ValueError(
                "training.task_score_2_cross_jaw_collision_threshold_mm must be >= 0, "
                f"got {self.task_score_2_cross_jaw_collision_threshold_mm}"
            )
        object.__setattr__(
            self, "task_score_2_cross_jaw_collision_threshold_mm", collision_thr
        )

        max_points = int(self.task_score_2_cross_jaw_max_points_per_tooth)
        if max_points <= 0:
            raise ValueError(
                "training.task_score_2_cross_jaw_max_points_per_tooth must be > 0, "
                f"got {self.task_score_2_cross_jaw_max_points_per_tooth}"
            )
        object.__setattr__(
            self, "task_score_2_cross_jaw_max_points_per_tooth", max_points
        )


@dataclass(frozen=True)
class PrecomputeConfig:
    """
    Offline preprocessing/export settings.

    This section controls `precompute_dataset.py`, which converts raw Reference
    cases into cached tensor samples for faster training/inference.

    Attributes:
        output_root: Target directory where precomputed samples are written.
        overwrite: Whether to overwrite existing `.pt` sample files.
        write_index: Whether to write/update `index.json` in `output_root`.
        file_ext: Output sample extension (currently only `pt` is supported).
        save_targets: Save target tensors (`target_q`, `target_t`, masks) in samples.
            Keep `True` for supervised training/inference-with-GT.
    """

    output_root: str = "../inputs/precomputed/pnnext_v15_v4"  # Output root for precomputed samples
    overwrite: bool = False  # Overwrite existing sample files
    write_index: bool = True  # Save index.json with case/revision/path metadata
    file_ext: Literal["pt"] = "pt"  # Serialized sample format
    save_targets: bool = True  # Save supervision tensors in precomputed sample


@dataclass(frozen=True)
class ModuleConfig:
    """
    Top-level container for all config sections.

    Attributes:
        preprocessing: Preprocessing section.
        model: Model architecture section.
        loss: Loss/metric section.
        runtime: Misc runtime section.
        dataset: Dataset/DataLoader section.
        training: Training-loop section.
        precompute: Offline preprocessing/export section.
    """

    preprocessing: PreprocessingConfig = PreprocessingConfig()
    model: ModelConfig = ModelConfig()
    loss: LossConfig = LossConfig()
    runtime: RuntimeConfig = RuntimeConfig()
    dataset: DatasetConfig = DatasetConfig()
    training: TrainingConfig = TrainingConfig()
    precompute: PrecomputeConfig = PrecomputeConfig()

    @staticmethod
    def from_yaml(path: str | Path) -> "ModuleConfig":
        """
        Load module configuration from a YAML file.

        Args:
            path: Path to YAML config with optional sections:
                `preprocessing`, `model`, `loss`, `runtime`, `dataset`, `training`,
                `precompute`.

        Returns:
            Parsed `ModuleConfig` object. Missing keys are filled with defaults.

        Raises:
            ValueError: If YAML root is not a mapping/dictionary.
        """
        path = Path(path)
        return ModuleConfig.from_mapping(
            yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        )

    @staticmethod
    def from_mapping(data: dict) -> "ModuleConfig":
        """Validate an in-memory config, including composed sweep overrides."""
        if not isinstance(data, dict):
            raise ValueError(f"Config root must be a mapping, got: {type(data)}")

        preprocessing_data = dict(data.get("preprocessing", {}) or {})
        # YAML 1.1 quirk: unquoted "off"/"on" can be parsed as booleans.
        # Normalize this for direction_orthonorm_mode to avoid surprising errors.
        if isinstance(preprocessing_data.get("direction_orthonorm_mode"), bool):
            preprocessing_data["direction_orthonorm_mode"] = (
                "repair"
                if bool(preprocessing_data["direction_orthonorm_mode"])
                else "off"
            )
        preprocessing = PreprocessingConfig(**preprocessing_data)
        if str(preprocessing.direction_orthonorm_mode).strip().lower() not in {
            "off",
            "check",
            "repair",
        }:
            raise ValueError(
                "preprocessing.direction_orthonorm_mode must be one of off|check|repair, "
                f"got {preprocessing.direction_orthonorm_mode}. "
                'If you mean off in YAML, prefer quoting it: "off".'
            )
        if str(preprocessing.direction_on_fail).strip().lower() not in {
            "zero",
            "error",
        }:
            raise ValueError(
                "preprocessing.direction_on_fail must be one of zero|error, "
                f"got {preprocessing.direction_on_fail}"
            )
        if str(preprocessing.direction_anisotropic_policy).strip().lower() not in {
            "forbid",
            "transform",
        }:
            raise ValueError(
                "preprocessing.direction_anisotropic_policy must be one of forbid|transform, "
                f"got {preprocessing.direction_anisotropic_policy}"
            )
        if float(preprocessing.direction_eps_norm) <= 0.0:
            raise ValueError(
                f"preprocessing.direction_eps_norm must be > 0, got {preprocessing.direction_eps_norm}"
            )
        if float(preprocessing.direction_eps_orth) <= 0.0:
            raise ValueError(
                f"preprocessing.direction_eps_orth must be > 0, got {preprocessing.direction_eps_orth}"
            )
        model_data = dict(data.get("model", {}) or {})
        removed_model_fields = [
            k
            for k in (
                "use_relative_position_bias",
                "max_relative_distance",
                "encoder_grouping_method",
                "encoder_knn_k_sa1",
                "encoder_knn_k_sa2",
                "encoder_ball_radius_sa1",
                "encoder_ball_radius_sa2",
                "encoder_ball_nsample_sa1",
                "encoder_ball_nsample_sa2",
            )
            if k in model_data
        ]
        if removed_model_fields:
            removed_list = ", ".join(sorted(removed_model_fields))
            raise ValueError(
                "Config contains removed model fields for pnnext_v15_v4: "
                f"{removed_list}. Remove them from YAML."
            )
        for dims_key in ("pointnext_stage_dims", "pointnext_blocks_per_stage"):
            if (
                dims_key in model_data
                and model_data[dims_key] is not None
                and not isinstance(model_data[dims_key], tuple)
            ):
                model_data[dims_key] = tuple(model_data[dims_key])
        for dims_key in ("rot_head_hidden_dims", "trans_head_hidden_dims"):
            if (
                dims_key in model_data
                and model_data[dims_key] is not None
                and not isinstance(model_data[dims_key], tuple)
            ):
                model_data[dims_key] = tuple(model_data[dims_key])
        if (
            "decoder_block_schedule" in model_data
            and model_data["decoder_block_schedule"] is not None
            and not isinstance(model_data["decoder_block_schedule"], tuple)
        ):
            model_data["decoder_block_schedule"] = tuple(
                model_data["decoder_block_schedule"]
            )
        if (
            "trans_head_zero_init" in model_data
            and model_data["trans_head_zero_init"] is not None
        ):
            legacy_mode = (
                "zero" if bool(model_data["trans_head_zero_init"]) else "default"
            )
            if "trans_head_output_init" in model_data:
                explicit_mode = (
                    str(model_data["trans_head_output_init"]).strip().lower()
                )
                if explicit_mode != legacy_mode:
                    raise ValueError(
                        "Conflicting model fields in YAML: "
                        f"trans_head_output_init={model_data['trans_head_output_init']} "
                        f"and trans_head_zero_init={model_data['trans_head_zero_init']}. "
                        "Use one setting or keep them consistent."
                    )
            else:
                model_data["trans_head_output_init"] = legacy_mode
        model = ModelConfig(**model_data)
        loss_data = dict(data.get("loss", {}) or {})
        deprecated_loss_fields = [
            k
            for k in (
                "use_anterior_axis_alignment",
                "w_anterior_axis_alignment",
                "anterior_tooth_ids_upper",
                "anterior_tooth_ids_lower",
            )
            if k in loss_data
        ]
        if deprecated_loss_fields:
            deprecated_list = ", ".join(sorted(deprecated_loss_fields))
            raise ValueError(
                "Config contains deprecated v9 anterior-axis loss fields for pnnext_v15_v4: "
                f"{deprecated_list}. Use loss.use_paper_l_uni and paper_l_ant_* settings instead."
            )
        legacy_w_pointwise = None
        if "w_pointwise" in loss_data:
            # Backward-compat for older YAML/snapshots.
            legacy_w_pointwise = float(loss_data.pop("w_pointwise"))
            if "use_pointwise" not in loss_data:
                loss_data["use_pointwise"] = bool(legacy_w_pointwise > 0.0)
        loss = LossConfig(**loss_data)
        runtime = RuntimeConfig(**data.get("runtime", {}))
        dataset_data = dict(data.get("dataset", {}) or {})
        for alias_key in (
            "tooth_direction_tooth_key_aliases",
            "tooth_direction_occlusal_key_aliases",
            "tooth_direction_buccal_key_aliases",
        ):
            if (
                alias_key in dataset_data
                and dataset_data[alias_key] is not None
                and not isinstance(dataset_data[alias_key], tuple)
            ):
                dataset_data[alias_key] = tuple(dataset_data[alias_key])
        dataset = DatasetConfig(**dataset_data)
        allowed_location_modes = {"subdir", "case_root", "auto"}
        xyz_mode = str(dataset.xyz_location_mode).strip().lower()
        rev_mode = str(dataset.revision_location_mode).strip().lower()
        dir_mode = str(dataset.tooth_directions_location_mode).strip().lower()
        if xyz_mode not in allowed_location_modes:
            raise ValueError(
                f"dataset.xyz_location_mode must be one of {sorted(allowed_location_modes)}, got {dataset.xyz_location_mode}"
            )
        if rev_mode not in allowed_location_modes:
            raise ValueError(
                f"dataset.revision_location_mode must be one of {sorted(allowed_location_modes)}, got {dataset.revision_location_mode}"
            )
        if dir_mode not in allowed_location_modes:
            raise ValueError(
                "dataset.tooth_directions_location_mode must be one of "
                f"{sorted(allowed_location_modes)}, got {dataset.tooth_directions_location_mode}"
            )
        missing_revision_policy = (
            str(dataset.missing_revision_target_policy).strip().lower()
        )
        if missing_revision_policy not in {"ignore", "identity", "error"}:
            raise ValueError(
                "dataset.missing_revision_target_policy must be one of "
                "ignore|identity|error, "
                f"got {dataset.missing_revision_target_policy}"
            )
        if (
            xyz_mode in {"subdir", "auto"}
            and not str(dataset.xyz_dir_name or "").strip()
        ):
            raise ValueError(
                "dataset.xyz_location_mode includes subdir but dataset.xyz_dir_name is empty"
            )
        if (
            rev_mode in {"subdir", "auto"}
            and not str(dataset.revisions_dir_name or "").strip()
        ):
            raise ValueError(
                "dataset.revision_location_mode includes subdir but dataset.revisions_dir_name is empty"
            )
        if (
            dir_mode in {"subdir", "auto"}
            and not str(dataset.tooth_directions_dir_name or "").strip()
        ):
            raise ValueError(
                "dataset.tooth_directions_location_mode includes subdir but "
                "dataset.tooth_directions_dir_name is empty"
            )
        if (
            bool(dataset.use_tooth_directions)
            and not str(dataset.tooth_directions_filename or "").strip()
        ):
            raise ValueError(
                "dataset.use_tooth_directions=true requires non-empty dataset.tooth_directions_filename"
            )
        if str(dataset.direction_log_mode).strip().lower() not in {
            "summary",
            "detailed",
            "off",
        }:
            raise ValueError(
                "dataset.direction_log_mode must be one of summary|detailed|off"
            )
        if bool(dataset.use_tooth_directions):
            if len(tuple(dataset.tooth_direction_tooth_key_aliases)) == 0:
                raise ValueError(
                    "dataset.tooth_direction_tooth_key_aliases must be non-empty when directions are enabled."
                )
            if len(tuple(dataset.tooth_direction_occlusal_key_aliases)) == 0:
                raise ValueError(
                    "dataset.tooth_direction_occlusal_key_aliases must be non-empty when directions are enabled."
                )
            if len(tuple(dataset.tooth_direction_buccal_key_aliases)) == 0:
                raise ValueError(
                    "dataset.tooth_direction_buccal_key_aliases must be non-empty when directions are enabled."
                )
            method = str(preprocessing.normalization_method).strip().lower()
            anisotropic = method in {"minmax", "zscore"}
            if anisotropic and preprocessing.direction_anisotropic_policy == "forbid":
                raise ValueError(
                    "Directions are enabled with anisotropic normalization "
                    f"(preprocessing.normalization_method={preprocessing.normalization_method}). "
                    "Set preprocessing.direction_anisotropic_policy=transform or disable directions."
                )
        if bool(dataset.use_case_hardness_sampler):
            if float(dataset.case_hardness_shift_p90_mm) <= 0.0:
                raise ValueError(
                    "dataset.case_hardness_shift_p90_mm must be > 0, "
                    f"got {dataset.case_hardness_shift_p90_mm}"
                )
            if float(dataset.case_hardness_angle_p90_deg) <= 0.0:
                raise ValueError(
                    "dataset.case_hardness_angle_p90_deg must be > 0, "
                    f"got {dataset.case_hardness_angle_p90_deg}"
                )
            if float(dataset.case_hardness_alpha) < 0.0:
                raise ValueError(
                    "dataset.case_hardness_alpha must be >= 0, "
                    f"got {dataset.case_hardness_alpha}"
                )
            if float(dataset.case_hardness_weight_min) <= 0.0:
                raise ValueError(
                    "dataset.case_hardness_weight_min must be > 0, "
                    f"got {dataset.case_hardness_weight_min}"
                )
            if float(dataset.case_hardness_weight_max) < float(
                dataset.case_hardness_weight_min
            ):
                raise ValueError(
                    "dataset.case_hardness_weight_max must be >= "
                    "dataset.case_hardness_weight_min, "
                    f"got max={dataset.case_hardness_weight_max}, "
                    f"min={dataset.case_hardness_weight_min}"
                )
        if bool(dataset.target_aug_collision_filter) and (
            float(dataset.target_aug_collision_center_threshold_mm) <= 0.0
        ):
            raise ValueError(
                "dataset.target_aug_collision_center_threshold_mm must be > 0 "
                "when dataset.target_aug_collision_filter=true, "
                f"got {dataset.target_aug_collision_center_threshold_mm}"
            )
        aug_mode = str(dataset.target_aug_constraint_mode).strip().lower()
        if aug_mode not in {
            "simple_center_filter",
            "arch_gap_only",
            "arch_gap_collision_light",
        }:
            raise ValueError(
                "dataset.target_aug_constraint_mode must be one of "
                "simple_center_filter|arch_gap_only|arch_gap_collision_light, "
                f"got {dataset.target_aug_constraint_mode!r}"
            )
        object.__setattr__(dataset, "target_aug_constraint_mode", aug_mode)
        arch_ref_mode = str(dataset.target_aug_arch_reference_mode).strip().lower()
        if arch_ref_mode not in {"target", "input"}:
            raise ValueError(
                "dataset.target_aug_arch_reference_mode must be one of target|input, "
                f"got {dataset.target_aug_arch_reference_mode!r}"
            )
        object.__setattr__(dataset, "target_aug_arch_reference_mode", arch_ref_mode)
        if str(dataset.target_aug_arch_fit_mode).strip().lower() != "polyline":
            raise ValueError(
                "dataset.target_aug_arch_fit_mode currently supports only polyline, "
                f"got {dataset.target_aug_arch_fit_mode!r}"
            )
        object.__setattr__(dataset, "target_aug_arch_fit_mode", "polyline")
        for name in (
            "target_aug_gap_threshold_mm",
            "target_aug_max_arch_deviation_mm",
            "target_aug_collision_nn_threshold_mm",
        ):
            if float(getattr(dataset, name)) <= 0.0:
                raise ValueError(f"dataset.{name} must be > 0, got {getattr(dataset, name)}")
        if int(dataset.target_aug_repair_iters) < 0:
            raise ValueError(
                "dataset.target_aug_repair_iters must be >= 0, "
                f"got {dataset.target_aug_repair_iters}"
            )
        if int(dataset.target_aug_collision_max_points_per_tooth) <= 0:
            raise ValueError(
                "dataset.target_aug_collision_max_points_per_tooth must be > 0, "
                f"got {dataset.target_aug_collision_max_points_per_tooth}"
            )
        from ..data.mirror import MIRROR_VERSION, validate_mirror_layout
        if not math.isfinite(float(dataset.mirror_probability)) or not 0 <= float(dataset.mirror_probability) <= 1:
            raise ValueError("dataset.mirror_probability must be finite and in [0,1]")
        if dataset.mirror_algorithm_version != MIRROR_VERSION:
            raise ValueError("Unsupported mirror_algorithm_version")
        if dataset.use_mirror_augmentation:
            if dataset.source != "raw" or not dataset.use_real_data:
                raise ValueError("Mirror augmentation v1 requires real source: raw")
            validate_mirror_layout(preprocessing)
        if not (0.0 <= float(dataset.locked_aug_probability) <= 1.0):
            raise ValueError(
                "dataset.locked_aug_probability must be in [0,1], "
                f"got {dataset.locked_aug_probability}"
            )
        if int(dataset.locked_aug_max_teeth) <= 0:
            raise ValueError(
                "dataset.locked_aug_max_teeth must be > 0, "
                f"got {dataset.locked_aug_max_teeth}"
            )
        locked_order = str(dataset.locked_aug_order).strip().lower()
        if locked_order not in {"after_target_aug", "preselect_before_target_aug"}:
            raise ValueError(
                "dataset.locked_aug_order must be one of "
                "after_target_aug|preselect_before_target_aug, "
                f"got {dataset.locked_aug_order!r}"
            )
        object.__setattr__(dataset, "locked_aug_order", locked_order)
        locked_count_mode = str(dataset.locked_aug_count_mode).strip().lower()
        if locked_count_mode not in {"max_teeth", "categorical"}:
            raise ValueError(
                "dataset.locked_aug_count_mode must be one of max_teeth|categorical, "
                f"got {dataset.locked_aug_count_mode!r}"
            )
        object.__setattr__(dataset, "locked_aug_count_mode", locked_count_mode)
        for name in ("locked_aug_count_probs", "locked_aug_bridge_count_probs"):
            vals = tuple(float(v) for v in getattr(dataset, name))
            if not vals:
                raise ValueError(f"dataset.{name} must not be empty")
            if any(v < 0.0 for v in vals):
                raise ValueError(f"dataset.{name} values must be >= 0")
            if sum(vals) <= 0.0:
                raise ValueError(f"dataset.{name} must have positive total mass")
            object.__setattr__(dataset, name, vals)
        if not (0.0 <= float(dataset.locked_aug_bridge_probability) <= 1.0):
            raise ValueError(
                "dataset.locked_aug_bridge_probability must be in [0,1], "
                f"got {dataset.locked_aug_bridge_probability}"
            )
        locked_sampling = str(dataset.locked_aug_sampling_mode).strip().lower()
        if locked_sampling not in {"uniform", "anatomical_weighted"}:
            raise ValueError(
                "dataset.locked_aug_sampling_mode must be one of "
                "uniform|anatomical_weighted, "
                f"got {dataset.locked_aug_sampling_mode!r}"
            )
        object.__setattr__(dataset, "locked_aug_sampling_mode", locked_sampling)
        locked_jaw_sampling = str(dataset.locked_aug_jaw_sampling_mode).strip().lower()
        if locked_jaw_sampling not in {"any", "balanced", "upper_only", "lower_only"}:
            raise ValueError(
                "dataset.locked_aug_jaw_sampling_mode must be one of "
                "any|balanced|upper_only|lower_only, "
                f"got {dataset.locked_aug_jaw_sampling_mode!r}"
            )
        object.__setattr__(dataset, "locked_aug_jaw_sampling_mode", locked_jaw_sampling)
        if not (0.0 <= float(dataset.locked_aug_upper_probability) <= 1.0):
            raise ValueError(
                "dataset.locked_aug_upper_probability must be in [0,1], "
                f"got {dataset.locked_aug_upper_probability}"
            )
        for name in (
            "locked_aug_anterior_sampling_weight",
            "locked_aug_premolar_sampling_weight",
            "locked_aug_molar_sampling_weight",
        ):
            if float(getattr(dataset, name)) < 0.0:
                raise ValueError(f"dataset.{name} must be >= 0")
        locked_filter = str(dataset.locked_aug_motion_filter).strip().lower()
        if locked_filter not in {
            "low_motion",
            "medium_motion",
            "unrestricted",
            "mixed_low_medium",
            "mixed_low_medium_strong",
        }:
            raise ValueError(
                "dataset.locked_aug_motion_filter must be one of "
                "low_motion|medium_motion|unrestricted|mixed_low_medium|mixed_low_medium_strong, "
                f"got {dataset.locked_aug_motion_filter!r}"
            )
        object.__setattr__(dataset, "locked_aug_motion_filter", locked_filter)
        if not (0.0 <= float(dataset.locked_aug_low_motion_probability) <= 1.0):
            raise ValueError(
                "dataset.locked_aug_low_motion_probability must be in [0,1], "
                f"got {dataset.locked_aug_low_motion_probability}"
            )
        if not (0.0 <= float(dataset.locked_aug_medium_motion_probability) <= 1.0):
            raise ValueError(
                "dataset.locked_aug_medium_motion_probability must be in [0,1], "
                f"got {dataset.locked_aug_medium_motion_probability}"
            )
        if (
            float(dataset.locked_aug_low_motion_probability)
            + float(dataset.locked_aug_medium_motion_probability)
            > 1.0
        ):
            raise ValueError(
                "dataset.locked_aug_low_motion_probability + "
                "dataset.locked_aug_medium_motion_probability must be <= 1"
            )
        for name in (
            "locked_aug_low_motion_shift_mm",
            "locked_aug_low_motion_rot_deg",
            "locked_aug_medium_motion_shift_mm",
            "locked_aug_medium_motion_rot_deg",
            "locked_aug_strong_motion_shift_mm",
            "locked_aug_strong_motion_rot_deg",
        ):
            if float(getattr(dataset, name)) < 0.0:
                raise ValueError(f"dataset.{name} must be >= 0")
        training_data = dict(data.get("training", {}) or {})
        removed_training_fields = [
            k for k in ("optimizer_betas", "optimizer_eps") if k in training_data
        ]
        if removed_training_fields:
            removed_list = ", ".join(sorted(removed_training_fields))
            raise ValueError(
                "Config contains removed training fields for pnnext_v15_v4: "
                f"{removed_list}. Remove them from YAML."
            )
        if (
            legacy_w_pointwise is not None
            and "pointwise_target_weight" not in training_data
        ):
            # Old configs used loss.w_pointwise as target weight.
            training_data["pointwise_target_weight"] = float(legacy_w_pointwise)
        training = TrainingConfig(**training_data)
        if (
            training.pointwise_target_weight is not None
            and float(training.pointwise_target_weight) < 0.0
        ):
            raise ValueError(
                "training.pointwise_target_weight must be >= 0 when provided, "
                f"got {training.pointwise_target_weight}"
            )
        if (
            training.bite_tight_target_weight is not None
            and float(training.bite_tight_target_weight) < 0.0
        ):
            raise ValueError(
                "training.bite_tight_target_weight must be >= 0 when provided, "
                f"got {training.bite_tight_target_weight}"
            )
        if loss.use_pointwise:
            missing_pointwise_target = (
                training.pointwise_target_weight is None
                or float(training.pointwise_target_weight) <= 0.0
            )
            if missing_pointwise_target and (not bool(runtime.use_train_snapshot)):
                raise ValueError(
                    "loss.use_pointwise=true requires training.pointwise_target_weight > 0 "
                    "unless runtime.use_train_snapshot=true."
                )
        if bool(loss.use_bite_tight):
            missing_bite_target = (
                training.bite_tight_target_weight is None
                or float(training.bite_tight_target_weight) <= 0.0
            )
            if missing_bite_target and (not bool(runtime.use_train_snapshot)):
                raise ValueError(
                    "loss.use_bite_tight=true requires training.bite_tight_target_weight > 0 "
                    "unless runtime.use_train_snapshot=true."
                )
        elif (
            training.bite_tight_target_weight is not None
            and float(training.bite_tight_target_weight) > 0.0
        ):
            warnings.warn(
                "loss.use_bite_tight=false but training.bite_tight_target_weight > 0; "
                "bite-tight branch will be ignored.",
                RuntimeWarning,
            )
        if bool(loss.use_difficulty_weighting):
            if (not bool(loss.difficulty_use_shift)) and (
                not bool(loss.difficulty_use_angle)
            ):
                raise ValueError(
                    "loss.use_difficulty_weighting=true requires at least one signal: "
                    "loss.difficulty_use_shift=true or loss.difficulty_use_angle=true."
                )
            if float(loss.difficulty_shift_ramp_mm) <= 0.0:
                raise ValueError(
                    "loss.difficulty_shift_ramp_mm must be > 0, "
                    f"got {loss.difficulty_shift_ramp_mm}"
                )
            if float(loss.difficulty_angle_ramp_deg) <= 0.0:
                raise ValueError(
                    "loss.difficulty_angle_ramp_deg must be > 0, "
                    f"got {loss.difficulty_angle_ramp_deg}"
                )
            if float(loss.difficulty_shift_gain) < 0.0:
                raise ValueError(
                    "loss.difficulty_shift_gain must be >= 0, "
                    f"got {loss.difficulty_shift_gain}"
                )
            if float(loss.difficulty_angle_gain) < 0.0:
                raise ValueError(
                    "loss.difficulty_angle_gain must be >= 0, "
                    f"got {loss.difficulty_angle_gain}"
                )
            if float(loss.difficulty_weight_min) < 0.0:
                raise ValueError(
                    "loss.difficulty_weight_min must be >= 0, "
                    f"got {loss.difficulty_weight_min}"
                )
            if float(loss.difficulty_weight_max) < float(loss.difficulty_weight_min):
                raise ValueError(
                    "loss.difficulty_weight_max must be >= loss.difficulty_weight_min, "
                    f"got max={loss.difficulty_weight_max}, min={loss.difficulty_weight_min}"
                )
        if bool(training.save_best_task_3):
            task3_metric_requirements = (
                (
                    "occlusal_overlap_diff",
                    "use_occlusal_projection_overlap",
                    "loss.use_occlusal_projection_overlap",
                ),
                (
                    "occlusal_uniformity_diff",
                    "use_occlusal_distance_uniformity",
                    "loss.use_occlusal_distance_uniformity",
                ),
                (
                    "paper_l_uni_metric",
                    "use_paper_l_uni",
                    "loss.use_paper_l_uni",
                ),
            )
            for weight_key, loss_attr, loss_path in task3_metric_requirements:
                if float(training.task_score_3_weights.get(weight_key, 0.0)) <= 0.0:
                    continue
                if not bool(getattr(loss, loss_attr)):
                    raise ValueError(
                        "training.save_best_task_3=true with "
                        f"training.task_score_3_weights.{weight_key} > 0 requires "
                        f"{loss_path}=true so the selector metric is computed. "
                        "Use metric-only mode with the corresponding loss weight set to 0.0 "
                        "if you do not want it to affect loss_total."
                    )
        if training.use_case_split and (
            not str(training.case_split_path or "").strip()
        ):
            raise ValueError(
                "training.use_case_split=true requires non-empty training.case_split_path"
            )
        if float(training.aug_jitter_sigma) <= 0.0:
            raise ValueError(
                f"training.aug_jitter_sigma must be > 0, got {training.aug_jitter_sigma}"
            )
        if float(training.aug_jitter_clip) <= 0.0:
            raise ValueError(
                f"training.aug_jitter_clip must be > 0, got {training.aug_jitter_clip}"
            )
        if not (0.0 <= float(training.aug_jitter_p_apply) <= 1.0):
            raise ValueError(
                f"training.aug_jitter_p_apply must be in [0,1], got {training.aug_jitter_p_apply}"
            )
        if float(training.center_jitter_sigma_mm) <= 0.0:
            raise ValueError(
                "training.center_jitter_sigma_mm must be > 0, "
                f"got {training.center_jitter_sigma_mm}"
            )
        if float(training.center_jitter_clip_mm) <= 0.0:
            raise ValueError(
                "training.center_jitter_clip_mm must be > 0, "
                f"got {training.center_jitter_clip_mm}"
            )
        if not (0.0 <= float(training.center_jitter_p_apply) <= 1.0):
            raise ValueError(
                "training.center_jitter_p_apply must be in [0,1], "
                f"got {training.center_jitter_p_apply}"
            )
        precompute = PrecomputeConfig(**data.get("precompute", {}))
        return ModuleConfig(
            preprocessing=preprocessing,
            model=model,
            loss=loss,
            runtime=runtime,
            dataset=dataset,
            training=training,
            precompute=precompute,
        )

    def preprocessing_kwargs(self) -> Dict[str, Any]:
        """
        Export preprocessing config as keyword arguments dictionary.

        Returns:
            Dict compatible with `preprocess_case` / `preprocess_batch`.
        """
        d = dict(self.preprocessing.__dict__)
        return d

    def model_kwargs(self) -> Dict[str, Any]:
        """
        Export model config as keyword arguments dictionary.

        Returns:
            Dict compatible with `PNPPToothTransformer(...)`.
        """
        return dict(self.model.__dict__)

    def loss_kwargs(self) -> Dict[str, Any]:
        """
        Export loss config as dictionary.

        Returns:
            Dict with mathematical loss args and control flags.
            Note: control/policy keys (`use_pointwise`, `use_difficulty_weighting`,
            `difficulty_*`) are intended for train-loop orchestration and must
            be stripped before direct `combined_qt_loss(...)` calls.
        """
        return dict(self.loss.__dict__)

    def training_kwargs(self) -> Dict[str, Any]:
        """
        Export training config as keyword arguments dictionary.

        Returns:
            Dict compatible with `TrainingConfig(...)` / training core setup.
        """
        return dict(self.training.__dict__)

    def dataset_kwargs(self) -> Dict[str, Any]:
        """
        Export dataset config as keyword arguments dictionary.

        Returns:
            Dict with dataloader/data-discovery settings.
        """
        return dict(self.dataset.__dict__)

    def precompute_kwargs(self) -> Dict[str, Any]:
        """
        Export precompute config as keyword arguments dictionary.

        Returns:
            Dict with offline preprocessing/export settings.
        """
        return dict(self.precompute.__dict__)

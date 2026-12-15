from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Literal, Optional

import warnings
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
        graph_mode = str(self.tooth_graph_integration_mode).strip().lower()
        allowed_graph_modes = {"none", "replace_cross_jaw", "post_decoder_residual"}
        if graph_mode not in allowed_graph_modes:
            raise ValueError(
                "model.tooth_graph_integration_mode must be one of "
                f"{sorted(allowed_graph_modes)}, got {self.tooth_graph_integration_mode!r}"
            )
        object.__setattr__(self, "tooth_graph_integration_mode", graph_mode)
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
    rot_mode: str = "geodesic"  # Rotation loss: geodesic|cosine_square
    trans_mode: str = "l2"  # Translation loss: l1|l2
    collision_margin: float = 0.2  # Safe distance threshold for collision penalty
    collision_max_points_per_tooth: int = (
        256  # Point subsample per tooth for collision speed
    )
    use_occlusal_projection_overlap: bool = (
        False  # v9: match predicted vs GT occlusal projection overlap proxy
    )
    w_occlusal_projection_overlap: float = 0.0  # Smooth-L1 overlap proxy weight
    use_occlusal_distance_uniformity: bool = (
        False  # v9: match predicted vs GT occlusal NN-distance distribution proxy
    )
    w_occlusal_distance_uniformity: float = 0.0  # Smooth-L1 uniformity proxy weight
    occlusal_projection_tau_mm: float = 0.07  # OCC-style overlap/contact threshold
    occlusal_candidate_m: int = 2  # Opposite-jaw nearest candidates per side
    occlusal_pair_nn_k: int = 8  # k-smallest NN distances for uniformity proxy
    occlusal_max_points_per_tooth: int = 128  # Deterministic point cap per tooth
    use_anterior_axis_alignment: bool = (
        False  # v9: anterior/incisal edge-axis geometry supervision
    )
    w_anterior_axis_alignment: float = 0.0  # Smooth-L1/angular anterior axis weight
    anterior_tooth_ids_upper: tuple[int, ...] = (7, 8, 9, 10, 11)
    anterior_tooth_ids_lower: tuple[int, ...] = (23, 24, 25, 26, 27)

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
        for name in (
            "w_occlusal_projection_overlap",
            "w_occlusal_distance_uniformity",
            "w_anterior_axis_alignment",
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
            "anterior_tooth_ids_upper",
            tuple(int(v) for v in self.anterior_tooth_ids_upper),
        )
        object.__setattr__(
            self,
            "anterior_tooth_ids_lower",
            tuple(int(v) for v in self.anterior_tooth_ids_lower),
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
        "../inputs/precomputed/pnnext_v9"  # Root with offline precomputed .pt samples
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
    target_aug_arch_regularize: bool = True  # Clamp synthetic shifts near arch/final pose
    target_aug_max_retries: int = 8  # Rejection-sampling attempts before fallback
    target_aug_max_arch_shift_mm: float = 2.2  # Max synthetic center shift norm in mm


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
    save_best_task: bool = (
        True  # Save extra best_task.pt checkpoint by validation task_score
    )
    save_best_task_2: bool = (
        True  # Save extra best_task_2.pt checkpoint by validation task_score_2
    )
    save_best_task_3: bool = (
        False  # v9: save extra best_task_3.pt with occlusal/anterior-aware selector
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
            "anterior_axis_error": 0.04,
        }
    )  # v9 occlusal/anterior-aware task_score_3 weights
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
            "anterior_axis_error_deg": 10.0,
        }
    )  # v9 task_score_3 normalizers by term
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

    def __post_init__(self) -> None:
        """Validate and normalize scheduler settings."""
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
            "anterior_axis_error",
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
            "anterior_axis_error_deg",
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

    output_root: str = "../inputs/precomputed/pnnext_v9"  # Output root for precomputed samples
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
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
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
                "Config contains removed model fields for pnnext_v9: "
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
        training_data = dict(data.get("training", {}) or {})
        removed_training_fields = [
            k for k in ("optimizer_betas", "optimizer_eps") if k in training_data
        ]
        if removed_training_fields:
            removed_list = ", ".join(sorted(removed_training_fields))
            raise ValueError(
                "Config contains removed training fields for pnnext_v9: "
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
                    "anterior_axis_error",
                    "use_anterior_axis_alignment",
                    "loss.use_anterior_axis_alignment",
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


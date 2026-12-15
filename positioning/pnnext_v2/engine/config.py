from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Literal, Optional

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
        rot_mode: Rotation metric (`geodesic|cosine_square`).
        trans_mode: Translation metric (`l1|l2`).
        collision_margin: Safety threshold for collision penalty.
        collision_max_points_per_tooth: Subsample size used in collision term.
    """

    use_pointwise: bool = (
        False  # Global pointwise-loss switch (training.pointwise_* is ignored when False)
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
    rot_mode: str = "geodesic"  # Rotation loss: geodesic|cosine_square
    trans_mode: str = "l2"  # Translation loss: l1|l2
    collision_margin: float = 0.2  # Safe distance threshold for collision penalty
    collision_max_points_per_tooth: int = (
        256  # Point subsample per tooth for collision speed
    )

    def __post_init__(self) -> None:
        """Validate social-six configuration."""
        if float(self.social_six_mul) < 1.0:
            raise ValueError(
                f"loss.social_six_mul must be >= 1, got {self.social_six_mul}"
            )

        upper = tuple(int(v) for v in self.social_six_tooth_ids_upper)
        lower = tuple(int(v) for v in self.social_six_tooth_ids_lower)
        if self.use_social_six_weighting and len(upper) == 0 and len(lower) == 0:
            raise ValueError(
                "loss.use_social_six_weighting=true requires non-empty social_six_tooth_ids_upper or social_six_tooth_ids_lower"
            )
        object.__setattr__(self, "social_six_tooth_ids_upper", upper)
        object.__setattr__(self, "social_six_tooth_ids_lower", lower)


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
            `best|last`.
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
    checkpoint_kind: Literal["best", "last"] = (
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
    """

    source: Literal["raw", "precomputed"] = (
        "raw"  # Dataset source: raw parsing or precomputed tensors
    )
    use_real_data: bool = (
        True  # inference_real.py switch: False=synthetic, True=real dataset
    )
    data_root: str = "../inputs/dataset"  # Root with parsed case folders
    precomputed_root: str = (
        "../inputs/precomputed/pnnext_v2"  # Root with offline precomputed .pt samples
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

    output_root: str = "../inputs/precomputed/pnnext_v2"  # Output root for precomputed samples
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
                "Config contains removed model fields for pnnext_v2: "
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
        training_data = dict(data.get("training", {}) or {})
        removed_training_fields = [
            k for k in ("optimizer_betas", "optimizer_eps") if k in training_data
        ]
        if removed_training_fields:
            removed_list = ", ".join(sorted(removed_training_fields))
            raise ValueError(
                "Config contains removed training fields for pnnext_v2: "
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
            Note: `use_pointwise` is a control flag and is stripped before
            direct `combined_qt_loss(...)` calls.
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

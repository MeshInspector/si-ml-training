from __future__ import annotations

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

        self.num_teeth = num_teeth
        self.use_jaw_embedding = use_jaw_embedding
        self.tanh_translation = tanh_translation
        self.translation_scale = float(translation_scale)
        self.decoder_mode = decoder_mode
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
        else:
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

        rot_head_input_dim = d_model + (
            self.head_skip_dim if self.rot_head_use_raw_token_skip else 0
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

        trans_head_input_dim = d_model + (
            self.head_skip_dim if self.trans_head_use_raw_token_skip else 0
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

    def forward(
        self,
        tooth_codes: torch.Tensor,
        centers: torch.Tensor,
        tooth_mask: torch.Tensor,
        tooth_ids: Optional[torch.Tensor] = None,
        jaw_ids: Optional[torch.Tensor] = None,
        occlusal_dirs: Optional[torch.Tensor] = None,
        buccal_dirs: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            tooth_codes: Per-tooth latent codes `(B, T, Denc)`.
            centers: Tooth centers `(B, T, 3)` used as geometric positional signal.
            tooth_mask: Presence mask `(B, T)`, where `True` means tooth exists.
            tooth_ids: Optional tooth slot ids `(B, T)`. If omitted, `0..T-1` is used.
            jaw_ids: Optional jaw ids `(B, T)` with values in `{0,1}`.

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

        key_padding_mask = ~tooth_mask.bool()
        mask_f = tooth_mask.unsqueeze(-1).to(dtype=x.dtype)
        # Keep padded slots exactly zero before attention blocks.
        x = x * mask_f
        if self.decoder_mode == "legacy_transformer":
            h = self.transformer(x, src_key_padding_mask=key_padding_mask)
        else:
            x_local = x
            if self.local_jaw_block_type == "conv1d":
                x_local = self._apply_jaw_local_blocks(
                    x_local, tooth_mask=tooth_mask.bool()
                )
            x_local = x_local * mask_f
            h = self.global_transformer(
                x_local,
                src_key_padding_mask=key_padding_mask,
            )
        # Keep padded slots zero after attention blocks as well.
        h = h * mask_f

        rot_head_in = (
            torch.cat([h, head_skip_token], dim=-1)
            if self.rot_head_use_raw_token_skip
            else h
        )
        trans_head_in = (
            torch.cat([h, head_skip_token], dim=-1)
            if self.trans_head_use_raw_token_skip
            else h
        )

        rotations = F.normalize(self.rot_head(rot_head_in), dim=-1, eps=1e-8)
        translations = self.trans_head(trans_head_in)
        if self.tanh_translation:
            translations = torch.tanh(translations)
        translations = translations * self.translation_scale
        return {"rotations": rotations, "translations": translations, "hidden": h}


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
        tooth_ids: Optional[torch.Tensor] = None,
        jaw_ids: Optional[torch.Tensor] = None,
        occlusal_dirs: Optional[torch.Tensor] = None,
        buccal_dirs: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            sampled_centered_pcds: Centered tooth clouds `(B, T, P, 3)`.
            centers: Tooth centers in normalized/global space `(B, T, 3)`.
            tooth_mask: Presence mask `(B, T)`, `True` for available teeth.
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
            tooth_mask=tooth_mask,
            tooth_ids=tooth_ids,
            jaw_ids=jaw_ids,
            occlusal_dirs=occlusal_dirs,
            buccal_dirs=buccal_dirs,
        )

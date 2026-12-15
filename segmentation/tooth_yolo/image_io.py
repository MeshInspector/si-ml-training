from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def convert_to_rgb(src: str | Path, dst: str | Path, input_config: dict[str, Any]) -> tuple[int, int]:
    src = Path(src)
    dst = Path(dst)
    image = Image.open(src)
    arr = np.asarray(image)

    if arr.ndim == 2:
        rgb = _grayscale_to_rgb(arr, input_config)
    elif arr.ndim == 3 and arr.shape[2] == 1:
        rgb = _grayscale_to_rgb(arr[..., 0], input_config)
    elif arr.ndim == 3 and arr.shape[2] == 3:
        rgb = _ensure_uint8(arr, input_config)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        rgba_policy = input_config.get("rgba_policy", "drop_alpha")
        if rgba_policy != "drop_alpha":
            raise ValueError(f"Unsupported rgba_policy: {rgba_policy}")
        rgb = _ensure_uint8(arr[..., :3], input_config)
    else:
        raise ValueError(f"Unsupported image shape for {src}: {arr.shape}")

    dst.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb, mode="RGB").save(dst)
    return int(rgb.shape[1]), int(rgb.shape[0])


def _grayscale_to_rgb(arr: np.ndarray, input_config: dict[str, Any]) -> np.ndarray:
    policy = input_config.get("grayscale_policy", "replicate")
    if policy != "replicate":
        raise ValueError(f"Unsupported grayscale_policy: {policy}")
    gray = _ensure_uint8(arr, input_config)
    return np.stack([gray, gray, gray], axis=-1)


def _ensure_uint8(arr: np.ndarray, input_config: dict[str, Any]) -> np.ndarray:
    norm_cfg = input_config.get("normalize", {}) or {}
    output_dtype = norm_cfg.get("output_dtype", "uint8")
    if output_dtype != "uint8":
        raise ValueError(f"Unsupported normalize.output_dtype: {output_dtype}")

    should_normalize = _should_normalize(arr, norm_cfg)
    if not should_normalize:
        if arr.dtype != np.uint8:
            raise ValueError(
                "normalize.enabled=false requires uint8 input; "
                f"got {arr.dtype}. Enable normalization or export uint8 images."
            )
        return arr.copy()

    mode = norm_cfg.get("mode", "percentile")
    arr_f = arr.astype(np.float32)
    if mode == "fixed":
        lo = norm_cfg.get("fixed_min")
        hi = norm_cfg.get("fixed_max")
        if lo is None or hi is None:
            raise ValueError("normalize.mode=fixed requires fixed_min and fixed_max")
        lo_f, hi_f = float(lo), float(hi)
    elif mode == "percentile":
        p_low = float(norm_cfg.get("percentile_low", 1))
        p_high = float(norm_cfg.get("percentile_high", 99))
        valid = _valid_pixels(arr_f, norm_cfg)
        if valid.size == 0:
            lo_f, hi_f = 0.0, 1.0
        else:
            lo_f, hi_f = np.percentile(valid, [p_low, p_high]).astype(float)
    else:
        raise ValueError(f"Unsupported normalize.mode: {mode}")
    if hi_f <= lo_f:
        if lo_f > 0:
            hi_f = lo_f
            lo_f = 0.0
        else:
            hi_f = lo_f + 1.0
    out = (arr_f - lo_f) / (hi_f - lo_f)
    out = np.clip(out, 0.0, 1.0)
    return (out * 255.0 + 0.5).astype(np.uint8)


def _should_normalize(arr: np.ndarray, norm_cfg: dict[str, Any]) -> bool:
    enabled = norm_cfg.get("enabled", True)
    if isinstance(enabled, str):
        value = enabled.strip().lower()
        if value == "auto":
            return arr.dtype != np.uint8
        if value in {"true", "1", "yes", "on"}:
            return True
        if value in {"false", "0", "no", "off"}:
            return False
        raise ValueError(f"Unsupported normalize.enabled: {enabled}")
    return bool(enabled)


def _valid_pixels(arr_f: np.ndarray, norm_cfg: dict[str, Any]) -> np.ndarray:
    valid = arr_f[np.isfinite(arr_f)]
    background_value = norm_cfg.get("background_value")
    if background_value is None or valid.size == 0:
        return valid
    non_background = valid[valid != float(background_value)]
    if non_background.size == 0:
        return valid
    return non_background

from __future__ import annotations

from dataclasses import replace

import argparse
import itertools
import json
import random
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import torch

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover - fallback when tqdm is not installed

    def tqdm(iterable, *args, **kwargs):  # type: ignore[override]
        return iterable


if __package__ is None or __package__ == "":
    import sys

    # Allow direct execution:
    # `python pnnext_v15_v4/cli/inference_real.py`
    workspace_root = Path(__file__).resolve().parents[2]
    if str(workspace_root) not in sys.path:
        sys.path.insert(0, str(workspace_root))

    from pnnext_v15_v4.engine.config import ModuleConfig
    from pnnext_v15_v4.engine.inference_runtime import (
        apply_case_split_selection,
        rebuild_cfg_from_snapshot,
        resolve_checkpoint_path,
        resolve_snapshot_path,
    )
    from pnnext_v15_v4.data.datasets import build_inference_loader
    from pnnext_v15_v4.modeling.model import PNPPToothTransformer
    from pnnext_v15_v4.data.preprocessing import (
        preprocess_batch,
        reconstruct_final_centers_world,
    )
    from pnnext_v15_v4.data.revision_export import (
        build_revision_payload_from_quaternions,
        save_revision_payload,
    )
else:
    from ..engine.config import ModuleConfig
    from ..engine.inference_runtime import (
        apply_case_split_selection,
        rebuild_cfg_from_snapshot,
        resolve_checkpoint_path,
        resolve_snapshot_path,
    )
    from ..data.datasets import build_inference_loader
    from ..modeling.model import PNPPToothTransformer
    from ..data.preprocessing import preprocess_batch, reconstruct_final_centers_world
    from ..data.revision_export import (
        build_revision_payload_from_quaternions,
        save_revision_payload,
    )


def make_synthetic_case(
    num_teeth: int = 32, min_points: int = 1200, max_points: int = 3500
) -> Dict[int, torch.Tensor]:
    """
    Build one synthetic case with random missing teeth and variable cloud sizes.

    Args:
        num_teeth: Number of tooth slots to sample from.
        min_points: Minimum raw point count for one synthetic tooth cloud.
        max_points: Maximum raw point count for one synthetic tooth cloud.

    Returns:
        Mapping `tooth_id -> point cloud (N, 3)`.
    """
    case: Dict[int, torch.Tensor] = {}
    for tooth_id in range(num_teeth):
        if random.random() < 0.2:
            continue
        n = random.randint(min_points, max_points)
        center = torch.randn(1, 3) * 20.0
        cloud = torch.randn(n, 3) * 1.5 + center
        case[tooth_id] = cloud
    return case


def _default_config_path() -> Path:
    """Resolve default YAML path: `config/default_inference_real.yaml`."""
    return (
        Path(__file__).resolve().parent.parent
        / "config"
        / "default_inference_real.yaml"
    )


def _default_output_dir(module_dir: Path, prefix: str) -> Path:
    """Build default output directory under `inference_outputs/` with timestamp."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return module_dir / "inference_outputs" / f"{prefix}_{stamp}"


def _load_checkpoint_if_any(
    model: PNPPToothTransformer, checkpoint_path: Optional[str], device: torch.device
) -> None:
    """
    Load model weights if checkpoint path is provided.

    Supports:
    - plain state_dict `.pt`
    - checkpoint dict with `model_state_dict` (train logger format)
    - checkpoint dict with legacy `model_state`

    Args:
        model: Model instance to load weights into.
        checkpoint_path: Optional checkpoint path. If `None`, nothing is loaded.
        device: Target device for `torch.load(..., map_location=...)`.

    Raises:
        FileNotFoundError: If a non-empty checkpoint path does not exist.
    """
    if not checkpoint_path:
        return
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    payload = torch.load(path, map_location=device)
    if isinstance(payload, dict):
        if "model_state_dict" in payload:
            state = payload["model_state_dict"]
        elif "model_state" in payload:
            state = payload["model_state"]
        else:
            # Allow passing plain state_dict serialized as a dict of tensor params.
            state = payload
    else:
        state = payload
    model.load_state_dict(state, strict=True)
    print(f"[ckpt] loaded: {path}")


def _load_synthetic_batch(cfg: ModuleConfig) -> Mapping[str, torch.Tensor]:
    """
    Build one synthetic inference batch.

    Args:
        cfg: Full module config. Uses `runtime` for synthetic cloud sizes and
            `preprocessing` for preprocessing semantics.

    Returns:
        Preprocessed batch dictionary compatible with model forward.
    """
    raw_cases: List[Dict[int, torch.Tensor]] = [
        make_synthetic_case(
            num_teeth=cfg.preprocessing.num_teeth,
            min_points=cfg.runtime.min_points_per_tooth,
            max_points=cfg.runtime.max_points_per_tooth,
        )
        for _ in range(cfg.runtime.batch_size)
    ]
    return preprocess_batch(raw_cases=raw_cases, **cfg.preprocessing_kwargs())


def _to_device(batch: Mapping[str, Any], device: torch.device) -> Dict[str, Any]:
    """
    Move tensor values in batch to target device.

    Args:
        batch: Mixed batch mapping that may contain tensors and metadata.
        device: Target runtime device.

    Returns:
        New dictionary with tensors moved and metadata left unchanged.
    """
    out: Dict[str, Any] = {}
    for key, value in batch.items():
        out[key] = value.to(device) if torch.is_tensor(value) else value
    return out


def _as_case_list(
    value: Any, batch_size: int, prefix: str, start_idx: int
) -> List[str]:
    """
    Resolve per-sample case ids from collated batch metadata.

    If metadata is missing, synthetic ids are generated.

    Args:
        value: Batch metadata field, usually `case_id`.
        batch_size: Number of samples in current batch.
        prefix: Fallback id prefix.
        start_idx: Running global sample offset for stable fallback ids.

    Returns:
        List of `batch_size` case ids.
    """
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        out = [str(v) for v in value]
        if len(out) == batch_size:
            return out
    return [f"{prefix}_{start_idx + i:06d}" for i in range(batch_size)]


def _sanitize_case_path(case_id: str) -> Path:
    """
    Convert case id into safe relative path for output JSON.

    Keeps nested case ids like `synthetic_case_c/v2`.

    Args:
        case_id: Case identifier from dataset metadata.

    Returns:
        Relative JSON path inside output directory.
    """
    parts = [p for p in case_id.replace("\\", "/").split("/") if p]
    cleaned = [p.replace(":", "_") for p in parts]
    if not cleaned:
        cleaned = ["unknown_case"]
    return Path(*cleaned).with_suffix(".json")


def _save_json(path: Path, payload: Mapping[str, Any]) -> None:
    """
    Write JSON payload with stable UTF-8 formatting.

    Args:
        path: Destination JSON path.
        payload: Serializable mapping to write.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def _parse_locked_teeth_csv(value: Optional[str]) -> list[str]:
    if not value:
        return []
    return [part.strip() for part in str(value).split(",") if part.strip()]


def _load_locked_teeth_spec(args: argparse.Namespace) -> Any:
    """
    Load optional locked-teeth CLI spec.

    Supported forms:
    - `--locked-teeth 18,19,30`: applies to every case.
    - JSON list: either `["18", "19"]` for every case, or manifest rows with
      `{ "case_id": "...", "locked_teeth": [...] }`.
    - JSON dict: `{ "CASE_ID": ["18", "19"] }`.
    """
    csv_teeth = _parse_locked_teeth_csv(getattr(args, "locked_teeth", None))
    json_path = getattr(args, "locked_teeth_json", None)
    if not json_path:
        return csv_teeth
    path = Path(json_path)
    if not path.exists():
        raise FileNotFoundError(f"locked-teeth JSON not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        return payload
    if isinstance(payload, list):
        if all(isinstance(row, dict) for row in payload):
            out: Dict[str, list[str]] = {}
            for row in payload:
                case_id = str(row.get("case_id", "")).strip()
                if not case_id:
                    continue
                teeth = row.get("locked_teeth", [])
                if isinstance(teeth, str):
                    teeth = _parse_locked_teeth_csv(teeth)
                out[case_id] = [str(v) for v in teeth]
            return out
        return [str(v) for v in payload]
    raise ValueError(
        "locked-teeth JSON must be a list, a case_id->teeth dict, or manifest rows."
    )


def _normalize_locked_token(value: Any) -> str:
    text = str(value).strip()
    try:
        as_float = float(text)
        if as_float.is_integer():
            return str(int(as_float))
    except Exception:
        pass
    return text


def _locked_teeth_for_case(spec: Any, case_id: str) -> set[str]:
    if not spec:
        return set()
    if isinstance(spec, Mapping):
        raw = spec.get(case_id, spec.get(Path(case_id).name, []))
    else:
        raw = spec
    if isinstance(raw, str):
        raw = _parse_locked_teeth_csv(raw)
    return {_normalize_locked_token(v) for v in (raw or [])}


def _build_locked_mask(
    batch: Mapping[str, Any],
    case_ids: Sequence[str],
    spec: Any,
    *,
    device: torch.device,
) -> Optional[torch.Tensor]:
    if not spec:
        return None
    tooth_ids = batch.get("tooth_label_ids", None)
    if not torch.is_tensor(tooth_ids):
        tooth_ids = batch.get("tooth_ids", None)
    if not torch.is_tensor(tooth_ids):
        raise ValueError("Locked teeth require tooth_label_ids or tooth_ids in batch.")
    mask = torch.zeros_like(tooth_ids, dtype=torch.bool, device=device)
    ids_cpu = tooth_ids.detach().cpu()
    for b_idx, case_id in enumerate(case_ids):
        locked = _locked_teeth_for_case(spec, str(case_id))
        if not locked:
            continue
        for slot in range(int(ids_cpu.shape[1])):
            token = _normalize_locked_token(ids_cpu[b_idx, slot].item())
            if token in locked:
                mask[b_idx, slot] = True
    return mask


def _force_locked_outputs(out: Dict[str, torch.Tensor], locked_mask: Optional[torch.Tensor]) -> None:
    if locked_mask is None or not bool(locked_mask.any().item()):
        return
    lock = locked_mask.unsqueeze(-1)
    identity_q = torch.zeros_like(out["rotations"])
    identity_q[..., 0] = 1.0
    out["rotations"] = torch.where(lock, identity_q, out["rotations"])
    out["translations"] = torch.where(
        lock, torch.zeros_like(out["translations"]), out["translations"]
    )


def main() -> None:
    """
    Pure inference entrypoint (no GT, no loss computation).

    Modes:
    - real input cases from parsed folders (`dataset.use_real_data=true`)
    - synthetic input batch (`dataset.use_real_data=false`)

    Export contract:
    - `rotations_wxyz`: raw model quaternion predictions
    - `translations`: final tooth centers in selected `output_space`
      (`normalized` or denormalized `world`)
    """
    parser = argparse.ArgumentParser(description="PNPP pure inference")
    parser.add_argument(
        "--config",
        type=str,
        default=str(_default_config_path()),
        help="Path to YAML config",
    )
    parser.add_argument(
        "--checkpoint", type=str, default=None, help="Optional model checkpoint (.pt)"
    )
    parser.add_argument(
        "--single-batch",
        action="store_true",
        help="Process only first dataloader batch (debug/demo mode).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory for case-wise prediction JSON export (default: auto timestamped folder).",
    )
    parser.add_argument(
        "--locked-teeth",
        type=str,
        default=None,
        help="Comma-separated tooth labels to hard-lock for all cases, e.g. 18,19,30.",
    )
    parser.add_argument(
        "--locked-teeth-json",
        type=str,
        default=None,
        help="JSON list/dict/manifest with locked teeth per case.",
    )
    args = parser.parse_args()
    locked_teeth_spec = _load_locked_teeth_spec(args)

    module_dir = Path(__file__).resolve().parent.parent
    base_cfg = ModuleConfig.from_yaml(args.config)
    base_cfg = replace(base_cfg, dataset=replace(base_cfg.dataset, use_mirror_augmentation=False, mirror_probability=0.0))
    snapshot_meta: Optional[Dict[str, Any]] = None
    if bool(base_cfg.runtime.use_train_snapshot):
        snapshot_path = resolve_snapshot_path(base_cfg, module_dir=module_dir)
        if snapshot_path is None:
            raise ValueError(
                "runtime.use_train_snapshot=true requires either "
                "runtime.train_run_id or runtime.config_snapshot_path."
            )
        cfg, snapshot_meta = rebuild_cfg_from_snapshot(
            base_cfg, snapshot_path=snapshot_path
        )
        print(f"[cfg] using train snapshot: {snapshot_path}")
        ignored = (
            snapshot_meta.get("ignored_snapshot_keys", {}) if snapshot_meta else {}
        )
        ignored_flat = [f"{k}:{','.join(v)}" for k, v in ignored.items() if v]
        if ignored_flat:
            print(f"[cfg] ignored unknown snapshot keys -> {' | '.join(ignored_flat)}")
    else:
        cfg = base_cfg
        if base_cfg.runtime.config_snapshot_path or base_cfg.runtime.train_run_id:
            print(
                "[cfg] snapshot fields are set but runtime.use_train_snapshot=false -> ignored"
            )

    cfg, case_split_meta = apply_case_split_selection(cfg, module_dir=module_dir)
    if case_split_meta is not None:
        print(
            "[data] case_split enabled: "
            f"subset={case_split_meta['case_split_subset']} "
            f"selected={case_split_meta['selected_case_count']} "
            f"path={case_split_meta['case_split_path']}"
        )

    torch.manual_seed(cfg.runtime.seed)
    random.seed(cfg.runtime.seed)
    if not cfg.preprocessing.center_each_tooth:
        raise ValueError(
            "Delta-center translation mode in v3 requires preprocessing.center_each_tooth=true. "
            "Set center_each_tooth=true in config."
        )

    output_space = str(cfg.runtime.output_space).strip().lower()
    if output_space not in {"normalized", "world"}:
        raise ValueError(
            f"Unsupported runtime.output_space: {cfg.runtime.output_space}. Use normalized|world"
        )
    export_revision_json = bool(cfg.runtime.export_revision_json)

    output_dir = (
        Path(args.output_dir)
        if args.output_dir is not None
        else _default_output_dir(module_dir, "inference_real")
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    case_json_dir = output_dir / str(cfg.runtime.case_json_subdir)
    case_json_dir.mkdir(parents=True, exist_ok=True)
    revision_json_base_dir = output_dir / str(cfg.runtime.revision_json_subdir)

    if cfg.dataset.use_real_data:
        loader, info = build_inference_loader(
            module_cfg=cfg, base_dir=module_dir
        )
        print("[data] mode=real")
        print(f"[data] root={info['data_root']}")
        print(f"[data] source={info.get('source', 'raw')}")
        if info.get("source", "raw") == "precomputed":
            print(f"[data] preprocess_hash={info.get('preprocess_hash')}")
        print(f"[data] total_cases={info['total_cases']}")
        print(
            "[data] directions "
            f"enabled={info.get('use_tooth_directions', False)} "
            f"file={info.get('tooth_directions_filename', '')}"
        )
        if info.get("use_tooth_directions", False):
            aliases = info.get("direction_aliases", {})
            print(
                "[data] direction aliases "
                f"tooth={aliases.get('tooth', [])} "
                f"occlusal={aliases.get('occlusal', [])} "
                f"buccal={aliases.get('buccal', [])}"
            )
        batches: Sequence[Mapping[str, Any]] | Any = loader
        synthetic_prefix = "real_case"
    else:
        print("[data] mode=synthetic")
        print(f"[data] batch_size={cfg.runtime.batch_size} seed={cfg.runtime.seed}")
        synthetic_batch = _load_synthetic_batch(cfg)
        batches = [synthetic_batch]
        synthetic_prefix = "synthetic_case"

    revision_filename_for_export = (
        str(info.get("revision_filename", "")).strip()
        if cfg.dataset.use_real_data
        else str(cfg.dataset.revision_filename or "").strip()
    )
    if not revision_filename_for_export:
        revision_filename_for_export = "revision1.json"
    revision_stem = Path(revision_filename_for_export).stem
    revision_json_dir = revision_json_base_dir / revision_stem
    if export_revision_json:
        revision_json_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(cfg.training.device)
    model = PNPPToothTransformer(**cfg.model_kwargs()).to(device)
    checkpoint_path, checkpoint_meta = resolve_checkpoint_path(
        cfg=cfg,
        module_dir=module_dir,
        cli_checkpoint=args.checkpoint,
    )
    _load_checkpoint_if_any(
        model,
        str(checkpoint_path) if checkpoint_path is not None else None,
        device=device,
    )
    if checkpoint_path is None:
        print(
            "[ckpt] no checkpoint provided/resolved -> using randomly initialized weights"
        )
    model.eval()

    print(f"[infer] output_space={output_space}")
    print(f"[infer] output_dir={output_dir}")
    print(f"[infer] case_json_dir={case_json_dir}")
    if export_revision_json:
        print(f"[infer] export_revision_json=true -> {revision_json_dir}")
    if args.single_batch:
        print("[infer] single_batch=true")

    exported_cases = 0
    processed_batches = 0
    batch_iter = itertools.islice(batches, 1) if args.single_batch else batches
    progress_total = (
        1
        if args.single_batch
        else (len(batches) if hasattr(batches, "__len__") else None)
    )
    with torch.no_grad():
        for batch_idx, batch in enumerate(
            tqdm(batch_iter, total=progress_total, desc="infer_real", unit="batch")
        ):
            processed_batches += 1

            batch = _to_device(batch, device)
            centers_world_in = (
                batch["centers"] * batch["normalization_scale_xyz"].view(-1, 1, 3)
                + batch["normalization_shift"].view(-1, 1, 3)
            )
            bsz_pre = int(batch["sampled_centered_pcds"].shape[0])
            case_ids_for_mask = _as_case_list(
                value=batch.get("case_id", None),
                batch_size=bsz_pre,
                prefix=synthetic_prefix,
                start_idx=exported_cases,
            )
            locked_mask = _build_locked_mask(
                batch,
                case_ids_for_mask,
                locked_teeth_spec,
                device=device,
            )
            out = model(
                sampled_centered_pcds=batch["sampled_centered_pcds"],
                centers=batch["centers"],
                tooth_mask=batch["tooth_mask"],
                centers_world=centers_world_in,
                tooth_ids=batch["tooth_ids"],
                jaw_ids=batch["jaw_ids"],
                occlusal_dirs=batch.get("occlusal_dirs", None),
                buccal_dirs=batch.get("buccal_dirs", None),
                locked_teeth_mask=locked_mask,
            )
            _force_locked_outputs(out, locked_mask)

            pred_t_world = None
            if output_space == "world" or export_revision_json:
                pred_t_world = reconstruct_final_centers_world(
                    delta_centers=out["translations"],
                    input_centers=batch["centers"],
                    normalization_scale_xyz=batch["normalization_scale_xyz"],
                    normalization_shift=batch["normalization_shift"],
                )
            if output_space == "world":
                pred_t_out = pred_t_world
            else:
                # Keep external contract as final centers even in normalized space.
                pred_t_out = batch["centers"] + out["translations"]

            bsz = int(out["rotations"].shape[0])
            case_ids = case_ids_for_mask

            for i in range(bsz):
                case_id = case_ids[i]
                payload: Dict[str, Any] = {
                    "case_id": case_id,
                    "output_space": output_space,
                    "rotations_wxyz": out["rotations"][i].detach().cpu().tolist(),
                    "translations": pred_t_out[i].detach().cpu().tolist(),
                    "tooth_mask": batch["tooth_mask"][i].detach().cpu().tolist(),
                    "tooth_ids": batch["tooth_ids"][i].detach().cpu().tolist(),
                    "normalization_scale_xyz": batch["normalization_scale_xyz"][i]
                    .detach()
                    .cpu()
                    .tolist(),
                    "normalization_shift": batch["normalization_shift"][i]
                    .detach()
                    .cpu()
                    .tolist(),
                }
                if "tooth_label_ids" in batch and torch.is_tensor(
                    batch["tooth_label_ids"]
                ):
                    payload["tooth_label_ids"] = (
                        batch["tooth_label_ids"][i].detach().cpu().tolist()
                    )
                if "jaw_ids" in batch and torch.is_tensor(batch["jaw_ids"]):
                    payload["jaw_ids"] = batch["jaw_ids"][i].detach().cpu().tolist()
                if locked_mask is not None:
                    payload["locked_teeth_mask"] = locked_mask[i].detach().cpu().tolist()

                out_path = case_json_dir / _sanitize_case_path(case_id)
                _save_json(out_path, payload)
                if export_revision_json:
                    tooth_label_ids_i = (
                        batch["tooth_label_ids"][i].detach().cpu()
                        if "tooth_label_ids" in batch
                        and torch.is_tensor(batch["tooth_label_ids"])
                        else batch["tooth_ids"][i].detach().cpu()
                    )
                    revision_payload = build_revision_payload_from_quaternions(
                        rotations_wxyz=out["rotations"][i].detach().cpu(),
                        final_centers_world=pred_t_world[i].detach().cpu(),
                        input_centers=batch["centers"][i].detach().cpu(),
                        normalization_scale_xyz=batch["normalization_scale_xyz"][i]
                        .detach()
                        .cpu(),
                        normalization_shift=batch["normalization_shift"][i]
                        .detach()
                        .cpu(),
                        tooth_mask=batch["tooth_mask"][i].detach().cpu().bool(),
                        tooth_label_ids=tooth_label_ids_i,
                    )
                    save_revision_payload(
                        revision_json_dir / _sanitize_case_path(case_id),
                        revision_payload,
                    )
                exported_cases += 1

    summary = {
        "mode": "real" if cfg.dataset.use_real_data else "synthetic",
        "output_space": output_space,
        "export_revision_json": bool(export_revision_json),
        "revision_json_dir": str(revision_json_dir) if export_revision_json else None,
        "single_batch": bool(args.single_batch),
        "processed_batches": int(processed_batches),
        "exported_cases": int(exported_cases),
        "output_dir": str(output_dir),
        "case_json_dir": str(case_json_dir),
        "use_train_snapshot": bool(cfg.runtime.use_train_snapshot),
        "snapshot_meta": snapshot_meta,
        "checkpoint_meta": checkpoint_meta,
        "case_split_meta": case_split_meta,
    }
    _save_json(output_dir / "summary.json", summary)

    print(
        f"[done] processed_batches={processed_batches} exported_cases={exported_cases}"
    )
    print(f"[done] summary={output_dir / 'summary.json'}")


if __name__ == "__main__":
    main()


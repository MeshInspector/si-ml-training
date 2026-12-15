from __future__ import annotations

import csv
import json
import platform
from datetime import datetime
import math
from pathlib import Path
from typing import Any, Dict, Mapping, MutableMapping, Optional

import torch
from torch import nn

from .config import TrainingConfig


class RunLogger:
    """
    File logger for one training run.

    The logger is responsible for:
    - Creating run-specific log/checkpoint directories.
    - Writing startup metadata.
    - Appending epoch metrics to JSONL and CSV.
    - Saving checkpoints (`best.pt`, `last.pt`) scoped by run id.
    - Writing final run summary.

    This class keeps all training I/O in one place so `train.py` can focus
    on optimization logic.
    """

    _BASE_CSV_FIELDS = [
        "epoch",
        "timestamp",
        "train_loss_total",
        "train_loss_rot",
        "train_loss_trans",
        "train_rot_err_deg_mean",
        "train_center_err_mm_mean",
        "train_non_id_rot_err_deg_mean",
        "train_non_id_center_err_mm_mean",
        "train_non_id_rot_err_deg_p90",
        "train_non_id_center_err_mm_p90",
        "train_non_id_tooth_count",
        "train_non_id_tooth_fraction",
        "train_task_score",
        "train_task_score_2",
        "val_loss_total",
        "val_loss_rot",
        "val_loss_trans",
        "val_rot_err_deg_mean",
        "val_center_err_mm_mean",
        "val_non_id_rot_err_deg_mean",
        "val_non_id_center_err_mm_mean",
        "val_non_id_rot_err_deg_p90",
        "val_non_id_center_err_mm_p90",
        "val_non_id_tooth_count",
        "val_non_id_tooth_fraction",
        "val_task_score",
        "val_task_score_2",
        "val_cross_jaw_global_min_dist_mm_p10",
        "val_cross_jaw_global_min_dist_mm_mean",
        "val_cross_jaw_topk_mean_nn_mm_mean",
        "val_inter_arch_collision_rate",
        "val_inter_arch_collision_case_count",
        "val_inter_arch_collision_eval_count",
        "learning_rate",
        "epoch_wall_time_sec",
        "epoch_wall_time_human",
        "epoch_cpu_time_sec",
        "epoch_cpu_time_human",
        "cuda_mem_allocated_mb",
        "cuda_mem_reserved_mb",
        "cuda_max_mem_allocated_mb",
        "cuda_max_mem_reserved_mb",
    ]

    def __init__(
        self,
        train_cfg: TrainingConfig,
        model: nn.Module,
        device: torch.device,
        loss_kwargs: Mapping[str, Any],
        config_snapshot: Optional[Mapping[str, Any]] = None,
    ) -> None:
        """
        Initialize logger state and create log files.

        Args:
            train_cfg: Training loop configuration.
            model: Model instance (for parameter counts).
            device: Runtime torch device.
            loss_kwargs: Active loss configuration dictionary.
            config_snapshot: Optional full config payload to persist.
        """
        self.train_cfg = train_cfg
        self.model = model
        self.device = device
        self.loss_kwargs = dict(loss_kwargs)
        self.config_snapshot = (
            dict(config_snapshot) if config_snapshot is not None else None
        )

        # logger.py lives in `engine/`, so module root is one level up.
        self.module_root = Path(__file__).resolve().parent.parent
        self.run_id = train_cfg.run_name or datetime.now().strftime("%Y%m%d_%H%M%S")
        self.started_at = self._now_str()
        self.run_dir = self._resolve_run_dir(train_cfg.log_dir)
        self.ckpt_dir = self._resolve_checkpoint_dir(train_cfg.checkpoint_dir)

        self.epoch_jsonl_path = self.run_dir / "epoch_metrics.jsonl"
        self.epoch_csv_path = self.run_dir / "epoch_metrics.csv"
        self.config_path = self.run_dir / "config_snapshot.json"
        self.summary_path = self.run_dir / "summary.json"
        self.case_split_path = self.run_dir / "case_split.json"
        self.training_case_split_path = self.run_dir / "training_case_split.json"
        self._csv_fields = self._build_csv_fields()

        self._write_startup_payload()
        self._init_epoch_files()

    def _build_csv_fields(self) -> list[str]:
        """
        Build CSV columns dynamically based on enabled auxiliary losses.

        Collision and pointwise columns are added only when those branches can
        actually be computed during training.
        """
        fields = list(self._BASE_CSV_FIELDS)

        use_pointwise = bool(self.loss_kwargs.get("use_pointwise", False))
        pointwise_target_cfg = self.train_cfg.pointwise_target_weight
        enable_pointwise = (
            use_pointwise
            and (pointwise_target_cfg is not None)
            and (float(pointwise_target_cfg) > 0.0)
        )
        enable_collision = float(self.loss_kwargs.get("w_collision", 0.0)) > 0.0

        if enable_collision:
            fields.extend(["train_loss_collision", "val_loss_collision"])
        if enable_pointwise:
            fields.extend(["train_loss_pointwise", "val_loss_pointwise"])
        return fields

    def _build_effective_pointwise_policy(self) -> Dict[str, Any]:
        """
        Build explicit pointwise-loss policy description for config snapshot.

        Returns:
            Dictionary describing how effective pointwise weight is resolved:
            - source: always `training.pointwise_target_weight`
            - enabled: whether pointwise can become non-zero
            - target_weight: final target weight after warmup
            - warmup_start/warmup_epochs: warmup schedule params
        """
        target_cfg = self.train_cfg.pointwise_target_weight
        target_weight = 0.0 if target_cfg is None else float(target_cfg)
        use_pointwise = bool(self.loss_kwargs.get("use_pointwise", False))
        return {
            "enabled_by_loss_flag": use_pointwise,
            "source": "training.pointwise_target_weight",
            "enabled": bool(use_pointwise and target_weight > 0.0),
            "target_weight": float(target_weight),
            "warmup_start": int(self.train_cfg.pointwise_warmup_start),
            "warmup_epochs": int(self.train_cfg.pointwise_warmup_epochs),
            "ignored_by_disabled_flag": bool(
                (not use_pointwise) and target_weight > 0.0
            ),
        }

    def _resolve_run_dir(self, log_dir: str) -> Path:
        """
        Resolve run log directory.

        Relative paths are anchored to module root for reproducibility.
        """
        root = Path(log_dir)
        if not root.is_absolute():
            root = self.module_root / root
        run_dir = root / self.run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir

    def _resolve_checkpoint_dir(self, checkpoint_dir: str) -> Path:
        """
        Resolve run checkpoint directory.

        Relative paths are anchored to module root and scoped by `run_id`.
        """
        root = Path(checkpoint_dir)
        if not root.is_absolute():
            root = self.module_root / root
        ckpt_dir = root / self.run_id
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        return ckpt_dir

    @staticmethod
    def _now_str() -> str:
        """
        Return current local timestamp in a compact human-readable format.

        Format: `YYYY-MM-DD HH:MM:SS`
        """
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    @staticmethod
    def _format_duration_human(seconds: float) -> str:
        """
        Convert seconds into `HH:MM:SS` format.

        Args:
            seconds: Duration in seconds.

        Returns:
            Human-readable duration string.
        """
        total_sec = int(round(max(seconds, 0.0)))
        hours = total_sec // 3600
        rem = total_sec % 3600
        minutes = rem // 60
        secs = rem % 60
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"

    @staticmethod
    def _json_default(value: Any) -> Any:
        """
        Convert non-JSON-native values into serializable representations.

        Args:
            value: Arbitrary value encountered during JSON serialization.

        Returns:
            JSON-friendly representation.
        """
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, torch.device):
            return str(value)
        if torch.is_tensor(value):
            if value.ndim == 0:
                return float(value.detach().cpu())
            return value.detach().cpu().tolist()
        return str(value)

    def _build_system_info(self) -> Dict[str, Any]:
        """
        Collect static environment metadata for startup log.

        Returns:
            Dictionary with Python/platform/Torch/device information.
        """
        info: Dict[str, Any] = {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "torch_version": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "device": str(self.device),
        }
        if self.device.type == "cuda" and torch.cuda.is_available():
            try:
                dev_index = (
                    self.device.index
                    if self.device.index is not None
                    else torch.cuda.current_device()
                )
                props = torch.cuda.get_device_properties(dev_index)
                info.update(
                    {
                        "cuda_device_name": props.name,
                        "cuda_total_memory_mb": round(
                            props.total_memory / (1024**2), 2
                        ),
                    }
                )
            except Exception as exc:
                info["cuda_info_error"] = repr(exc)
        return info

    @staticmethod
    def _count_model_params(model: nn.Module) -> Dict[str, int]:
        """
        Count total/trainable/frozen model parameters.

        Args:
            model: Model instance to inspect.

        Returns:
            Dictionary with total/trainable/frozen parameter counts.
        """
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        return {
            "total_params": int(total),
            "trainable_params": int(trainable),
            "frozen_params": int(total - trainable),
        }

    def _write_startup_payload(self) -> None:
        """
        Write run startup metadata to `config_snapshot.json`.

        The file combines static environment info, model parameter counts,
        training config, active loss config, and optional full config snapshot.
        """
        payload: Dict[str, Any] = {
            "created_at": self.started_at,
            "system": self._build_system_info(),
            "model": {
                "class_name": self.model.__class__.__name__,
                **self._count_model_params(self.model),
            },
            "training_config": dict(self.train_cfg.__dict__),
            "loss_kwargs": dict(self.loss_kwargs),
            "effective_pointwise_policy": self._build_effective_pointwise_policy(),
        }
        if self.config_snapshot is not None:
            payload["config_snapshot"] = dict(self.config_snapshot)
        with self.config_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, default=self._json_default)

    def _init_epoch_files(self) -> None:
        """
        Initialize epoch files (CSV header and empty JSONL).
        """
        with self.epoch_csv_path.open("w", encoding="utf-8", newline="") as f_csv:
            writer = csv.DictWriter(f_csv, fieldnames=self._csv_fields)
            writer.writeheader()
        with self.epoch_jsonl_path.open("w", encoding="utf-8") as f_jsonl:
            f_jsonl.write("")

    def write_case_split(
        self,
        train_case_ids: list[str],
        val_case_ids: list[str],
        split_source: str = "internal",
        data_root: Optional[str] = None,
        case_id_base: str = "relative_to_data_root",
    ) -> None:
        """
        Write explicit train/val case ids into a dedicated file.

        This keeps long split lists separate from `summary.json` and
        `config_snapshot.json` when the dataset contains many cases.

        Args:
            train_case_ids: Case ids used for training split.
            val_case_ids: Case ids used for validation split.
            split_source: Split generation source (`internal|external`).
            data_root: Resolved dataset root used for this run.
            case_id_base: Case id convention description.
        """
        payload = {
            "schema_version": "training_case_split.v1",
            "created_at": self._now_str(),
            "split_source": str(split_source),
            "data_root": str(data_root) if data_root is not None else None,
            "case_id_base": str(case_id_base),
            "train_count": int(len(train_case_ids)),
            "val_count": int(len(val_case_ids)),
            "train_case_ids": list(train_case_ids),
            "val_case_ids": list(val_case_ids),
        }
        with self.case_split_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, default=self._json_default)
        with self.training_case_split_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, default=self._json_default)

    def log_epoch(
        self,
        epoch: int,
        train_metrics: Mapping[str, float],
        val_metrics: Optional[Mapping[str, float]],
        learning_rate: float,
        system_metrics: Mapping[str, float],
    ) -> None:
        """
        Append one epoch record to JSONL and CSV.

        Args:
            epoch: Epoch index (1-based).
            train_metrics: Aggregated train losses.
            val_metrics: Aggregated validation losses or None.
            learning_rate: Current optimizer learning rate.
            system_metrics: Per-epoch runtime metrics.
        """
        timestamp = self._now_str()
        epoch_wall_time_sec = float(system_metrics.get("epoch_wall_time_sec", 0.0))
        epoch_cpu_time_sec = float(system_metrics.get("epoch_cpu_time_sec", 0.0))
        epoch_wall_time_human = self._format_duration_human(epoch_wall_time_sec)
        epoch_cpu_time_human = self._format_duration_human(epoch_cpu_time_sec)
        val_dict = dict(val_metrics) if val_metrics is not None else {}

        jsonl_record = {
            "timestamp": timestamp,
            "epoch": int(epoch),
            "train": dict(train_metrics),
            "val": val_dict,
            "learning_rate": float(learning_rate),
            "system": dict(system_metrics),
            "time_human": {
                "epoch_wall_time": epoch_wall_time_human,
                "epoch_cpu_time": epoch_cpu_time_human,
            },
        }
        with self.epoch_jsonl_path.open("a", encoding="utf-8") as f_jsonl:
            f_jsonl.write(json.dumps(jsonl_record, default=self._json_default) + "\n")

        csv_row: Dict[str, Any] = {
            "epoch": int(epoch),
            "timestamp": timestamp,
            "train_loss_total": train_metrics.get("loss_total"),
            "train_loss_rot": train_metrics.get("loss_rot"),
            "train_loss_trans": train_metrics.get("loss_trans"),
            "train_rot_err_deg_mean": train_metrics.get("rot_err_deg_mean"),
            "train_center_err_mm_mean": train_metrics.get("center_err_mm_mean"),
            "train_non_id_rot_err_deg_mean": train_metrics.get(
                "non_id_rot_err_deg_mean"
            ),
            "train_non_id_center_err_mm_mean": train_metrics.get(
                "non_id_center_err_mm_mean"
            ),
            "train_non_id_rot_err_deg_p90": train_metrics.get("non_id_rot_err_deg_p90"),
            "train_non_id_center_err_mm_p90": train_metrics.get(
                "non_id_center_err_mm_p90"
            ),
            "train_non_id_tooth_count": train_metrics.get("non_id_tooth_count"),
            "train_non_id_tooth_fraction": train_metrics.get("non_id_tooth_fraction"),
            "train_task_score": train_metrics.get("task_score"),
            "train_task_score_2": train_metrics.get("task_score_2"),
            "val_loss_total": val_dict.get("loss_total"),
            "val_loss_rot": val_dict.get("loss_rot"),
            "val_loss_trans": val_dict.get("loss_trans"),
            "val_rot_err_deg_mean": val_dict.get("rot_err_deg_mean"),
            "val_center_err_mm_mean": val_dict.get("center_err_mm_mean"),
            "val_non_id_rot_err_deg_mean": val_dict.get("val_non_id_rot_err_deg_mean"),
            "val_non_id_center_err_mm_mean": val_dict.get(
                "val_non_id_center_err_mm_mean"
            ),
            "val_non_id_rot_err_deg_p90": val_dict.get("val_non_id_rot_err_deg_p90"),
            "val_non_id_center_err_mm_p90": val_dict.get(
                "val_non_id_center_err_mm_p90"
            ),
            "val_non_id_tooth_count": val_dict.get("val_non_id_tooth_count"),
            "val_non_id_tooth_fraction": val_dict.get("val_non_id_tooth_fraction"),
            "val_task_score": val_dict.get("val_task_score"),
            "val_task_score_2": val_dict.get("val_task_score_2"),
            "val_cross_jaw_global_min_dist_mm_p10": val_dict.get(
                "val_cross_jaw_global_min_dist_mm_p10"
            ),
            "val_cross_jaw_global_min_dist_mm_mean": val_dict.get(
                "val_cross_jaw_global_min_dist_mm_mean"
            ),
            "val_cross_jaw_topk_mean_nn_mm_mean": val_dict.get(
                "val_cross_jaw_topk_mean_nn_mm_mean"
            ),
            "val_inter_arch_collision_rate": val_dict.get(
                "val_inter_arch_collision_rate"
            ),
            "val_inter_arch_collision_case_count": val_dict.get(
                "val_inter_arch_collision_case_count"
            ),
            "val_inter_arch_collision_eval_count": val_dict.get(
                "val_inter_arch_collision_eval_count"
            ),
            "learning_rate": float(learning_rate),
            "epoch_wall_time_sec": epoch_wall_time_sec,
            "epoch_wall_time_human": epoch_wall_time_human,
            "epoch_cpu_time_sec": epoch_cpu_time_sec,
            "epoch_cpu_time_human": epoch_cpu_time_human,
            "cuda_mem_allocated_mb": system_metrics.get("cuda_mem_allocated_mb"),
            "cuda_mem_reserved_mb": system_metrics.get("cuda_mem_reserved_mb"),
            "cuda_max_mem_allocated_mb": system_metrics.get(
                "cuda_max_mem_allocated_mb"
            ),
            "cuda_max_mem_reserved_mb": system_metrics.get("cuda_max_mem_reserved_mb"),
        }
        if "loss_collision" in train_metrics or "loss_collision" in val_dict:
            csv_row["train_loss_collision"] = train_metrics.get("loss_collision")
            csv_row["val_loss_collision"] = val_dict.get("loss_collision")
        if "loss_pointwise" in train_metrics or "loss_pointwise" in val_dict:
            csv_row["train_loss_pointwise"] = train_metrics.get("loss_pointwise")
            csv_row["val_loss_pointwise"] = val_dict.get("loss_pointwise")
        with self.epoch_csv_path.open("a", encoding="utf-8", newline="") as f_csv:
            writer = csv.DictWriter(f_csv, fieldnames=self._csv_fields)
            writer.writerow(csv_row)

    @staticmethod
    def _extract_series(
        history_split: list[Mapping[str, Any]], key: str
    ) -> list[float]:
        """
        Extract one loss series from train/val history.

        Args:
            history_split: List of per-epoch metric dictionaries.
            key: Metric key such as `loss_total`.

        Returns:
            List of float values; missing entries are `nan`.
        """
        series: list[float] = []
        for row in history_split:
            if key in row and row[key] is not None:
                series.append(float(row[key]))
            else:
                series.append(float("nan"))
        return series

    def _save_loss_plot(self, history: Mapping[str, Any]) -> Optional[Path]:
        """
        Save loss curves plot for quick visual inspection.

        The method generates `loss_curves.png` in run directory. If matplotlib
        is not installed, the plot is skipped.

        Args:
            history: History mapping with keys `train` and `val`.

        Returns:
            Path to saved PNG or `None` when plotting is unavailable.

        Notes:
            Validation history may contain empty dicts for epochs where
            validation was skipped; these are rendered as `nan` gaps.
        """
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except Exception:
            return None

        train_hist = list(history.get("train", []))
        val_hist = list(history.get("val", []))
        if len(train_hist) == 0:
            return None

        epochs = list(range(1, len(train_hist) + 1))
        val_epochs = list(range(1, len(val_hist) + 1))

        train_total = self._extract_series(train_hist, "loss_total")
        train_rot = self._extract_series(train_hist, "loss_rot")
        train_trans = self._extract_series(train_hist, "loss_trans")
        train_collision = self._extract_series(train_hist, "loss_collision")
        train_pointwise = self._extract_series(train_hist, "loss_pointwise")

        val_total = self._extract_series(val_hist, "loss_total")
        val_rot = self._extract_series(val_hist, "loss_rot")
        val_trans = self._extract_series(val_hist, "loss_trans")
        val_collision = self._extract_series(val_hist, "loss_collision")
        val_pointwise = self._extract_series(val_hist, "loss_pointwise")

        fig, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=130)
        ax_total, ax_rot, ax_trans, ax_extra = axes.ravel()

        ax_total.plot(epochs, train_total, label="train", linewidth=1.8)
        if any(not math.isnan(v) for v in val_total):
            ax_total.plot(val_epochs, val_total, label="val", linewidth=1.8)
        ax_total.set_title("Total Loss")
        ax_total.set_xlabel("Epoch")
        ax_total.set_ylabel("Loss")
        ax_total.grid(alpha=0.25)
        ax_total.legend()

        ax_rot.plot(epochs, train_rot, label="train", linewidth=1.8)
        if any(not math.isnan(v) for v in val_rot):
            ax_rot.plot(val_epochs, val_rot, label="val", linewidth=1.8)
        ax_rot.set_title("Rotation Loss")
        ax_rot.set_xlabel("Epoch")
        ax_rot.grid(alpha=0.25)
        ax_rot.legend()

        ax_trans.plot(epochs, train_trans, label="train", linewidth=1.8)
        if any(not math.isnan(v) for v in val_trans):
            ax_trans.plot(val_epochs, val_trans, label="val", linewidth=1.8)
        ax_trans.set_title("Translation Loss")
        ax_trans.set_xlabel("Epoch")
        ax_trans.grid(alpha=0.25)
        ax_trans.legend()

        has_aux = False
        if any(not math.isnan(v) for v in train_collision):
            ax_extra.plot(
                epochs, train_collision, label="train_collision", linewidth=1.8
            )
            has_aux = True
        if any(not math.isnan(v) for v in train_pointwise):
            ax_extra.plot(
                epochs, train_pointwise, label="train_pointwise", linewidth=1.8
            )
            has_aux = True
        if any(not math.isnan(v) for v in val_collision):
            ax_extra.plot(
                val_epochs, val_collision, label="val_collision", linewidth=1.8
            )
            has_aux = True
        if any(not math.isnan(v) for v in val_pointwise):
            ax_extra.plot(
                val_epochs, val_pointwise, label="val_pointwise", linewidth=1.8
            )
            has_aux = True
        ax_extra.set_title(
            "Auxiliary Losses" if has_aux else "Auxiliary Losses (disabled)"
        )
        ax_extra.set_xlabel("Epoch")
        ax_extra.grid(alpha=0.25)
        if has_aux:
            ax_extra.legend()

        fig.suptitle(f"Loss Curves (run: {self.run_id})", fontsize=12)
        fig.tight_layout()

        plot_path = self.run_dir / "loss_curves.png"
        fig.savefig(plot_path, bbox_inches="tight")
        plt.close(fig)
        return plot_path

    def save_checkpoint(
        self,
        name: str,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        best_val_loss: float,
        history: Mapping[str, Any],
    ) -> Path:
        """
        Save one checkpoint file under run-specific checkpoint directory.

        Args:
            name: Checkpoint stem name, e.g. `"best"` or `"last"`.
            model: Model to serialize.
            optimizer: Optimizer state to serialize.
            epoch: Current epoch index (1-based).
            best_val_loss: Best validation loss seen so far.
            history: Current training history object.

        Returns:
            Full path to saved checkpoint file.
        """
        path = self.ckpt_dir / f"{name}.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "epoch": int(epoch),
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_loss": float(best_val_loss),
                "history": dict(history),
            },
            path,
        )
        return path

    def write_summary(
        self,
        best_val_loss: float,
        best_val_epoch: Optional[int],
        best_checkpoint: Optional[Path],
        best_task_score: float,
        best_task_epoch: Optional[int],
        best_task_checkpoint: Optional[Path],
        best_task_metrics: Optional[Mapping[str, float]],
        best_task_2_score: float,
        best_task_2_epoch: Optional[int],
        best_task_2_checkpoint: Optional[Path],
        best_task_2_metrics: Optional[Mapping[str, float]],
        best_task_3_score: float,
        best_task_3_epoch: Optional[int],
        best_task_3_checkpoint: Optional[Path],
        best_task_3_metrics: Optional[Mapping[str, float]],
        last_checkpoint: Optional[Path],
        history: Mapping[str, Any],
        start_at: str,
        total_training_time_sec: float,
        avg_epoch_time_sec: float,
        stop_reason: str = "completed",
        stopped_epoch: Optional[int] = None,
        error_message: Optional[str] = None,
    ) -> None:
        """
        Write final summary JSON for the run.

        Args:
            best_val_loss: Best validation loss value.
            best_val_epoch: Epoch index where best validation loss was observed.
                `None` when validation did not run or never improved.
            best_checkpoint: Path to best checkpoint or None.
            best_task_score: Best validation task score value.
            best_task_epoch: Epoch index where best task score was observed.
            best_task_checkpoint: Path to best_task checkpoint or None.
            best_task_metrics: Snapshot of non-identity metrics at best task epoch.
            last_checkpoint: Path to last checkpoint or None.
            history: Full train/val history.
            start_at: Human-readable run start timestamp.
            total_training_time_sec: Full `fit(...)` wall-clock duration.
            avg_epoch_time_sec: Mean wall-clock duration per epoch.
            stop_reason: Training finish reason:
                - `completed`
                - `early_stopping`
                - `keyboard_interrupt`
                - `exception`
            stopped_epoch: Last fully completed epoch index.
            error_message: Optional exception string for abnormal stop.

        Notes:
            `summary.json` is written even for graceful interruption paths
            (`KeyboardInterrupt`, handled `SIGTERM`/`SIGHUP` in CLI entrypoint).
        """
        loss_plot_path = self._save_loss_plot(history)
        total_human = self._format_duration_human(total_training_time_sec)
        avg_human = self._format_duration_human(avg_epoch_time_sec)
        aug_stats_path = self.run_dir / "aug_stats.json"
        aug_keys = (
            "target_aug_attempted",
            "target_aug_succeeded",
            "target_aug_failed_collision",
            "target_aug_failed_arch",
            "target_aug_arch_clamped",
            "target_aug_fallback_to_original",
        )
        aug_stats = {key: 0.0 for key in aug_keys}
        for row in dict(history).get("train", []) or []:
            if not isinstance(row, Mapping):
                continue
            for key in aug_keys:
                try:
                    aug_stats[key] += float(row.get(key, 0.0))
                except Exception:
                    pass
        attempted = max(float(aug_stats["target_aug_attempted"]), 1.0)
        aug_stats["target_aug_effective_rate"] = float(
            aug_stats["target_aug_succeeded"] / attempted
        )
        with aug_stats_path.open("w", encoding="utf-8") as f:
            json.dump(aug_stats, f, indent=2, default=self._json_default)
        summary_payload = {
            "start_at": str(start_at),
            "finished_at": self._now_str(),
            "best_val_loss": float(best_val_loss),
            "best_val_epoch": (
                int(best_val_epoch) if best_val_epoch is not None else None
            ),
            "stop_reason": str(stop_reason),
            "stopped_epoch": int(stopped_epoch) if stopped_epoch is not None else None,
            "error_message": str(error_message) if error_message else None,
            "total_training_time_human": total_human,
            "avg_epoch_time_human": avg_human,
            "best_checkpoint": (
                str(best_checkpoint) if best_checkpoint is not None else None
            ),
            "best_task_score": (
                float(best_task_score)
                if math.isfinite(float(best_task_score))
                else None
            ),
            "best_task_epoch": (
                int(best_task_epoch) if best_task_epoch is not None else None
            ),
            "best_task_checkpoint": (
                str(best_task_checkpoint) if best_task_checkpoint is not None else None
            ),
            "best_task_metrics": (
                dict(best_task_metrics) if best_task_metrics is not None else None
            ),
            "best_task_2_score": (
                float(best_task_2_score)
                if math.isfinite(float(best_task_2_score))
                else None
            ),
            "best_task_2_epoch": (
                int(best_task_2_epoch) if best_task_2_epoch is not None else None
            ),
            "best_task_2_checkpoint": (
                str(best_task_2_checkpoint)
                if best_task_2_checkpoint is not None
                else None
            ),
            "best_task_2_metrics": (
                dict(best_task_2_metrics)
                if best_task_2_metrics is not None
                else None
            ),
            "best_task_3_score": (
                float(best_task_3_score)
                if math.isfinite(float(best_task_3_score))
                else None
            ),
            "best_task_3_epoch": (
                int(best_task_3_epoch) if best_task_3_epoch is not None else None
            ),
            "best_task_3_checkpoint": (
                str(best_task_3_checkpoint)
                if best_task_3_checkpoint is not None
                else None
            ),
            "best_task_3_metrics": (
                dict(best_task_3_metrics)
                if best_task_3_metrics is not None
                else None
            ),
            "last_checkpoint": (
                str(last_checkpoint) if last_checkpoint is not None else None
            ),
            "history": dict(history),
            "log_files": {
                "config_snapshot_json": str(self.config_path),
                "epoch_metrics_jsonl": str(self.epoch_jsonl_path),
                "epoch_metrics_csv": str(self.epoch_csv_path),
                "summary_json": str(self.summary_path),
                "loss_curves_png": (
                    str(loss_plot_path) if loss_plot_path is not None else None
                ),
                "aug_stats_json": str(aug_stats_path),
                "case_split_json": (
                    str(self.case_split_path) if self.case_split_path.exists() else None
                ),
                "training_case_split_json": (
                    str(self.training_case_split_path)
                    if self.training_case_split_path.exists()
                    else None
                ),
            },
        }
        with self.summary_path.open("w", encoding="utf-8") as f:
            json.dump(summary_payload, f, indent=2, default=self._json_default)

    def build_result(
        self,
        history: Mapping[str, Any],
        best_val_loss: float,
        best_val_epoch: Optional[int],
        best_checkpoint: Optional[Path],
        best_task_score: float,
        best_task_epoch: Optional[int],
        best_task_checkpoint: Optional[Path],
        best_task_metrics: Optional[Mapping[str, float]],
        best_task_2_score: float,
        best_task_2_epoch: Optional[int],
        best_task_2_checkpoint: Optional[Path],
        best_task_2_metrics: Optional[Mapping[str, float]],
        best_task_3_score: float,
        best_task_3_epoch: Optional[int],
        best_task_3_checkpoint: Optional[Path],
        best_task_3_metrics: Optional[Mapping[str, float]],
        last_checkpoint: Optional[Path],
        start_at: str,
        total_training_time_sec: float,
        avg_epoch_time_sec: float,
        stop_reason: str = "completed",
        stopped_epoch: Optional[int] = None,
        error_message: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Build return dictionary for `fit(...)`.

        Args:
            history: Full history object.
            best_val_loss: Best validation loss.
            best_val_epoch: Epoch index where best validation was achieved.
            best_checkpoint: Best checkpoint path.
            best_task_score: Best task score.
            best_task_epoch: Epoch index where best task score was achieved.
            best_task_checkpoint: Best-task checkpoint path.
            best_task_metrics: Non-identity metric snapshot at best task epoch.
            last_checkpoint: Last checkpoint path.
            start_at: Human-readable run start timestamp.
            total_training_time_sec: Full `fit(...)` wall-clock duration.
            avg_epoch_time_sec: Mean wall-clock duration per epoch.
            stop_reason: Finish reason (`completed`, `early_stopping`, `keyboard_interrupt`, `exception`).
            stopped_epoch: Last fully completed epoch.
            error_message: Optional exception string.

        Returns:
            Dictionary with run outputs and paths.

        Notes:
            This is the in-memory companion of `summary.json`: same core fields,
            but returned directly to the caller for CLI printing or scripting.
        """
        return {
            "history": dict(history),
            "best_val_loss": float(best_val_loss),
            "best_val_epoch": (
                int(best_val_epoch) if best_val_epoch is not None else None
            ),
            "best_checkpoint": (
                str(best_checkpoint) if best_checkpoint is not None else None
            ),
            "best_task_score": (
                float(best_task_score)
                if math.isfinite(float(best_task_score))
                else None
            ),
            "best_task_epoch": (
                int(best_task_epoch) if best_task_epoch is not None else None
            ),
            "best_task_checkpoint": (
                str(best_task_checkpoint) if best_task_checkpoint is not None else None
            ),
            "best_task_metrics": (
                dict(best_task_metrics) if best_task_metrics is not None else None
            ),
            "best_task_2_score": (
                float(best_task_2_score)
                if math.isfinite(float(best_task_2_score))
                else None
            ),
            "best_task_2_epoch": (
                int(best_task_2_epoch) if best_task_2_epoch is not None else None
            ),
            "best_task_2_checkpoint": (
                str(best_task_2_checkpoint)
                if best_task_2_checkpoint is not None
                else None
            ),
            "best_task_2_metrics": (
                dict(best_task_2_metrics)
                if best_task_2_metrics is not None
                else None
            ),
            "best_task_3_score": (
                float(best_task_3_score)
                if math.isfinite(float(best_task_3_score))
                else None
            ),
            "best_task_3_epoch": (
                int(best_task_3_epoch) if best_task_3_epoch is not None else None
            ),
            "best_task_3_checkpoint": (
                str(best_task_3_checkpoint)
                if best_task_3_checkpoint is not None
                else None
            ),
            "best_task_3_metrics": (
                dict(best_task_3_metrics)
                if best_task_3_metrics is not None
                else None
            ),
            "last_checkpoint": (
                str(last_checkpoint) if last_checkpoint is not None else None
            ),
            "start_at": str(start_at),
            "stop_reason": str(stop_reason),
            "stopped_epoch": int(stopped_epoch) if stopped_epoch is not None else None,
            "error_message": str(error_message) if error_message else None,
            "total_training_time_human": self._format_duration_human(
                total_training_time_sec
            ),
            "avg_epoch_time_human": self._format_duration_human(avg_epoch_time_sec),
            "run_dir": str(self.run_dir),
            "epoch_metrics_jsonl": str(self.epoch_jsonl_path),
            "epoch_metrics_csv": str(self.epoch_csv_path),
            "config_snapshot_json": str(self.config_path),
            "summary_json": str(self.summary_path),
            "case_split_json": (
                str(self.case_split_path) if self.case_split_path.exists() else None
            ),
            "training_case_split_json": (
                str(self.training_case_split_path)
                if self.training_case_split_path.exists()
                else None
            ),
        }

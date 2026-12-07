from __future__ import annotations

import csv
import gzip
import json
import re
import subprocess
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from net_complexity.models.feature_selection import get_gumbel_modules

from .channel_history import CHANNEL_HISTORY_FIELDNAMES, resolve_channel_history_collector


def _slugify(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    slug = slug.strip("._-")
    return slug or "run"


def _filter_channel_metrics(metrics: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in metrics.items()
        if ".channel_" not in str(key)
    }


class RunHistory:
    def __init__(self, config: DictConfig):
        self.config = config
        self.repo_root = Path(__file__).resolve().parents[3]
        self.started_at = datetime.now()
        self.history_records: list[dict[str, Any]] = []
        self.batch_records: list[dict[str, Any]] = []
        self.global_batch_step = 0
        self.stage_batch_steps: dict[str, int] = {}
        self.best_metric_name: str | None = None
        self.best_metric_value: float | None = None
        self.best_epoch: int | None = None
        self.last_train_metrics: dict[str, Any] = {}
        self.last_valid_metrics: dict[str, Any] = {}
        self.best_valid_metrics: dict[str, Any] = {}
        self.runtime_metadata: dict[str, Any] = {}
        self.epoch_pass_counts: dict[int, int] = {}

        resolved_config = OmegaConf.to_container(config, resolve=True)
        run_name = "run"
        if isinstance(resolved_config, dict):
            run_name = (
                resolved_config.get("mlflow", {}).get("run_name")
                or resolved_config.get("run_history", {}).get("run_name")
                or run_name
            )

        run_history_cfg = getattr(config, "run_history", None)
        root_dir = self.repo_root / "outputs" / "runs"
        if run_history_cfg is not None and getattr(run_history_cfg, "root_dir", None):
            configured_root = Path(str(run_history_cfg.root_dir))
            root_dir = configured_root if configured_root.is_absolute() else self.repo_root / configured_root

        use_hydra_output_dir = True
        if run_history_cfg is not None and getattr(run_history_cfg, "use_hydra_output_dir", None) is not None:
            use_hydra_output_dir = bool(run_history_cfg.use_hydra_output_dir)

        timestamp = self.started_at.strftime("%Y%m%d_%H%M%S")
        self.run_name = str(run_name)
        hydra_output_dir = self._resolve_hydra_output_dir() if use_hydra_output_dir else None
        if hydra_output_dir is not None:
            self.run_dir = hydra_output_dir
            self.run_dir.mkdir(parents=True, exist_ok=True)
            self.run_id = self.run_dir.name
        else:
            self.run_id = f"{timestamp}_{_slugify(self.run_name)}"
            self.run_dir = self._make_unique_dir(root_dir, self.run_id)
        self.checkpoints_dir = self.run_dir / "checkpoints"
        self.history_path = self.run_dir / "history.csv"
        self.batch_history_path = self.run_dir / "batch_history.csv"
        self.channel_history_path = self.run_dir / "channel_history.csv.gz"
        self.gate_history_path = self.run_dir / "gate_history.jsonl.gz"
        self.summary_path = self.run_dir / "summary.json"
        self.config_path = self.run_dir / "config_resolved.yaml"
        self.checkpoints_dir.mkdir(parents=True, exist_ok=False)
        self._history_fieldnames = ["epoch", "epoch_pass", "epoch_label"]
        self._batch_fieldnames = ["global_batch_step", "stage", "stage_batch_step", "epoch", "batch_in_epoch"]
        self._logged_gate_history_keys: set[tuple[int, str]] = set()

        self.channel_history_enabled = bool(
            getattr(run_history_cfg, "log_channel_history", False)
        )
        self.channel_history_collector = (
            resolve_channel_history_collector(config)
            if self.channel_history_enabled
            else None
        )
        self.gate_history_enabled = bool(
            getattr(run_history_cfg, "log_gate_history", False)
        )

        OmegaConf.save(config=OmegaConf.create(resolved_config), f=str(self.config_path))
        if self.channel_history_enabled:
            with gzip.open(self.channel_history_path, "wt", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=CHANNEL_HISTORY_FIELDNAMES)
                writer.writeheader()
        if self.gate_history_enabled:
            with gzip.open(self.gate_history_path, "wt", encoding="utf-8"):
                pass
        self._write_json(
            self.run_dir / "run_info.json",
            {
                "run_id": self.run_id,
                "run_name": self.run_name,
                "seed": getattr(config, "seed", None),
                "started_at": self.started_at.isoformat(timespec="seconds"),
                "run_dir": str(self.run_dir),
            },
        )

    def _resolve_hydra_output_dir(self) -> Path | None:
        if not HydraConfig.initialized():
            return None
        runtime_output_dir = getattr(HydraConfig.get().runtime, "output_dir", None)
        if runtime_output_dir is None:
            return None
        return Path(str(runtime_output_dir))

    def _make_unique_dir(self, root_dir: Path, base_name: str) -> Path:
        root_dir.mkdir(parents=True, exist_ok=True)
        candidate = root_dir / base_name
        suffix = 1
        while candidate.exists():
            candidate = root_dir / f"{base_name}_{suffix}"
            suffix += 1
        return candidate

    def _write_json(self, path: Path, payload: Mapping[str, Any]) -> None:
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    def _build_epoch_label(self, epoch: int, epoch_pass: int) -> str:
        return f"epoch_{int(epoch):03d}_pass_{int(epoch_pass):02d}"

    def _append_csv_record(self, path: Path, fieldnames: list[str], record: Mapping[str, Any]) -> None:
        needs_header = not path.exists() or path.stat().st_size == 0
        with path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            if needs_header:
                writer.writeheader()
            writer.writerow(record)

    def _relative_to_run_dir(self, path: Path) -> str:
        return str(path.relative_to(self.run_dir))

    def _existing_relative_to_run_dir(self, path: Path) -> str | None:
        if not path.exists():
            return None
        return self._relative_to_run_dir(path)

    def _build_provenance(self) -> dict[str, Any]:
        commit_hash = None
        git_dirty = None
        try:
            commit_hash = subprocess.run(
                ["git", "-C", str(self.repo_root), "rev-parse", "HEAD"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip() or None
        except Exception:
            commit_hash = None

        try:
            status_output = subprocess.run(
                ["git", "-C", str(self.repo_root), "status", "--porcelain"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout
            git_dirty = bool(status_output.strip())
        except Exception:
            git_dirty = None

        return {
            "git_commit": commit_hash,
            "git_dirty": git_dirty,
        }

    def set_runtime_metadata(self, metadata: Mapping[str, Any]) -> None:
        self.runtime_metadata = dict(metadata)

    def _to_cpu(self, value: Any) -> Any:
        if isinstance(value, torch.Tensor):
            return value.detach().cpu()
        if isinstance(value, dict):
            return {key: self._to_cpu(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self._to_cpu(item) for item in value]
        if isinstance(value, tuple):
            return tuple(self._to_cpu(item) for item in value)
        return value

    def _rewrite_history(self) -> None:
        if not self.history_records:
            return

        with self.history_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=self._history_fieldnames)
            writer.writeheader()
            writer.writerows(self.history_records)

    def _rewrite_batch_history(self) -> None:
        if not self.batch_records:
            return

        with self.batch_history_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=self._batch_fieldnames)
            writer.writeheader()
            writer.writerows(self.batch_records)

    def log_epoch(
        self,
        epoch: int,
        train_metrics: Mapping[str, Any],
        valid_metrics: Mapping[str, Any],
        extra_metrics: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        self.last_train_metrics = _filter_channel_metrics(train_metrics)
        self.last_valid_metrics = _filter_channel_metrics(valid_metrics)
        epoch = int(epoch)
        epoch_pass = int(self.epoch_pass_counts.get(epoch, 0))
        self.epoch_pass_counts[epoch] = epoch_pass + 1
        record = {
            "epoch": epoch,
            "epoch_pass": epoch_pass,
            "epoch_label": self._build_epoch_label(epoch, epoch_pass),
            **self.last_train_metrics,
            **self.last_valid_metrics,
            **dict(extra_metrics or {}),
        }
        self.history_records.append(record)
        schema_changed = False
        for key in record:
            if key not in self._history_fieldnames:
                self._history_fieldnames.append(key)
                schema_changed = True

        if schema_changed:
            self._rewrite_history()
        else:
            self._append_csv_record(self.history_path, self._history_fieldnames, record)
        return record

    def update_last_epoch(self, extra_metrics: Mapping[str, Any]) -> None:
        if not self.history_records:
            return
        self.history_records[-1].update(dict(extra_metrics))
        for key in self.history_records[-1]:
            if key not in self._history_fieldnames:
                self._history_fieldnames.append(key)
        self._rewrite_history()

    def log_batch(
        self,
        stage: str,
        epoch: int,
        batch_in_epoch: int,
        metrics: Mapping[str, Any],
    ) -> dict[str, Any]:
        stage = str(stage)
        self.global_batch_step += 1
        self.stage_batch_steps[stage] = self.stage_batch_steps.get(stage, 0) + 1

        record = {
            "global_batch_step": self.global_batch_step,
            "stage": stage,
            "stage_batch_step": self.stage_batch_steps[stage],
            "epoch": int(epoch),
            "batch_in_epoch": int(batch_in_epoch),
            **dict(metrics),
        }
        self.batch_records.append(record)
        schema_changed = False
        for key in record:
            if key not in self._batch_fieldnames:
                self._batch_fieldnames.append(key)
                schema_changed = True

        if schema_changed:
            self._rewrite_batch_history()
        else:
            self._append_csv_record(self.batch_history_path, self._batch_fieldnames, record)
        return record

    def resolve_monitor(self, valid_metrics: Mapping[str, Any]) -> tuple[str | None, str]:
        run_history_cfg = getattr(self.config, "run_history", None)
        monitor = None
        mode = "min"
        if run_history_cfg is not None:
            monitor = getattr(run_history_cfg, "monitor", None)
            mode = str(getattr(run_history_cfg, "mode", "min")).lower()

        if monitor is None:
            for candidate in ("valid_loss", "valid_ce_loss", "valid_accuracy"):
                if candidate in valid_metrics:
                    monitor = candidate
                    break

        return str(monitor) if monitor is not None else None, mode

    def should_update_best(self, epoch: int, valid_metrics: Mapping[str, Any]) -> bool:
        run_history_cfg = getattr(self.config, "run_history", None)
        if int(epoch) < int(getattr(run_history_cfg, "min_epoch", 1)):
            return False
        filtered_valid_metrics = _filter_channel_metrics(valid_metrics)
        monitor, mode = self.resolve_monitor(filtered_valid_metrics)
        if monitor is None:
            return False

        current_value = filtered_valid_metrics.get(monitor)
        if not isinstance(current_value, (int, float)):
            return False

        if mode not in {"min", "max"}:
            raise ValueError("run_history.mode must be either 'min' or 'max'.")

        if self.best_metric_value is None:
            improved = True
        elif mode == "min":
            improved = float(current_value) < self.best_metric_value
        else:
            improved = float(current_value) > self.best_metric_value

        secondary = OmegaConf.select(self.config, "run_history.secondary_monitor")
        if secondary and self.best_metric_value is not None and float(current_value) == self.best_metric_value:
            # Pilot selects accuracy first, then smaller sample-weighted CE.
            improved = float(filtered_valid_metrics[secondary]) < float(self.best_valid_metrics[secondary])
        if improved:
            self.best_metric_name = monitor
            self.best_metric_value = float(current_value)
            self.best_epoch = int(epoch)
            self.best_valid_metrics = filtered_valid_metrics

        return improved

    def log_channel_history(self, epoch: int, model: torch.nn.Module) -> int:
        if not self.channel_history_enabled or self.channel_history_collector is None:
            return 0

        rows = self.channel_history_collector.collect(model, epoch)
        if not rows:
            return 0

        with gzip.open(self.channel_history_path, "at", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=CHANNEL_HISTORY_FIELDNAMES)
            writer.writerows(rows)
        return len(rows)

    def log_gate_history(self, epoch: int, split: str, model: torch.nn.Module) -> int:
        if not self.gate_history_enabled:
            return 0

        snapshot_key = (int(epoch), str(split))
        if snapshot_key in self._logged_gate_history_keys:
            return 0

        gumbel_modules = get_gumbel_modules(model)
        if not gumbel_modules:
            return 0

        rows: list[dict[str, Any]] = []
        for layer_name, module in gumbel_modules.items():
            probs_tensor = module.get_selection_probs().detach().cpu()
            probs = [float(value) for value in probs_tensor.tolist()]
            polarized_active_mask = [int(value > 0.5) for value in probs]
            logits = module.logits.detach().cpu()
            logit_off = [float(value) for value in logits[:, 0].tolist()]
            logit_on = [float(value) for value in logits[:, 1].tolist()]

            rows.append({
                "epoch": int(epoch),
                "split": str(split),
                "layer_name": layer_name,
                "num_channels": len(probs),
                "temperature": float(module.temperature),
                "beta": float(module.beta),
                "selection_probs": probs,
                "zero_probs": [float(1.0 - value) for value in probs],
                "polarized_active_mask": polarized_active_mask,
                "polarized_active_count": int(sum(polarized_active_mask)),
                "logit_off": logit_off,
                "logit_on": logit_on,
                "logit_margin": [
                    float(on_value - off_value)
                    for off_value, on_value in zip(logit_off, logit_on)
                ],
            })

        with gzip.open(self.gate_history_path, "at", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")

        self._logged_gate_history_keys.add(snapshot_key)
        return len(rows)

    def save_checkpoint(
        self,
        file_name: str,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        metrics: Mapping[str, Any],
        scheduler_state: Any | None = None,
        scaler: Any | None = None,
        extra_state: Mapping[str, Any] | None = None,
    ) -> Path:
        checkpoint_path = self.checkpoints_dir / file_name
        payload = {
            "epoch": int(epoch),
            "model_state_dict": self._to_cpu(deepcopy(model.state_dict())),
            "optimizer_state_dict": self._to_cpu(deepcopy(optimizer.state_dict())),
            "metrics": dict(metrics),
            "run_id": self.run_id,
            "run_name": self.run_name,
            "saved_at": datetime.now().isoformat(timespec="seconds"),
        }
        if scheduler_state is not None and getattr(scheduler_state, "scheduler", None) is not None:
            payload["scheduler_state_dict"] = self._to_cpu(
                deepcopy(scheduler_state.scheduler.state_dict())
            )
            payload["scheduler_step_count"] = int(getattr(scheduler_state, "step_count", 0))
        if scaler is not None and hasattr(scaler, "state_dict"):
            payload["scaler_state_dict"] = self._to_cpu(deepcopy(scaler.state_dict()))
        if extra_state:
            payload["extra_state"] = self._to_cpu(deepcopy(dict(extra_state)))
        if (extra_state or {}).get("epoch_event") is not None:
            payload["epoch_event"] = self._to_cpu(deepcopy(extra_state["epoch_event"]))
            payload["selection_state"] = {key: deepcopy(getattr(self, key)) for key in (
                "best_metric_name", "best_metric_value", "best_epoch", "best_valid_metrics")}
        ledger = getattr(self, "training_ledger", None)
        if ledger is not None:
            payload["consumed_ledger"] = deepcopy(ledger)
        # Primitive/tensor RNG representation is compatible with weights_only=True.
        import random
        import numpy as np
        numpy_state = np.random.get_state()
        payload["rng_state"] = {
            "python": random.getstate(),
            "numpy": [numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]],
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        }
        generator = getattr(self, "train_dataloader_generator", None)
        if generator is not None:
            payload["rng_state"]["train_dataloader"] = generator.get_state()
        payload["global_epoch"] = int(OmegaConf.select(
            self.config, "training_arguments.global_epoch_offset", default=0)) + int(epoch)
        payload["pruning_mask"] = OmegaConf.to_container(
            OmegaConf.select(self.config, "channel_pruning.mask", default=OmegaConf.create({})),
            resolve=True,
        )
        if "epoch_event" in payload:
            from .pruning_measurement import mask_hash, state_hash
            payload["model_state_hash"] = state_hash(payload["model_state_dict"])
            payload["mask_hash"] = mask_hash(payload["pruning_mask"])
            payload["epoch_event"]["topology"]["mask_hash"] = payload["mask_hash"]
            payload["epoch_event"]["topology"]["permanent_mask"] = deepcopy(payload["pruning_mask"])
        if OmegaConf.select(self.config, "cyclic_channel_pruning.audit_protocol", default=False):
            from .pruning_measurement import mask_hash, state_hash
            payload["model_state_hash"] = state_hash(payload["model_state_dict"])
            payload["mask_hash"] = mask_hash(payload["pruning_mask"])
            adaptive_state = (extra_state or {}).get("adaptive_lambda_state")
            adaptive_protocol = OmegaConf.select(
                self.config, "cyclic_channel_pruning.audit_protocol"
            ) in {"adaptive_lambda_v1", "accuracy_guided_gates_v3"}
            if adaptive_state is not None:
                payload["controller_state"] = {
                    "enabled": True, "mode": "adaptive_lambda", "state": deepcopy(adaptive_state),
                }
            elif adaptive_protocol:
                searching = bool(OmegaConf.select(
                    self.config, "training_arguments.adaptive_lambda.enabled", default=False
                ))
                payload["controller_state"] = {
                    "enabled": searching,
                    "mode": ("adaptive_state_pending" if searching else "structural_recovery_no_gates"),
                    "held_in_parent": not searching,
                }
            else:
                payload["controller_state"] = {"enabled": False, "mode": "fixed_lambda_pilot"}
            payload["global_epochs_completed"] = int(OmegaConf.select(
                self.config, "training_arguments.global_epoch_offset", default=0)) + int(
                    (extra_state or {}).get("completed_epochs", epoch))
        temporary = checkpoint_path.with_suffix(".pt.tmp")
        torch.save(payload, temporary)
        temporary.replace(checkpoint_path)
        return checkpoint_path

    def restore_epoch_selection(self, checkpoint: Mapping[str, Any], source_path: Path) -> None:
        """Preserve earlier selection candidates when continuing in a new directory."""
        import shutil
        expected = {"best_metric_name", "best_metric_value", "best_epoch", "best_valid_metrics"}
        selection = checkpoint.get("selection_state", {})
        if set(selection) != expected:
            raise ValueError("Exact resume checkpoint lacks complete checkpoint-selection state")
        for key, value in selection.items():
            setattr(self, key, deepcopy(value))
        boundary = int(checkpoint["epoch"])
        sources = []
        for epoch in range(1, boundary + 1):
            source = source_path.parent / f"epoch_{epoch:04d}.pt"
            if not source.is_file():
                if epoch == boundary:
                    source = source_path
                else:
                    raise ValueError(f"Exact resume missing prior selection candidate epoch {epoch}")
            sources.append((epoch, source))
        for epoch, source in sources:
            destination = self.checkpoints_dir / f"epoch_{epoch:04d}.pt"
            if source.resolve() != destination.resolve():
                temporary = destination.with_suffix(".pt.tmp")
                shutil.copyfile(source, temporary)
                temporary.replace(destination)
        if self.best_epoch is not None:
            best = self.checkpoints_dir / f"epoch_{self.best_epoch:04d}.pt"
            if not best.is_file():
                raise ValueError("Exact resume selected checkpoint is missing")
            temporary = self.checkpoints_dir / "best.pt.tmp"
            shutil.copyfile(best, temporary)
            temporary.replace(self.checkpoints_dir / "best.pt")
        self.runtime_metadata["exact_epoch_resume"] = {
            "source_checkpoint": str(source_path), "source_run_id": checkpoint.get("run_id"),
            "completed_stage_epochs": boundary, "optimizer_scheduler_rng_restored": True,
            "selection_candidates_preserved": boundary,
        }

    def update_checkpoint_extra_state(self, file_name: str, extra_state: Mapping[str, Any]) -> None:
        """Attach post-control state without resnapshotting evaluated model weights.

        The best checkpoint is captured before the controller changes gate
        open-bias buffers. Only its metadata is updated after that transition.
        """
        checkpoint_path = self.checkpoints_dir / file_name
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        payload.setdefault("extra_state", {}).update(self._to_cpu(deepcopy(dict(extra_state))))
        if "epoch_event" in extra_state:
            payload["epoch_event"] = self._to_cpu(deepcopy(extra_state["epoch_event"]))
            from .pruning_measurement import state_hash
            payload["model_state_hash"] = state_hash(payload["model_state_dict"])
        if "controller_state" in payload and "adaptive_lambda_state" in extra_state:
            payload["controller_state"] = {
                "enabled": True, "mode": "adaptive_lambda",
                "state": deepcopy(extra_state["adaptive_lambda_state"]),
            }
        temporary = checkpoint_path.with_suffix(".pt.tmp")
        torch.save(payload, temporary)
        temporary.replace(checkpoint_path)

    def save_summary(
        self,
        final_train_metrics: Mapping[str, Any] | None = None,
        final_valid_metrics: Mapping[str, Any] | None = None,
        test_metrics: Mapping[str, Any] | None = None,
        stop_info: Mapping[str, Any] | None = None,
    ) -> None:
        finished_at = datetime.now()
        duration_sec = (finished_at - self.started_at).total_seconds()
        full_train_time_sec = sum(
            float(record.get("epoch_time_sec", 0.0) or 0.0)
            for record in self.history_records
        )
        train_forward_time_sec = sum(
            float(record.get("train_time_sec", 0.0) or 0.0)
            for record in self.history_records
        )
        validation_time_sec = sum(
            float(record.get("valid_time_sec", 0.0) or 0.0)
            for record in self.history_records
        )
        cfg_lambda = OmegaConf.select(self.config, "model.lambda_coef")
        warmup_cfg = OmegaConf.select(self.config, "training_arguments.lambda_warmup")
        adaptive_lambda_cfg = OmegaConf.select(self.config, "training_arguments.adaptive_lambda")
        gate_mode_schedule_cfg = OmegaConf.select(self.config, "training_arguments.gate_mode_schedule")
        batchnorm_recalibration_cfg = OmegaConf.select(
            self.config,
            "training_arguments.batchnorm_recalibration",
        )
        summary = {
            "schema_version": 2,
            "identity": {
                "run_id": self.run_id,
                "run_name": self.run_name,
                "seed": getattr(self.config, "seed", None),
                "run_dir": str(self.run_dir),
            },
            "tracked_config": {
                "model.lambda_coef": cfg_lambda,
                "training_arguments.lambda_warmup": (
                    OmegaConf.to_container(warmup_cfg, resolve=True)
                    if warmup_cfg is not None
                    else None
                ),
                "training_arguments.adaptive_lambda": (
                    OmegaConf.to_container(adaptive_lambda_cfg, resolve=True)
                    if adaptive_lambda_cfg is not None
                    else None
                ),
                "training_arguments.gate_mode_schedule": (
                    OmegaConf.to_container(gate_mode_schedule_cfg, resolve=True)
                    if gate_mode_schedule_cfg is not None
                    else None
                ),
                "training_arguments.batchnorm_recalibration": (
                    OmegaConf.to_container(batchnorm_recalibration_cfg, resolve=True)
                    if batchnorm_recalibration_cfg is not None
                    else None
                ),
            },
            "runtime": dict(self.runtime_metadata),
            "timing": {
                "started_at": self.started_at.isoformat(timespec="seconds"),
                "finished_at": finished_at.isoformat(timespec="seconds"),
                "duration_sec": duration_sec,
                "num_epochs_logged": len(self.history_records),
                "num_batches_logged": len(self.batch_records),
                "num_epochs_executed": len(self.history_records),
                "full_train_time_sec": full_train_time_sec,
                "train_forward_backward_time_sec": train_forward_time_sec,
                "validation_time_sec": validation_time_sec,
            },
            "final_train": _filter_channel_metrics(final_train_metrics or self.last_train_metrics),
            "final_valid": _filter_channel_metrics(final_valid_metrics or self.last_valid_metrics),
            "best_valid": {
                "epoch": self.best_epoch,
                "metric": self.best_metric_name,
                "value": self.best_metric_value,
                "metrics": dict(self.best_valid_metrics),
            },
            "test": dict(test_metrics or {}),
            "artifacts": {
                "config_resolved": self._existing_relative_to_run_dir(self.config_path),
                "history": self._existing_relative_to_run_dir(self.history_path),
                "channel_history": self._existing_relative_to_run_dir(self.channel_history_path),
                "gate_history": self._existing_relative_to_run_dir(self.gate_history_path),
                "summary": self._relative_to_run_dir(self.summary_path),
                "checkpoints": {
                    "best": self._existing_relative_to_run_dir(self.checkpoints_dir / "best.pt"),
                    "last": self._existing_relative_to_run_dir(self.checkpoints_dir / "last.pt"),
                },
            },
            "provenance": self._build_provenance(),
        }
        adaptive_runtime = summary["runtime"].get("adaptive_lambda")
        if isinstance(adaptive_runtime, Mapping):
            for key in (
                "recovery_num_attempts",
                "recovery_total_epochs",
                "recovery_was_used",
                "recovery_final_active_delta",
                "recovery_best_acc_after_recovery",
                "recovery_config",
            ):
                if key in adaptive_runtime:
                    summary[key] = adaptive_runtime[key]
        if stop_info is not None:
            summary["stop_info"] = dict(stop_info)
        summary_lambda = summary["tracked_config"].get("model.lambda_coef")
        if cfg_lambda is not None and summary_lambda is not None:
            assert abs(float(cfg_lambda) - float(summary_lambda)) < 1e-12, (
                f"summary tracked lambda {summary_lambda} does not match cfg.model.lambda_coef={cfg_lambda}."
            )
        runtime_cfg_lambda = summary["runtime"].get("cfg_model_lambda_coef")
        if cfg_lambda is not None and runtime_cfg_lambda is not None:
            assert abs(float(cfg_lambda) - float(runtime_cfg_lambda)) < 1e-12, (
                f"summary runtime cfg lambda {runtime_cfg_lambda} does not match cfg.model.lambda_coef={cfg_lambda}."
            )
        runtime_model_lambda = summary["runtime"].get("model_lambda_coef")
        if cfg_lambda is not None and runtime_model_lambda is not None:
            assert abs(float(cfg_lambda) - float(runtime_model_lambda)) < 1e-12, (
                f"summary runtime model lambda {runtime_model_lambda} does not match cfg.model.lambda_coef={cfg_lambda}."
            )
        self._write_json(self.summary_path, summary)

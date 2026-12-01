from __future__ import annotations

import csv
import json
import math
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import torch
import torch.nn as nn
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader
from typing import Any, Callable, Mapping, Optional

from net_complexity.data.dataloaders import Dataloaders
from net_complexity.metrics.base import BaseMetric, Multimetric
from net_complexity.models.aig import AIGBlockGate
from net_complexity.models.feature_selection import get_AIG_modules, get_gumbel_modules, get_stg_modules
from net_complexity.training.adaptive_lambda import (
    ACCURACY_METRIC_NAMES, AdaptiveLambdaController, AccuracyOnlyLambdaController,
)
from net_complexity.training.pruning_resume import capture_eval_runtime, restore_eval_runtime
from net_complexity.training.gradient_norms import GradientNormLogger
from net_complexity.training.meta import Metrics
from net_complexity.training.randomness import set_random_seed
from net_complexity.training.interruption import TrainingInterrupted
from net_complexity.training.run_history import RunHistory, _filter_channel_metrics
from net_complexity.training.tracking import MLflowLogger
from net_complexity.tuning.restart_guard import CollapseDetected, CollapseGuard


EpochEndCallback = Callable[
    [int, Mapping[str, float], Mapping[str, float], nn.Module, torch.optim.Optimizer, Optional[RunHistory]],
    None,
]
ProgressContext = Mapping[str, Any]
ModelInitializer = Callable[[nn.Module], None]
OptimizerInitializer = Callable[
    [nn.Module, torch.optim.Optimizer], Optional[Mapping[str, Any]]
]
LAMBDA_CONFIG_PATH = "model.lambda_coef"
REPO_ROOT = Path(__file__).resolve().parents[3]
AUTO_LOG_STEP_TARGET_LAMBDA = 1e1
AUTO_LOG_STEP_EPOCH_FRACTION = 1.0 / 3.0


def _is_mlflow_enabled(config: DictConfig) -> bool:
    mlflow_cfg = getattr(config, "mlflow", None)
    if mlflow_cfg is None:
        return False
    return bool(getattr(mlflow_cfg, "enabled", True))


@dataclass(frozen=True)
class OptimizerBuildInfo:
    gate_weight_decay_scale: float | None = None
    gate_weight_decay: float | None = None
    gate_param_group_enabled: bool = False
    num_gates: int = 0
    num_gate_param_tensors: int = 0
    pretrained_lr_scale: float | None = None
    num_pretrained_param_tensors: int = 0


# Keys of the `optimizer` config section consumed by _build_optimizer itself
# rather than passed to the optimizer class.
_OPTIMIZER_EXTENSION_KEYS = frozenset({"gate_weight_decay_scale", "pretrained_lr_scale"})


@dataclass(frozen=True)
class GateParameterSpec:
    parameters: tuple[nn.Parameter, ...]
    num_gates: int


@dataclass(frozen=True)
class BaselineAccuracyReference:
    root_dir: Path
    history_path: Path
    metric_name: str
    accuracy_by_epoch: dict[int, float]
    full_train_time_sec: float = 0.0
    num_epochs_executed: int = 0
    generated_for_current_run: bool = False


@dataclass
class SchedulerState:
    scheduler: Any
    interval: str = "epoch"
    monitor: str | None = None
    frequency: int = 1
    step_count: int = 0

    def __post_init__(self) -> None:
        self.interval = str(self.interval).lower()
        if self.interval not in {"epoch", "batch"}:
            raise ValueError("scheduler.interval must be either 'epoch' or 'batch'.")
        if self.frequency <= 0:
            raise ValueError("scheduler.frequency must be >= 1.")

    @property
    def needs_metric(self) -> bool:
        return self.monitor is not None or isinstance(
            self.scheduler,
            torch.optim.lr_scheduler.ReduceLROnPlateau,
        )

    def step(self, metrics: Mapping[str, Any] | None = None) -> None:
        self.step_count += 1
        if self.step_count % self.frequency != 0:
            return

        if not self.needs_metric:
            self.scheduler.step()
            return

        metric_name = self.monitor or "valid_loss"
        metrics = metrics or {}
        if metric_name not in metrics:
            available_metrics = ", ".join(sorted(metrics.keys()))
            raise KeyError(
                f"Scheduler monitor '{metric_name}' is missing in metrics. "
                f"Available metrics: {available_metrics}"
            )

        metric_value = _to_float(metrics[metric_name])
        if metric_value is None:
            raise TypeError(f"Scheduler monitor '{metric_name}' must be numeric.")
        self.scheduler.step(metric_value)


SchedulerInitializer = Callable[
    [nn.Module, torch.optim.Optimizer, Optional[SchedulerState]],
    Optional[Mapping[str, Any]],
]


def _build_scheduler(config: DictConfig, optimizer: torch.optim.Optimizer) -> SchedulerState | None:
    scheduler_cfg = getattr(config, "scheduler", None)
    if scheduler_cfg is None:
        return None
    if not bool(getattr(scheduler_cfg, "enabled", True)):
        return None

    scheduler_kwargs = {
        key: value
        for key, value in scheduler_cfg.items()
        if key not in {"enabled", "interval", "monitor", "frequency"}
    }
    if "_target_" not in scheduler_kwargs:
        raise ValueError("scheduler._target_ must be set when scheduler config is enabled.")

    scheduler = instantiate(scheduler_kwargs, optimizer=optimizer)
    return SchedulerState(
        scheduler=scheduler,
        interval=str(getattr(scheduler_cfg, "interval", "epoch")),
        monitor=getattr(scheduler_cfg, "monitor", None),
        frequency=int(getattr(scheduler_cfg, "frequency", 1)),
    )


def _iter_gate_parameter_specs(model: nn.Module) -> list[GateParameterSpec]:
    """Collect gate parameters eligible for a separate optimizer param group.

    Gumbel/STG: the per-channel logits/mu tensor, one gate per channel
    (num_gates = channel count) — matches the existing main_gumbel pipeline.

    AIG: only the block gate's *final* router conv (weight + bias) — mirroring
    the reference ConvNet-AIG optimizer, which splits out only 'fc2' (not the
    hidden fc1/fc1bn layer) into its own param group. One AIG gate makes a
    single block-level decision, so num_gates = 1 per block (not per-channel).
    """
    gate_specs: list[GateParameterSpec] = []
    seen_parameter_ids: set[int] = set()

    for module in get_gumbel_modules(model).values():
        parameter = module.logits
        parameter_id = id(parameter)
        if parameter.requires_grad and parameter_id not in seen_parameter_ids:
            gate_specs.append(
                GateParameterSpec(
                    parameters=(parameter,),
                    num_gates=int(parameter.shape[0]),
                )
            )
            seen_parameter_ids.add(parameter_id)

    for module in get_stg_modules(model).values():
        parameter = module.mu
        parameter_id = id(parameter)
        if parameter.requires_grad and parameter_id not in seen_parameter_ids:
            gate_specs.append(
                GateParameterSpec(
                    parameters=(parameter,),
                    num_gates=int(parameter.numel()),
                )
            )
            seen_parameter_ids.add(parameter_id)

    for module in get_AIG_modules(model).values():
        gate = module if isinstance(module, AIGBlockGate) else module.gate
        final_conv = gate.router[-1]
        parameters = tuple(
            parameter
            for parameter in (final_conv.weight, final_conv.bias)
            if parameter is not None
            and parameter.requires_grad
            and id(parameter) not in seen_parameter_ids
        )
        if parameters:
            gate_specs.append(GateParameterSpec(parameters=parameters, num_gates=1))
            seen_parameter_ids.update(id(parameter) for parameter in parameters)

    return gate_specs


def _pretrained_parameter_ids(model: nn.Module) -> set[int]:
    """ids of the parameters a backbone filled from a pretrained checkpoint.

    Backbones that load pretrained weights (``MobileNetV2``) list them in
    ``pretrained_parameter_names``, relative to themselves. Names that no
    longer resolve — e.g. a block since replaced by layer skipping — are
    skipped.
    """
    parameter_ids: set[int] = set()
    for module in model.modules():
        for name in getattr(module, "pretrained_parameter_names", ()):
            try:
                parameter_ids.add(id(module.get_parameter(name)))
            except AttributeError:
                continue
    return parameter_ids


def _build_optimizer(
    config: DictConfig,
    model: nn.Module,
) -> tuple[torch.optim.Optimizer, OptimizerBuildInfo]:
    """Build the optimizer, optionally with extra param groups.

    ``optimizer.gate_weight_decay_scale`` puts the gate parameters in their
    own group with a rescaled weight decay. ``optimizer.pretrained_lr_scale``
    gives the parameters loaded from a pretrained checkpoint ``lr * scale``
    while everything new (gates, a re-initialised classifier) keeps ``lr`` —
    the usual fine-tuning split. Both default to off.
    """
    optimizer_cfg = getattr(config, "optimizer", None)
    if optimizer_cfg is None:
        raise ValueError("optimizer config must be defined.")

    optimizer_kwargs = {
        key: value
        for key, value in optimizer_cfg.items()
        if key not in _OPTIMIZER_EXTENSION_KEYS
    }
    gate_weight_decay_scale = getattr(optimizer_cfg, "gate_weight_decay_scale", None)
    pretrained_lr_scale = getattr(optimizer_cfg, "pretrained_lr_scale", None)
    if gate_weight_decay_scale is None and pretrained_lr_scale is None:
        return (
            instantiate(optimizer_kwargs, params=model.parameters(), _convert_="all"),
            OptimizerBuildInfo(),
        )

    info_kwargs: dict[str, Any] = {}
    base_weight_decay = float(getattr(optimizer_cfg, "weight_decay", 0.0))

    gate_parameters: list[nn.Parameter] = []
    gate_weight_decay = base_weight_decay
    if gate_weight_decay_scale is not None:
        gate_weight_decay_scale = float(gate_weight_decay_scale)
        if gate_weight_decay_scale < 0.0:
            raise ValueError("optimizer.gate_weight_decay_scale must be >= 0.")
        info_kwargs["gate_weight_decay_scale"] = gate_weight_decay_scale

        gate_specs = _iter_gate_parameter_specs(model)
        num_gates = sum(spec.num_gates for spec in gate_specs)
        if num_gates <= 0 and pretrained_lr_scale is None:
            return (
                instantiate(optimizer_kwargs, params=model.parameters(), _convert_="all"),
                OptimizerBuildInfo(**info_kwargs),
            )
        if num_gates > 0:
            gate_parameters = [parameter for spec in gate_specs for parameter in spec.parameters]
            gate_weight_decay = base_weight_decay * gate_weight_decay_scale / float(num_gates)
            info_kwargs.update(
                gate_weight_decay=gate_weight_decay,
                gate_param_group_enabled=True,
                num_gates=num_gates,
                num_gate_param_tensors=len(gate_parameters),
            )

    gate_parameter_ids = {id(parameter) for parameter in gate_parameters}
    base_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad and id(parameter) not in gate_parameter_ids
    ]

    pretrained_parameters: list[nn.Parameter] = []
    if pretrained_lr_scale is not None:
        pretrained_lr_scale = float(pretrained_lr_scale)
        if pretrained_lr_scale < 0.0:
            raise ValueError("optimizer.pretrained_lr_scale must be >= 0.")
        base_lr = getattr(optimizer_cfg, "lr", None)
        if base_lr is None:
            raise ValueError("optimizer.lr must be set explicitly to use pretrained_lr_scale.")
        pretrained_ids = _pretrained_parameter_ids(model)
        pretrained_parameters = [p for p in base_parameters if id(p) in pretrained_ids]
        base_parameters = [p for p in base_parameters if id(p) not in pretrained_ids]
        info_kwargs.update(
            pretrained_lr_scale=pretrained_lr_scale,
            num_pretrained_param_tensors=len(pretrained_parameters),
        )
        if not pretrained_parameters:
            print(
                "[optimizer] pretrained_lr_scale is set but the model reports no "
                "pretrained parameters — every parameter trains at optimizer.lr."
            )

    param_groups: list[dict[str, Any]] = []
    if base_parameters:
        param_groups.append({
            "params": base_parameters,
            "weight_decay": base_weight_decay,
        })
    if pretrained_parameters:
        param_groups.append({
            "params": pretrained_parameters,
            "weight_decay": base_weight_decay,
            "lr": float(base_lr) * pretrained_lr_scale,
            "name": "pretrained",
        })
    if gate_parameters:
        param_groups.append({
            "params": gate_parameters,
            "weight_decay": gate_weight_decay,
        })

    optimizer = instantiate(optimizer_kwargs, params=param_groups, _convert_="all")
    return optimizer, OptimizerBuildInfo(**info_kwargs)


def _to_float(value: Any) -> float | None:
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return float(value.detach().cpu().item())
        return float(value.detach().cpu().mean().item())
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _resolve_lambda_value(config: DictConfig) -> float | None:
    value = OmegaConf.select(config, LAMBDA_CONFIG_PATH)
    return None if value is None else float(value)


def _adaptive_lambda_enabled(training_arguments: DictConfig) -> bool:
    cfg = getattr(training_arguments, "adaptive_lambda", None)
    return bool(getattr(cfg, "enabled", False)) if cfg is not None else False


def _config_has_path(config: DictConfig | Mapping[str, Any], dot_path: str) -> bool:
    node: Any = config
    for part in dot_path.split("."):
        if isinstance(node, DictConfig):
            if part not in node:
                return False
            node = node[part]
            continue
        if isinstance(node, Mapping):
            if part not in node:
                return False
            node = node[part]
            continue
        return False
    return True


def _resolve_baseline_history_root(training_arguments: DictConfig) -> Path | None:
    adaptive_cfg = getattr(training_arguments, "adaptive_lambda", None)
    if adaptive_cfg is None or not bool(getattr(adaptive_cfg, "enabled", False)):
        return None

    configured_root = getattr(adaptive_cfg, "baseline_history_dir", None)
    if configured_root in {None, ""}:
        return None

    baseline_root = Path(str(configured_root))
    return baseline_root if baseline_root.is_absolute() else REPO_ROOT / baseline_root


def _iter_baseline_history_candidates(root_dir: Path) -> list[Path]:
    if not root_dir.exists():
        return []

    candidates: list[Path] = []
    direct_history_path = root_dir / "history.csv"
    if direct_history_path.exists():
        candidates.append(direct_history_path)

    for child in root_dir.iterdir():
        if not child.is_dir():
            continue
        history_path = child / "history.csv"
        if history_path.exists():
            candidates.append(history_path)

    return sorted(
        candidates,
        key=lambda path: (path.stat().st_mtime, str(path)),
    )


def _load_baseline_accuracy_history(history_path: Path) -> tuple[str, dict[int, float]]:
    with history_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"Baseline history has no header: {history_path}")

        metric_name = next(
            (candidate for candidate in ACCURACY_METRIC_NAMES if candidate in reader.fieldnames),
            None,
        )
        if metric_name is None:
            available_columns = ", ".join(reader.fieldnames)
            raise ValueError(
                f"Baseline history {history_path} does not contain an accuracy column. "
                f"Available columns: {available_columns}"
            )

        accuracy_by_epoch: dict[int, float] = {}
        for row in reader:
            epoch_raw = row.get("epoch")
            accuracy_raw = row.get(metric_name)
            if epoch_raw in {None, ""} or accuracy_raw in {None, ""}:
                continue

            try:
                epoch = int(float(epoch_raw))
                accuracy = float(accuracy_raw)
            except ValueError:
                continue

            accuracy_by_epoch[epoch] = accuracy

    if not accuracy_by_epoch:
        raise ValueError(f"Baseline history {history_path} does not contain any valid accuracy records.")

    return metric_name, accuracy_by_epoch


def _load_baseline_accuracy_reference(
    root_dir: Path,
    *,
    generated_for_current_run: bool = False,
) -> BaselineAccuracyReference | None:
    history_candidates = _iter_baseline_history_candidates(root_dir)
    if not history_candidates:
        return None

    history_path = history_candidates[-1]
    metric_name, accuracy_by_epoch = _load_baseline_accuracy_history(history_path)
    full_train_time_sec = 0.0
    num_epochs_executed = 0
    with history_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            epoch_time = row.get("epoch_time_sec")
            if epoch_time not in {None, ""}:
                full_train_time_sec += float(epoch_time)
            num_epochs_executed += 1
    return BaselineAccuracyReference(
        root_dir=root_dir,
        history_path=history_path,
        metric_name=metric_name,
        accuracy_by_epoch=accuracy_by_epoch,
        full_train_time_sec=full_train_time_sec,
        num_epochs_executed=num_epochs_executed,
        generated_for_current_run=generated_for_current_run,
    )


def _build_baseline_training_config(config: DictConfig, baseline_root_dir: Path) -> DictConfig:
    baseline_config = deepcopy(config)

    OmegaConf.update(baseline_config, "training_arguments.adaptive_lambda.enabled", False, merge=False)
    if _config_has_path(baseline_config, "training_arguments.lambda_warmup.enabled"):
        OmegaConf.update(baseline_config, "training_arguments.lambda_warmup.enabled", False, merge=False)

    OmegaConf.update(baseline_config, "model.lambda_coef", 0.0, merge=False)
    if _config_has_path(baseline_config, "model.bypass_on_zero_lambda"):
        OmegaConf.update(baseline_config, "model.bypass_on_zero_lambda", True, merge=False)
    if _config_has_path(baseline_config, "model.gumbel_init_mode"):
        OmegaConf.update(baseline_config, "model.gumbel_init_mode", "fully_open", merge=False)

    OmegaConf.update(baseline_config, "run_history.use_hydra_output_dir", False, merge=False)
    OmegaConf.update(baseline_config, "run_history.root_dir", str(baseline_root_dir), merge=False)

    baseline_run_name = (
        f"{_resolve_expected_run_name(config) or 'run'}_baseline_no_pruning"
    )
    OmegaConf.update(baseline_config, "run_history.run_name", baseline_run_name, merge=False, force_add=True)
    if _config_has_path(baseline_config, "mlflow.run_name"):
        OmegaConf.update(baseline_config, "mlflow.run_name", baseline_run_name, merge=False)
    if _config_has_path(baseline_config, "mlflow.enabled"):
        OmegaConf.update(baseline_config, "mlflow.enabled", False, merge=False)

    return baseline_config


def _ensure_adaptive_baseline_reference(
    config: DictConfig,
    progress_context: ProgressContext | None = None,
) -> BaselineAccuracyReference | None:
    baseline_root_dir = _resolve_baseline_history_root(config.training_arguments)
    generation_allowed = bool(getattr(
        getattr(config.training_arguments, "adaptive_lambda", None), "allow_baseline_generation", True,
    ))
    if baseline_root_dir is None:
        if _adaptive_lambda_enabled(config.training_arguments) and not generation_allowed:
            raise ValueError("Set adaptive_lambda.baseline_history_dir to an existing validation reference.")
        return None

    baseline_reference = _load_baseline_accuracy_reference(baseline_root_dir)
    if baseline_reference is not None:
        if not generation_allowed:
            required_epochs = set(range(1, int(config.training_arguments.num_epochs) + 1))
            if not required_epochs.issubset(baseline_reference.accuracy_by_epoch):
                raise ValueError("Existing validation reference does not cover every search epoch.")
        print(
            "Adaptive lambda baseline"
            f" | loaded_from={baseline_reference.history_path}"
            f" | metric={baseline_reference.metric_name}"
            f" | epochs={len(baseline_reference.accuracy_by_epoch)}"
        )
        return baseline_reference

    if not generation_allowed:
        raise FileNotFoundError(
            f"Existing validation reference required; baseline generation is disabled: {baseline_root_dir}"
        )
    baseline_root_dir.mkdir(parents=True, exist_ok=True)
    print(
        "Adaptive lambda baseline"
        f" | root_dir={baseline_root_dir}"
        " | no baseline history found, running baseline without pruning"
    )

    baseline_config = _build_baseline_training_config(config, baseline_root_dir)
    baseline_progress_context = dict(progress_context or {})
    baseline_progress_context["baseline_reference_run"] = True
    baseline_progress_context.pop("grid_params", None)
    baseline_progress_context.pop("optuna_trial_params", None)
    run_training(
        baseline_config,
        epoch_end_callback=None,
        progress_context=baseline_progress_context,
    )

    baseline_reference = _load_baseline_accuracy_reference(
        baseline_root_dir,
        generated_for_current_run=True,
    )
    if baseline_reference is None:
        raise FileNotFoundError(
            f"Baseline run finished but no history.csv was found under: {baseline_root_dir}"
        )

    print(
        "Adaptive lambda baseline"
        f" | generated_at={baseline_reference.history_path}"
        f" | metric={baseline_reference.metric_name}"
        f" | epochs={len(baseline_reference.accuracy_by_epoch)}"
    )
    return baseline_reference


def _resolve_expected_run_name(config: DictConfig) -> str | None:
    resolved_config = OmegaConf.to_container(config, resolve=True)
    if not isinstance(resolved_config, dict):
        return None
    return (
        resolved_config.get("mlflow", {}).get("run_name")
        or resolved_config.get("run_history", {}).get("run_name")
    )


def _build_runtime_debug_snapshot(
    config: DictConfig,
    model: nn.Module,
    run_history: RunHistory,
    progress_context: ProgressContext | None = None,
) -> dict[str, Any]:
    progress_context = progress_context or {}
    display_trial_idx = progress_context.get("display_trial_idx", progress_context.get("trial_number"))
    trial_total = progress_context.get("trial_total")
    repeat_number = progress_context.get("repeat_number")
    repeat_total = progress_context.get("repeat_total")
    attempt_number = progress_context.get("attempt_number")
    attempt_total = progress_context.get("attempt_total")
    grid_params = progress_context.get("grid_params") or {}
    trial_params = progress_context.get("optuna_trial_params") or {}

    return {
        "display_trial": (
            f"{display_trial_idx}/{trial_total}"
            if display_trial_idx is not None and trial_total is not None
            else None
        ),
        "optuna_trial_number": progress_context.get("optuna_trial_number"),
        "grid_point_index": progress_context.get("grid_point_index"),
        "repeat": (
            f"{repeat_number}/{repeat_total}"
            if repeat_number is not None and repeat_total is not None
            else None
        ),
        "attempt": (
            f"{attempt_number}/{attempt_total}"
            if attempt_number is not None and attempt_total is not None
            else None
        ),
        "grid_model_lambda_coef": (
            None
            if LAMBDA_CONFIG_PATH not in grid_params
            else float(grid_params[LAMBDA_CONFIG_PATH])
        ),
        "trial_params_model_lambda_coef": (
            None
            if LAMBDA_CONFIG_PATH not in trial_params
            else float(trial_params[LAMBDA_CONFIG_PATH])
        ),
        "cfg_model_lambda_coef": _resolve_lambda_value(config),
        "model_lambda_coef": _resolve_model_lambda_coef(model),
        "gumbel_bypass_enabled": _resolve_model_gumbel_bypass(model),
        "gumbel_train_gate_mode": _resolve_model_gumbel_gate_modes(model)[0],
        "gumbel_eval_gate_mode": _resolve_model_gumbel_gate_modes(model)[1],
        "run_name": str(run_history.run_name),
        "run_dir": str(run_history.run_dir),
    }


def _assert_runtime_lambda_consistency(
    config: DictConfig,
    model: nn.Module,
    run_history: RunHistory,
    progress_context: ProgressContext | None = None,
) -> dict[str, Any]:
    cfg_lambda = _resolve_lambda_value(config)
    model_lambda = _resolve_model_lambda_coef(model)
    # Some pruning methods (including AutoPruner) own their regularization
    # coefficient inside channel selectors rather than on the top-level model.
    # Keep the strict check whenever the generic lambda controller is in use.
    if cfg_lambda is None and model_lambda is None:
        assert not _adaptive_lambda_enabled(config.training_arguments), (
            f"cfg.{LAMBDA_CONFIG_PATH} is missing for adaptive_lambda."
        )
        warmup_cfg = getattr(config.training_arguments, "lambda_warmup", None)
        assert not bool(getattr(warmup_cfg, "enabled", False)), (
            f"cfg.{LAMBDA_CONFIG_PATH} is missing for lambda_warmup."
        )
    else:
        assert cfg_lambda is not None, f"cfg.{LAMBDA_CONFIG_PATH} is missing."
        assert model_lambda is not None, "Instantiated model is missing lambda_coef."
        assert abs(float(cfg_lambda) - float(model_lambda)) < 1e-12, (
            f"cfg.{LAMBDA_CONFIG_PATH}={cfg_lambda} does not match model.lambda_coef={model_lambda}."
        )

    progress_context = progress_context or {}
    grid_params = progress_context.get("grid_params") or {}
    if LAMBDA_CONFIG_PATH in grid_params:
        grid_lambda = float(grid_params[LAMBDA_CONFIG_PATH])
        assert cfg_lambda is not None, f"cfg.{LAMBDA_CONFIG_PATH} is missing."
        assert abs(float(cfg_lambda) - grid_lambda) < 1e-12, (
            f"grid_params['{LAMBDA_CONFIG_PATH}']={grid_lambda} does not match "
            f"cfg.{LAMBDA_CONFIG_PATH}={cfg_lambda}."
        )

    trial_params = progress_context.get("optuna_trial_params") or {}
    if LAMBDA_CONFIG_PATH in trial_params:
        trial_lambda = float(trial_params[LAMBDA_CONFIG_PATH])
        assert cfg_lambda is not None, f"cfg.{LAMBDA_CONFIG_PATH} is missing."
        assert abs(float(cfg_lambda) - trial_lambda) < 1e-12, (
            f"trial.params['{LAMBDA_CONFIG_PATH}']={trial_lambda} does not match "
            f"cfg.{LAMBDA_CONFIG_PATH}={cfg_lambda}."
        )

    expected_run_name = _resolve_expected_run_name(config)
    if expected_run_name is not None:
        assert str(run_history.run_name) == str(expected_run_name), (
            f"run_history.run_name={run_history.run_name} does not match resolved run_name={expected_run_name}."
        )

    return _build_runtime_debug_snapshot(
        config,
        model,
        run_history,
        progress_context=progress_context,
    )


def _log_runtime_debug_snapshot(snapshot: Mapping[str, Any]) -> None:
    parts = [
        f"display_trial={snapshot.get('display_trial')}",
        f"optuna_trial_number={snapshot.get('optuna_trial_number')}",
        f"grid_point_index={snapshot.get('grid_point_index')}",
        f"repeat={snapshot.get('repeat')}",
        f"attempt={snapshot.get('attempt')}",
        f"grid_params['{LAMBDA_CONFIG_PATH}']={snapshot.get('grid_model_lambda_coef')}",
        f"trial.params['{LAMBDA_CONFIG_PATH}']={snapshot.get('trial_params_model_lambda_coef')}",
        f"cfg.{LAMBDA_CONFIG_PATH}={snapshot.get('cfg_model_lambda_coef')}",
        f"model.lambda_coef={snapshot.get('model_lambda_coef')}",
        f"gumbel_bypass_enabled={snapshot.get('gumbel_bypass_enabled')}",
        f"gumbel_train_gate_mode={snapshot.get('gumbel_train_gate_mode')}",
        f"gumbel_eval_gate_mode={snapshot.get('gumbel_eval_gate_mode')}",
        f"run_name={snapshot.get('run_name')}",
        f"run_dir={snapshot.get('run_dir')}",
    ]
    print(" | ".join(parts))


def collect_batch_metrics(output, targets, model: nn.Module | None = None) -> dict[str, float]:
    """Compatibility helper kept for legacy imports and optional batch logging."""
    batch_metrics: dict[str, float] = {}

    for name in ("ce_loss", "regularization_loss", "loss"):
        value = _to_float(getattr(output, name, None))
        if value is not None:
            batch_metrics[name] = value

    logits = getattr(output, "logits", None)
    if isinstance(logits, torch.Tensor):
        accuracy = (logits.argmax(dim=-1) == targets).float().mean().item()
        batch_metrics["accuracy"] = float(accuracy)

    if model is None:
        return batch_metrics

    gumbel_modules = get_gumbel_modules(model)
    if not gumbel_modules:
        return batch_metrics

    real_means = []
    estim_means = []
    zero_means = []
    total_channels = 0
    total_real_active_channels = 0.0
    total_estim_active_channels = 0.0
    total_real_zero_channels = 0.0
    total_estim_zero_channels = 0.0
    for name, module in gumbel_modules.items():
        value = module.get_selection_probs().detach().cpu().reshape(-1)
        hard_active = (value > 0.5).float()
        num_channels = int(value.numel())
        estim_prob = float(value.mean().item())
        real_prob = float(hard_active.mean().item())
        zero_prob = 1.0 - estim_prob
        estim_active_channels = float(value.sum().item())
        estim_zero_channels = float(num_channels - estim_active_channels)
        real_active_channels = float(hard_active.sum().item())
        real_zero_channels = float(num_channels - real_active_channels)
        batch_metrics[f"{name}_avg_estim_prob"] = estim_prob
        batch_metrics[f"{name}_avg_real_prob"] = real_prob
        batch_metrics[f"{name}_avg_zero_prob"] = zero_prob
        batch_metrics[f"{name}_num_channels"] = num_channels
        batch_metrics[f"{name}_estim_active_channels"] = estim_active_channels
        batch_metrics[f"{name}_estim_zero_channels"] = estim_zero_channels
        batch_metrics[f"{name}_real_active_channels"] = real_active_channels
        batch_metrics[f"{name}_real_zero_channels"] = real_zero_channels
        estim_means.append(estim_prob)
        real_means.append(real_prob)
        zero_means.append(zero_prob)
        total_channels += num_channels
        total_real_active_channels += real_active_channels
        total_estim_active_channels += estim_active_channels
        total_real_zero_channels += real_zero_channels
        total_estim_zero_channels += estim_zero_channels

    if real_means:
        batch_metrics["average_layer_real_prob"] = float(sum(real_means) / len(real_means))
        batch_metrics["average_real_prob"] = float(total_real_active_channels / total_channels)
        batch_metrics["max_real_prob"] = float(max(real_means))
        batch_metrics["min_real_prob"] = float(min(real_means))
    if estim_means:
        batch_metrics["average_layer_estim_prob"] = float(sum(estim_means) / len(estim_means))
        batch_metrics["average_estim_prob"] = float(total_estim_active_channels / total_channels)
        batch_metrics["max_estim_prob"] = float(max(estim_means))
        batch_metrics["min_estimm_prob"] = float(min(estim_means))
    if zero_means:
        batch_metrics["average_layer_zero_prob"] = float(sum(zero_means) / len(zero_means))
        batch_metrics["average_zero_prob"] = float(total_estim_zero_channels / total_channels)
        batch_metrics["max_zero_prob"] = float(max(zero_means))
        batch_metrics["min_zero_prob"] = float(min(zero_means))
        batch_metrics["total_channels"] = total_channels
        batch_metrics["real_active_channels"] = total_real_active_channels
        batch_metrics["real_zero_channels"] = total_real_zero_channels
        batch_metrics["estim_active_channels"] = total_estim_active_channels
        batch_metrics["estim_zero_channels"] = total_estim_zero_channels

    return batch_metrics


@dataclass
class EarlyStoppingState:
    monitor: str
    mode: str
    patience: int
    min_epochs: int = 0
    min_delta: float = 0.0
    best_value: float | None = None
    best_epoch: int | None = None
    bad_epochs: int = 0

    def step(self, epoch: int, metrics: Mapping[str, float]) -> bool:
        if self.monitor not in metrics:
            available_metrics = ", ".join(sorted(metrics.keys()))
            raise KeyError(
                f"Early stopping monitor '{self.monitor}' is missing in metrics. "
                f"Available metrics: {available_metrics}"
            )

        current_value = float(metrics[self.monitor])
        if self.best_value is None:
            improved = True
        elif self.mode == "max":
            improved = current_value > self.best_value + self.min_delta
        else:
            improved = current_value < self.best_value - self.min_delta

        if improved:
            self.best_value = current_value
            self.best_epoch = epoch
            self.bad_epochs = 0
            return False

        self.bad_epochs += 1
        return epoch >= self.min_epochs and self.bad_epochs >= self.patience


@dataclass
class LambdaWarmupState:
    start_epoch: int
    initial_lambda_coef: float
    target_lambda_coef: float
    ramp_epochs: int = 1
    bypass_during_warmup: bool = True
    last_applied_lambda_coef: float | None = None
    last_applied_bypass: bool | None = None

    def apply_initial_state(self, model: nn.Module) -> None:
        self._apply(
            model,
            lambda_coef=self.initial_lambda_coef,
            bypass_gumbel=self.bypass_during_warmup,
            reason="init",
        )

    def step(self, epoch: int, model: nn.Module) -> bool:
        lambda_coef, bypass_gumbel, phase = self.resolve_epoch_state(epoch)
        return self._apply(
            model,
            lambda_coef=lambda_coef,
            bypass_gumbel=bypass_gumbel,
            reason=f"epoch={epoch} phase={phase}",
        )

    def resolve_epoch_state(self, epoch: int) -> tuple[float, bool, str]:
        epoch = int(epoch)
        if epoch < self.start_epoch:
            return self.initial_lambda_coef, self.bypass_during_warmup, "warmup"

        if self.ramp_epochs <= 1:
            return self.target_lambda_coef, False, "active"

        progress_steps = min(epoch - self.start_epoch + 1, self.ramp_epochs)
        progress = float(progress_steps) / float(self.ramp_epochs)
        lambda_coef = (
            self.initial_lambda_coef
            + (self.target_lambda_coef - self.initial_lambda_coef) * progress
        )
        phase = "ramp" if progress_steps < self.ramp_epochs else "active"
        return float(lambda_coef), False, phase

    def _apply(
        self,
        model: nn.Module,
        *,
        lambda_coef: float,
        bypass_gumbel: bool,
        reason: str,
    ) -> bool:
        lambda_coef = float(lambda_coef)
        bypass_gumbel = bool(bypass_gumbel)
        if (
            self.last_applied_lambda_coef is not None
            and self.last_applied_bypass is not None
            and abs(self.last_applied_lambda_coef - lambda_coef) < 1e-12
            and self.last_applied_bypass == bypass_gumbel
        ):
            return False

        _set_model_lambda_coef(
            model,
            lambda_coef,
            bypass_gumbel=bypass_gumbel,
        )
        self.last_applied_lambda_coef = lambda_coef
        self.last_applied_bypass = bypass_gumbel
        print(
            f"Lambda warmup update | {reason} | "
            f"lambda_coef={lambda_coef:.12g} | gumbel_bypass={bypass_gumbel}"
        )
        return True


@dataclass
class GateModeScheduleState:
    start_epoch: int
    initial_train_gate_mode: str
    target_train_gate_mode: str
    initial_eval_gate_mode: str
    target_eval_gate_mode: str
    last_applied_train_gate_mode: str | None = None
    last_applied_eval_gate_mode: str | None = None

    def apply_initial_state(self, model: nn.Module) -> None:
        self._apply(
            model,
            train_gate_mode=self.initial_train_gate_mode,
            eval_gate_mode=self.initial_eval_gate_mode,
            reason="init",
        )

    def step(self, epoch: int, model: nn.Module) -> bool:
        train_gate_mode, eval_gate_mode, phase = self.resolve_epoch_state(epoch)
        return self._apply(
            model,
            train_gate_mode=train_gate_mode,
            eval_gate_mode=eval_gate_mode,
            reason=f"epoch={epoch} phase={phase}",
        )

    def resolve_epoch_state(self, epoch: int) -> tuple[str, str, str]:
        epoch = int(epoch)
        if epoch < self.start_epoch:
            return self.initial_train_gate_mode, self.initial_eval_gate_mode, "warmup"
        return self.target_train_gate_mode, self.target_eval_gate_mode, "active"

    def _apply(
        self,
        model: nn.Module,
        *,
        train_gate_mode: str,
        eval_gate_mode: str,
        reason: str,
    ) -> bool:
        if (
            self.last_applied_train_gate_mode == str(train_gate_mode)
            and self.last_applied_eval_gate_mode == str(eval_gate_mode)
        ):
            return False

        _set_model_gumbel_gate_modes(
            model,
            train_gate_mode=str(train_gate_mode),
            eval_gate_mode=str(eval_gate_mode),
        )
        self.last_applied_train_gate_mode = str(train_gate_mode)
        self.last_applied_eval_gate_mode = str(eval_gate_mode)
        print(
            f"Gate mode schedule update | {reason} | "
            f"train_gate_mode={train_gate_mode} | eval_gate_mode={eval_gate_mode}"
        )
        return True


@dataclass
class BatchNormRecalibrationState:
    num_batches: int = 200
    reset_running_stats: bool = True
    train_gate_mode: str | None = "deterministic_hard"
    eval_gate_mode: str | None = "deterministic_hard"

    def __post_init__(self) -> None:
        self.num_batches = int(self.num_batches)
        if self.num_batches <= 0:
            raise ValueError("training_arguments.batchnorm_recalibration.num_batches must be >= 1.")

    def apply(
        self,
        model: nn.Module,
        dataloader: DataLoader,
        *,
        device: str,
        progress_context: ProgressContext | None = None,
        bn_only: bool = False,
    ) -> dict[str, Any]:
        batchnorm_modules = [
            module
            for module in model.modules()
            if isinstance(module, nn.modules.batchnorm._BatchNorm)
            and (not bn_only or module.track_running_stats)
        ]
        if not batchnorm_modules:
            info = {
                "enabled": True,
                "applied": False,
                "num_batches_requested": self.num_batches,
                "num_batches_processed": 0,
                "num_examples_processed": 0,
                "num_batchnorm_modules": 0,
                "reset_running_stats": bool(self.reset_running_stats),
                "train_gate_mode": self.train_gate_mode,
                "eval_gate_mode": self.eval_gate_mode,
                "reason": "no_batchnorm_modules",
            }
            if bn_only:
                info.update(
                    position="before_training", data_split="train",
                    bn_only=True, optimizer_steps=0,
                )
            parts: list[str] = []
            progress_prefix = _progress_prefix(progress_context)
            if progress_prefix is not None:
                parts.append(progress_prefix)
            parts.append(
                "BatchNorm recalibration"
                " | applied=False"
                f" | batches=0/{self.num_batches}"
                " | examples=0"
                " | bn_modules=0"
                " | reason=no_batchnorm_modules"
            )
            print(" | ".join(parts))
            return info

        gumbel_modules = get_gumbel_modules(model)
        original_training = bool(model.training)
        original_module_modes = [(module, module.training) for module in model.modules()]
        original_bn_momenta = [module.momentum for module in batchnorm_modules]
        original_train_gate_mode, original_eval_gate_mode = _resolve_model_gumbel_gate_modes(model)
        batches_processed = 0
        examples_processed = 0

        try:
            if self.reset_running_stats:
                for module in batchnorm_modules:
                    module.reset_running_stats()

            if gumbel_modules and (self.train_gate_mode is not None or self.eval_gate_mode is not None):
                _set_model_gumbel_gate_modes(
                    model,
                    train_gate_mode=self.train_gate_mode,
                    eval_gate_mode=self.eval_gate_mode,
                )

            if bn_only:
                model.eval()
                for module in batchnorm_modules:
                    module.train()
                    module.momentum = None
            else:
                model.train()

            if bn_only:
                from .pruning_measurement import isolated_diagnostic_rng
                rng_scope = isolated_diagnostic_rng(dataloader)
            else:
                rng_scope = nullcontext()
            with rng_scope, torch.no_grad():
                for batch in dataloader:
                    X, y = _extract_batch_tensors(batch)
                    X, y = X.to(device), y.to(device)
                    model(X, y)
                    batches_processed += 1
                    examples_processed += int(X.shape[0])
                    if batches_processed >= self.num_batches:
                        break
        finally:
            if gumbel_modules and (original_train_gate_mode is not None or original_eval_gate_mode is not None):
                _set_model_gumbel_gate_modes(
                    model,
                    train_gate_mode=original_train_gate_mode,
                    eval_gate_mode=original_eval_gate_mode,
                )

            if bn_only:
                for module, momentum in zip(batchnorm_modules, original_bn_momenta):
                    module.momentum = momentum
                for module, training in original_module_modes:
                    module.training = training
            elif original_training:
                model.train()
            else:
                model.eval()

        info = {
            "enabled": True,
            "applied": True,
            "num_batches_requested": self.num_batches,
            "num_batches_processed": batches_processed,
            "num_examples_processed": examples_processed,
            "num_batchnorm_modules": len(batchnorm_modules),
            "reset_running_stats": bool(self.reset_running_stats),
            "train_gate_mode": self.train_gate_mode,
            "eval_gate_mode": self.eval_gate_mode,
        }
        if bn_only:
            info.update(
                position="before_training",
                data_split="train",
                bn_only=True,
                optimizer_steps=0,
            )

        parts: list[str] = []
        progress_prefix = _progress_prefix(progress_context)
        if progress_prefix is not None:
            parts.append(progress_prefix)
        parts.append(
            "BatchNorm recalibration"
            f" | applied={info['applied']}"
            f" | batches={batches_processed}/{self.num_batches}"
            f" | examples={examples_processed}"
            f" | bn_modules={len(batchnorm_modules)}"
            f" | train_gate_mode={self.train_gate_mode}"
            f" | eval_gate_mode={self.eval_gate_mode}"
        )
        print(" | ".join(parts))
        return info


def _set_model_lambda_coef(
    model: nn.Module,
    lambda_coef: float,
    *,
    bypass_gumbel: bool | None = None,
) -> None:
    if hasattr(model, "set_lambda_coef"):
        model.set_lambda_coef(float(lambda_coef), bypass_gumbel=bypass_gumbel)
        return
    if not hasattr(model, "lambda_coef"):
        raise AttributeError("Configured lambda warmup requires a model with lambda_coef.")
    model.lambda_coef = float(lambda_coef)
    if bypass_gumbel is not None:
        for module in get_gumbel_modules(model).values():
            module.set_bypass(bool(bypass_gumbel))


def _set_model_gumbel_gate_modes(
    model: nn.Module,
    *,
    train_gate_mode: str | None = None,
    eval_gate_mode: str | None = None,
) -> None:
    if hasattr(model, "set_gumbel_gate_modes"):
        model.set_gumbel_gate_modes(
            train_gate_mode=train_gate_mode,
            eval_gate_mode=eval_gate_mode,
        )
        return

    gumbel_modules = get_gumbel_modules(model)
    if not gumbel_modules:
        raise AttributeError("Configured gate mode schedule requires a model with Gumbel modules.")
    for module in gumbel_modules.values():
        module.set_gate_modes(
            train_gate_mode=train_gate_mode,
            eval_gate_mode=eval_gate_mode,
        )


def _resolve_model_lambda_coef(model: nn.Module) -> float | None:
    return _to_float(getattr(model, "lambda_coef", None))


def _resolve_model_gumbel_bypass(model: nn.Module) -> float | None:
    gumbel_modules = get_gumbel_modules(model)
    if not gumbel_modules:
        return None
    return float(any(module.bypass for module in gumbel_modules.values()))


def _resolve_model_gumbel_gate_modes(model: nn.Module) -> tuple[str | None, str | None]:
    gumbel_modules = get_gumbel_modules(model)
    if not gumbel_modules:
        return None, None
    first_module = next(iter(gumbel_modules.values()))
    return (
        str(getattr(first_module, "train_gate_mode", None)),
        str(getattr(first_module, "eval_gate_mode", None)),
    )


def _load_model_checkpoint_for_evaluation(
    model: nn.Module,
    checkpoint_path: Path,
    *,
    device: str,
    gate_mode_schedule: GateModeScheduleState | None = None,
) -> dict[str, Any]:
    """Restore the model and non-state-dict settings used by an epoch checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])

    if "epoch_event" in checkpoint:
        from .pruning_resume import validate_epoch_eval_checkpoint
        validate_epoch_eval_checkpoint(checkpoint, model)
        return checkpoint

    extra_state = checkpoint.get("extra_state", {})
    lambda_coef = extra_state.get("model_lambda_coef")
    bypass_gumbel = extra_state.get("gumbel_bypass_enabled")
    if lambda_coef is not None:
        _set_model_lambda_coef(
            model,
            float(lambda_coef),
            bypass_gumbel=(
                bool(bypass_gumbel) if bypass_gumbel is not None else None
            ),
        )

    train_gate_mode = extra_state.get("gumbel_train_gate_mode")
    eval_gate_mode = extra_state.get("gumbel_eval_gate_mode")
    checkpoint_epoch = int(checkpoint["epoch"])
    if gate_mode_schedule is not None and (
        train_gate_mode is None or eval_gate_mode is None
    ):
        scheduled_train_mode, scheduled_eval_mode, _ = (
            gate_mode_schedule.resolve_epoch_state(checkpoint_epoch)
        )
        train_gate_mode = train_gate_mode or scheduled_train_mode
        eval_gate_mode = eval_gate_mode or scheduled_eval_mode
    if train_gate_mode is not None or eval_gate_mode is not None:
        _set_model_gumbel_gate_modes(
            model,
            train_gate_mode=train_gate_mode,
            eval_gate_mode=eval_gate_mode,
        )

    return checkpoint


def _progress_prefix(progress_context: ProgressContext | None = None) -> str | None:
    parts: list[str] = []
    if progress_context is not None:
        trial_number = progress_context.get("display_trial_idx", progress_context.get("trial_number"))
        trial_total = progress_context.get("trial_total")
        if trial_number is not None and trial_total is not None:
            parts.append(f"display_trial={trial_number}/{trial_total}")
        optuna_trial_number = progress_context.get("optuna_trial_number")
        if optuna_trial_number is not None:
            parts.append(f"optuna_trial_number={optuna_trial_number}")
        repeat_number = progress_context.get("repeat_number")
        repeat_total = progress_context.get("repeat_total")
        if repeat_number is not None and repeat_total is not None:
            parts.append(f"repeat={repeat_number}/{repeat_total}")
        attempt_number = progress_context.get("attempt_number")
        attempt_total = progress_context.get("attempt_total")
        if attempt_number is not None and attempt_total is not None:
            parts.append(f"attempt={attempt_number}/{attempt_total}")
    return " | ".join(parts) if parts else None


def _format_metric(value: Any) -> str:
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            value = value.detach().item()
        else:
            value = value.detach().mean().item()
    if isinstance(value, (int, float)):
        return f"{float(value):.4f}"
    return "n/a"


def _prefix_metric_keys(metrics: Mapping[str, Any], prefix: str) -> dict[str, Any]:
    normalized_prefix = str(prefix).strip()
    if not normalized_prefix:
        return dict(metrics)
    return {f"{normalized_prefix}_{key}": value for key, value in metrics.items()}


def _format_channel_count(value: Any) -> str:
    numeric = _to_float(value)
    if numeric is None:
        return "n/a"
    rounded = round(numeric)
    if abs(numeric - rounded) < 1e-9:
        return str(int(rounded))
    return f"{numeric:.2f}"


def _format_bool(value: Any) -> str:
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            value = value.detach().item()
        else:
            value = bool(value.detach().cpu().any().item())
    if isinstance(value, str):
        return "true" if value.strip().lower() in {"1", "true", "yes", "on"} else "false"
    return str(bool(value)).lower()


def _build_epoch_log_line(
    epoch: int,
    total_epochs: int,
    train_metrics: Mapping[str, Any],
    valid_metrics: Mapping[str, Any],
    train_time: float,
    valid_time: float,
    epoch_time: float,
    extra_metrics: Mapping[str, Any] | None = None,
    progress_context: ProgressContext | None = None,
) -> str:
    parts: list[str] = []
    progress_prefix = _progress_prefix(progress_context)
    if progress_prefix is not None:
        parts.append(progress_prefix)

    parts.extend(
        [
            f"Epoch {epoch}/{total_epochs}",
            f"timestamp_utc={datetime.now(timezone.utc).isoformat(timespec='milliseconds')}",
            f"train_loss={_format_metric(train_metrics.get('train_loss', train_metrics.get('train_ce_loss')))}",
            f"val_loss={_format_metric(valid_metrics.get('valid_loss', valid_metrics.get('valid_ce_loss')))}",
            f"val_acc={_format_metric(valid_metrics.get('valid_accuracy'))}",
            f"train_time={train_time:.2f}s",
            f"val_time={valid_time:.2f}s",
            f"epoch_time={epoch_time:.2f}s",
        ]
    )

    train_zero_prob = train_metrics.get("train_average_zero_prob")
    if train_zero_prob is not None:
        parts.append(f"train_zero={_format_metric(train_zero_prob)}")
    train_active_channels = train_metrics.get("train_estim_active_channels")
    train_total_channels = train_metrics.get("train_total_channels")
    if train_active_channels is not None and train_total_channels is not None:
        parts.append(
            f"train_open={_format_channel_count(train_active_channels)}/"
            f"{_format_channel_count(train_total_channels)}"
        )

    valid_zero_prob = valid_metrics.get("valid_average_zero_prob")
    if valid_zero_prob is not None:
        parts.append(f"val_zero={_format_metric(valid_zero_prob)}")
    valid_active_channels = valid_metrics.get("valid_estim_active_channels")
    valid_total_channels = valid_metrics.get("valid_total_channels")
    if valid_active_channels is not None and valid_total_channels is not None:
        parts.append(
            f"val_open={_format_channel_count(valid_active_channels)}/"
            f"{_format_channel_count(valid_total_channels)}"
        )

    extra_metrics = extra_metrics or {}
    lambda_coef = extra_metrics.get("lambda_coef")
    if lambda_coef is not None:
        parts.append(f"lambda={_format_metric(lambda_coef)}")

    adaptive_step = extra_metrics.get("adaptive_lambda_step")
    if adaptive_step is not None:
        parts.append(f"lambda_step={_format_metric(adaptive_step)}")

    adaptive_action = extra_metrics.get("adaptive_lambda_action")
    if adaptive_action:
        parts.append(f"lambda_action={adaptive_action}")

    recovery_active = extra_metrics.get("recovery_active")
    recovery_action = extra_metrics.get("recovery_action")
    recovery_active_flag = False
    if recovery_active is not None:
        recovery_active_flag = _format_bool(recovery_active) == "true"
        recovery_mode = "active" if recovery_active_flag else "idle"
        parts.append(f"recovery={recovery_mode}")
    if recovery_action:
        parts.append(f"recovery_action={recovery_action}")

    recovery_should_log_details = (
        recovery_active_flag
        or (recovery_action not in {None, "", "none"})
    )
    if recovery_should_log_details:
        recovery_epochs_left = extra_metrics.get("recovery_epochs_left")
        if recovery_epochs_left is not None:
            parts.append(f"recovery_left={_format_channel_count(recovery_epochs_left)}")
        recovery_open_bias = extra_metrics.get("recovery_open_bias")
        if recovery_open_bias is not None:
            parts.append(f"recovery_bias={_format_metric(recovery_open_bias)}")
        recovery_attempts = extra_metrics.get("recovery_attempts")
        if recovery_attempts is not None:
            parts.append(f"recovery_attempts={_format_channel_count(recovery_attempts)}")

    reference_acc = extra_metrics.get("reference_acc")
    if reference_acc is not None:
        parts.append(f"ref_acc={_format_metric(reference_acc)}")

    return " | ".join(parts)


def _build_post_recalibration_valid_log_line(
    valid_metrics: Mapping[str, Any],
    valid_time: float,
    progress_context: ProgressContext | None = None,
) -> str:
    parts: list[str] = []
    progress_prefix = _progress_prefix(progress_context)
    if progress_prefix is not None:
        parts.append(progress_prefix)

    parts.extend(
        [
            "Post-recalibration valid",
            f"val_loss={_format_metric(valid_metrics.get('valid_loss', valid_metrics.get('valid_ce_loss')))}",
            f"val_acc={_format_metric(valid_metrics.get('valid_accuracy'))}",
            f"val_time={valid_time:.2f}s",
        ]
    )

    valid_zero_prob = valid_metrics.get("valid_average_zero_prob")
    if valid_zero_prob is not None:
        parts.append(f"val_zero={_format_metric(valid_zero_prob)}")

    return " | ".join(parts)


def _extract_batch_tensors(batch: Any) -> tuple[torch.Tensor, torch.Tensor]:
    if not isinstance(batch, (list, tuple)) or len(batch) < 2:
        raise TypeError(
            "Expected dataloader batch to be a tuple/list of at least (inputs, targets)."
        )
    X, y = batch[0], batch[1]
    if not isinstance(X, torch.Tensor) or not isinstance(y, torch.Tensor):
        raise TypeError("BatchNorm recalibration expects tensor inputs and tensor targets.")
    return X, y


def _build_early_stopping(
    training_arguments: DictConfig,
    run_history: RunHistory | None,
) -> EarlyStoppingState | None:
    cfg = getattr(training_arguments, "early_stopping", None)
    if cfg is None or not bool(getattr(cfg, "enabled", False)):
        return None

    run_history_cfg = getattr(run_history.config, "run_history", None) if run_history is not None else None
    monitor = getattr(cfg, "monitor", None)
    if monitor is None and run_history_cfg is not None:
        monitor = getattr(run_history_cfg, "monitor", None)
    if monitor is None:
        raise ValueError(
            "training_arguments.early_stopping.monitor must be set, "
            "or run_history.monitor must be configured."
        )

    mode = str(
        getattr(
            cfg,
            "mode",
            getattr(run_history_cfg, "mode", "min") if run_history_cfg is not None else "min",
        )
    ).lower()
    if mode not in {"min", "max"}:
        raise ValueError("early_stopping.mode must be either 'min' or 'max'.")

    patience = int(getattr(cfg, "patience", 0))
    if patience <= 0:
        raise ValueError("training_arguments.early_stopping.patience must be > 0.")

    return EarlyStoppingState(
        monitor=str(monitor),
        mode=mode,
        patience=patience,
        min_epochs=int(getattr(cfg, "min_epochs", 0)),
        min_delta=float(getattr(cfg, "min_delta", 0.0)),
    )


def _build_lambda_warmup(training_arguments: DictConfig) -> LambdaWarmupState | None:
    cfg = getattr(training_arguments, "lambda_warmup", None)
    if cfg is None or not bool(getattr(cfg, "enabled", False)):
        return None

    start_epoch = int(getattr(cfg, "start_epoch"))
    if start_epoch <= 0:
        raise ValueError("training_arguments.lambda_warmup.start_epoch must be >= 1.")

    return LambdaWarmupState(
        start_epoch=start_epoch,
        initial_lambda_coef=float(getattr(cfg, "initial_lambda_coef", 0.0)),
        target_lambda_coef=float(getattr(cfg, "target_lambda_coef")),
        ramp_epochs=max(1, int(getattr(cfg, "ramp_epochs", 1))),
        bypass_during_warmup=bool(getattr(cfg, "bypass_during_warmup", True)),
    )


def _is_auto_log_step(value: Any) -> bool:
    return value is None or str(value).strip().lower() == "auto"


def _resolve_adaptive_lambda_log_step_init(
    training_arguments: DictConfig,
    adaptive_cfg: DictConfig,
    *,
    initial_lambda_coef: float,
    warmup_epochs: int,
    update_every_epochs: int,
) -> float:
    raw_value = getattr(adaptive_cfg, "log_step_init", "auto")
    if not _is_auto_log_step(raw_value):
        return float(raw_value)

    num_epochs = int(getattr(training_arguments, "num_epochs", 200))
    if num_epochs <= 0:
        raise ValueError("training_arguments.num_epochs must be > 0 for adaptive_lambda.log_step_init=auto.")
    if update_every_epochs <= 0:
        raise ValueError("adaptive_lambda.update_every_epochs must be >= 1.")
    if not math.isfinite(initial_lambda_coef) or initial_lambda_coef <= 0.0:
        raise ValueError(
            "adaptive_lambda.log_step_init=auto requires model.lambda_coef > 0."
        )
    if initial_lambda_coef >= AUTO_LOG_STEP_TARGET_LAMBDA:
        raise ValueError(
            "adaptive_lambda.log_step_init=auto requires model.lambda_coef "
            f"< {AUTO_LOG_STEP_TARGET_LAMBDA:g}."
        )

    epoch_fraction = float(getattr(
        adaptive_cfg, "auto_log_step_epoch_fraction", AUTO_LOG_STEP_EPOCH_FRACTION,
    ))
    if not math.isfinite(epoch_fraction) or not 0 < epoch_fraction <= 1:
        raise ValueError("adaptive_lambda.auto_log_step_epoch_fraction must be in (0, 1].")
    target_epoch = float(num_epochs) * epoch_fraction
    update_window = target_epoch - float(warmup_epochs)
    update_slots = math.floor(update_window / float(update_every_epochs))
    if update_slots <= 0:
        raise ValueError(
            "adaptive_lambda.log_step_init=auto requires at least one lambda update "
            "within the configured automatic-step horizon."
        )

    return math.log(AUTO_LOG_STEP_TARGET_LAMBDA / initial_lambda_coef) / float(update_slots)


def _build_adaptive_lambda(
    training_arguments: DictConfig,
    model: nn.Module,
    *,
    baseline_accuracy_by_epoch: Mapping[int, float] | None = None,
    adaptive_lambda_state: Mapping[str, Any] | None = None,
) -> AdaptiveLambdaController | None:
    cfg = getattr(training_arguments, "adaptive_lambda", None)
    if cfg is None or not bool(getattr(cfg, "enabled", False)):
        return None

    lambda_warmup_cfg = getattr(training_arguments, "lambda_warmup", None)
    if lambda_warmup_cfg is not None and bool(getattr(lambda_warmup_cfg, "enabled", False)):
        raise ValueError("adaptive_lambda and lambda_warmup cannot be enabled at the same time.")

    initial_lambda_coef = _resolve_model_lambda_coef(model)
    if initial_lambda_coef is None:
        raise ValueError("adaptive_lambda requires a model with a numeric lambda_coef.")
    control_mode = str(getattr(cfg, "control_mode", "legacy"))
    if control_mode == "accuracy_only":
        data = OmegaConf.to_container(cfg, resolve=True)
        allowed = {"enabled", "control_mode", "alpha_init", "alpha_min", "alpha_max",
                   "soft_drop", "hard_drop", "gap_window", "update_every_search_epochs",
                   "initial_search_warmup", "reentry_samples", "log_step"}
        unknown = set(data) - allowed
        if unknown:
            raise ValueError(f"accuracy_only rejects unknown/legacy controller options: {sorted(unknown)}")
        if baseline_accuracy_by_epoch is None:
            raise ValueError("accuracy_only requires a supplied immutable validation reference")
        if _is_auto_log_step(data.get("log_step", "auto")):
            restored_config = (
                adaptive_lambda_state.get("config")
                if isinstance(adaptive_lambda_state, Mapping)
                else None
            )
            if isinstance(restored_config, Mapping) and "log_step" in restored_config:
                data["log_step"] = float(restored_config["log_step"])
            else:
                stage_cfg = getattr(training_arguments, "accuracy_guided_stage", None)
                controller_horizon_epochs = (
                    getattr(stage_cfg, "controller_horizon_epochs", None)
                    if stage_cfg is not None
                    else None
                )
                auto_training_arguments = training_arguments
                if controller_horizon_epochs is not None:
                    auto_training_arguments = OmegaConf.create(
                        {"num_epochs": int(controller_horizon_epochs)}
                    )
                auto_cfg = OmegaConf.create({"log_step_init": "auto"})
                data["log_step"] = _resolve_adaptive_lambda_log_step_init(
                    auto_training_arguments,
                    auto_cfg,
                    initial_lambda_coef=float(initial_lambda_coef),
                    warmup_epochs=int(data["initial_search_warmup"]),
                    update_every_epochs=int(data["update_every_search_epochs"]),
                )
        kwargs = {key: value for key, value in data.items()
                  if key not in {"enabled", "control_mode", "alpha_init"}}
        return AccuracyOnlyLambdaController(initial_lambda_coef=initial_lambda_coef,
            reference_accuracy_by_epoch=baseline_accuracy_by_epoch, **kwargs)
    if control_mode != "legacy":
        raise ValueError(f"Unknown adaptive lambda control_mode: {control_mode}")
    recovery_cfg = getattr(cfg, "recovery", None)
    recovery_config = (
        OmegaConf.to_container(recovery_cfg, resolve=True)
        if recovery_cfg is not None
        else None
    )
    if get_AIG_modules(model) and bool((recovery_config or {}).get("enabled", False)):
        raise ValueError(
            "AIG adaptive lambda requires training_arguments.adaptive_lambda.recovery.enabled=false "
            "because open-bias recovery is only implemented for Gumbel selectors."
        )
    adaptive_log_step_max_epoch = getattr(cfg, "adaptive_log_step_max_epoch", None)

    lambda_max = getattr(cfg, "lambda_max", 80.0)
    warmup_epochs = int(getattr(cfg, "warmup_epochs", 10))
    update_every_epochs = int(getattr(cfg, "update_every_epochs", 3))
    log_step_init = _resolve_adaptive_lambda_log_step_init(
        training_arguments,
        cfg,
        initial_lambda_coef=float(initial_lambda_coef),
        warmup_epochs=warmup_epochs,
        update_every_epochs=update_every_epochs,
    )

    return AdaptiveLambdaController(
        initial_lambda_coef=initial_lambda_coef,
        reference_accuracy_by_epoch=baseline_accuracy_by_epoch,
        warmup_epochs=warmup_epochs,
        update_every_epochs=update_every_epochs,
        acc_window=int(getattr(cfg, "acc_window", 3)),
        lambda_min=float(getattr(cfg, "lambda_min", 1e-8)),
        lambda_max=None if lambda_max is None else float(lambda_max),
        log_step_init=log_step_init,
        log_step_min=float(getattr(cfg, "log_step_min", 0.04879016416943205)),
        adaptive_log_step_enabled=bool(getattr(cfg, "adaptive_log_step_enabled", False)),
        prune_rate_low_per_epoch=float(getattr(cfg, "prune_rate_low_per_epoch", 0.02)),
        prune_rate_high_per_epoch=float(getattr(cfg, "prune_rate_high_per_epoch", 0.07)),
        log_step_boost_factor=float(getattr(cfg, "log_step_boost_factor", 2.0)),
        log_step_max_boost_level=int(getattr(cfg, "log_step_max_boost_level", 2)),
        adaptive_log_step_max_epoch=(
            None
            if adaptive_log_step_max_epoch is None
            else int(adaptive_log_step_max_epoch)
        ),
        soft_drop=float(getattr(cfg, "soft_drop", 0.02)),
        hard_drop=float(getattr(cfg, "hard_drop", 0.05)),
        recovery_config=recovery_config,
    )


def _build_gate_mode_schedule(training_arguments: DictConfig) -> GateModeScheduleState | None:
    cfg = getattr(training_arguments, "gate_mode_schedule", None)
    if cfg is None or not bool(getattr(cfg, "enabled", False)):
        return None

    start_epoch = int(getattr(cfg, "start_epoch"))
    if start_epoch <= 0:
        raise ValueError("training_arguments.gate_mode_schedule.start_epoch must be >= 1.")

    initial_train_gate_mode = str(getattr(cfg, "initial_train_gate_mode"))
    target_train_gate_mode = str(getattr(cfg, "target_train_gate_mode"))
    initial_eval_gate_mode = str(
        getattr(cfg, "initial_eval_gate_mode", getattr(cfg, "initial_train_gate_mode"))
    )
    target_eval_gate_mode = str(
        getattr(cfg, "target_eval_gate_mode", getattr(cfg, "target_train_gate_mode"))
    )

    return GateModeScheduleState(
        start_epoch=start_epoch,
        initial_train_gate_mode=initial_train_gate_mode,
        target_train_gate_mode=target_train_gate_mode,
        initial_eval_gate_mode=initial_eval_gate_mode,
        target_eval_gate_mode=target_eval_gate_mode,
    )


def _build_batchnorm_recalibration(
    training_arguments: DictConfig,
) -> BatchNormRecalibrationState | None:
    cfg = getattr(training_arguments, "batchnorm_recalibration", None)
    if cfg is not None and not bool(getattr(cfg, "enabled", True)):
        return None

    return BatchNormRecalibrationState(
        num_batches=(
            200
            if cfg is None
            else int(getattr(cfg, "num_batches", 200))
        ),
        reset_running_stats=(
            True
            if cfg is None
            else bool(getattr(cfg, "reset_running_stats", True))
        ),
        train_gate_mode=(
            "deterministic_hard"
            if cfg is None
            else getattr(cfg, "train_gate_mode", "deterministic_hard")
        ),
        eval_gate_mode=(
            "deterministic_hard"
            if cfg is None
            else getattr(cfg, "eval_gate_mode", "deterministic_hard")
        ),
    )


def _build_pre_training_batchnorm_recalibration(
    training_arguments: DictConfig,
) -> BatchNormRecalibrationState | None:
    cfg = getattr(training_arguments, "pre_training_batchnorm_recalibration", None)
    if cfg is None or not bool(getattr(cfg, "enabled", False)):
        return None
    return BatchNormRecalibrationState(
        num_batches=int(getattr(cfg, "num_batches", 200)),
        reset_running_stats=True,
        train_gate_mode=None,
        eval_gate_mode=None,
    )


def _build_collapse_guard(training_arguments: DictConfig) -> CollapseGuard | None:
    cfg = getattr(training_arguments, "collapse_guard", None)
    if cfg is None or not bool(getattr(cfg, "enabled", False)):
        return None

    return CollapseGuard(
        min_epoch=int(getattr(cfg, "min_epoch", 35)),
        patience=int(getattr(cfg, "patience", 20)),
        min_epochs_since_best=int(
            getattr(cfg, "min_epochs_since_best", getattr(cfg, "patience", 20))
        ),
        acc_threshold_abs=float(getattr(cfg, "acc_threshold_abs", 0.15)),
        acc_threshold_rel=float(getattr(cfg, "acc_threshold_rel", 0.30)),
        loss_threshold=float(getattr(cfg, "loss_threshold", 2.25)),
        zero_threshold=float(getattr(cfg, "zero_threshold", 0.86)),
    )


@torch.inference_mode()
def evaluate(model: nn.Module,
             dataloader: DataLoader,
             metric: Multimetric,
             device: str,
             total_epochs: int,
             stage: str = "valid",
             epoch: int = 0,
             run_history: RunHistory | None = None,
             progress_context: ProgressContext | None = None):
    model.eval()

    for X, y in dataloader:
        X, y = X.to(device), y.to(device)
        output = model(X, y)
        if not torch.isfinite(output.logits).all() or not torch.isfinite(output.loss).all():
            raise FloatingPointError("Non-finite validation output/loss.")
        metric.update(X, output, y, model)


def _resolve_gradient_group_key(parameter_name: str) -> str:
    """Map a parameter name to a layer/block key, e.g. 'backbone.layer2.1.conv1.weight' -> 'layer2_1'."""
    parts = parameter_name.split(".")
    if parts and parts[0] == "backbone":
        parts = parts[1:]
    if len(parts) >= 2 and parts[0].startswith("layer") and parts[1].isdigit():
        return f"{parts[0]}_{parts[1]}"
    return parts[0] if parts else parameter_name


def _compute_block_gradient_norms(model: nn.Module) -> dict[str, float]:
    """L2 norm of the currently populated .grad tensors, grouped by residual block."""
    squared_norms_by_group: dict[str, float] = {}
    total_squared_norm = 0.0

    for name, parameter in model.named_parameters():
        if not parameter.requires_grad or parameter.grad is None:
            continue
        squared_norm = float(parameter.grad.detach().pow(2).sum().item())
        group_key = _resolve_gradient_group_key(name)
        squared_norms_by_group[group_key] = squared_norms_by_group.get(group_key, 0.0) + squared_norm
        total_squared_norm += squared_norm

    grad_norms = {
        f"grad_norm_{group_key}": math.sqrt(squared_norm)
        for group_key, squared_norm in squared_norms_by_group.items()
    }
    grad_norms["grad_norm_total"] = math.sqrt(total_squared_norm)
    return grad_norms


def train_epoch(model,
                optimizer: torch.optim.Optimizer,
                dataloaders: Dataloaders,
                metrics: Metrics,
                device: str,
                total_epochs: int,
                epoch: int = 0,
                run_history: RunHistory | None = None,
                scheduler_state: SchedulerState | None = None,
                progress_context: ProgressContext | None = None,
                gradient_norm_logger: GradientNormLogger | None = None,
                training_ledger: dict[str, Any] | None = None,
                epoch_measurements: dict[str, Any] | None = None) -> dict[str, float]:
    """Train for one epoch. Returns the epoch-average per-block gradient L2 norms."""
    model.train()

    grad_norm_sums: dict[str, float] = {}
    num_batches = 0
    gate_penalty_sum = 0.0
    training_examples = 0

    for batch_index, (X, y) in enumerate(dataloaders.train_dataloader):
        from .interruption import check_stop
        check_stop(epoch=epoch, batches=batch_index)
        X, y = X.to(device), y.to(device)
        output = model(X, y)
        if training_ledger is not None:
            training_ledger["consumed_training_examples"] += int(y.shape[0])
        training_examples += int(y.shape[0])
        # The explicit penalty retains tiny alpha contributions that can round
        # away when subtracting CE from the already summed FP32 total loss.
        actual_penalty = getattr(output, "reg_loss", None)
        if actual_penalty is None:
            actual_penalty = output.loss - output.ce_loss
        gate_penalty_sum += float(torch.as_tensor(actual_penalty).detach()) * int(y.shape[0])

        if not torch.isfinite(output.loss).all():
            raise FloatingPointError("Non-finite training loss; refusing optimizer update.")
        metrics.train_metrics.update(X, output, y, model)

        collect_gradient_norms = (
            gradient_norm_logger is not None
            and batch_index % gradient_norm_logger.every_n_batches == 0
        )
        if collect_gradient_norms:
            gradient_norm_logger.collect_autograd("ce", output.ce_loss)
            regularization_term = output.loss - output.ce_loss
            gradient_norm_logger.collect_autograd("regularization", regularization_term)
        output.loss.backward()

        for key, value in _compute_block_gradient_norms(model).items():
            if not math.isfinite(value):
                raise FloatingPointError("Non-finite gradient; refusing optimizer update.")
            grad_norm_sums[key] = grad_norm_sums.get(key, 0.0) + value
        num_batches += 1

        if collect_gradient_norms:
            gradient_norm_logger.collect_total()
        optimizer.step()
        if training_ledger is not None:
            training_ledger["optimizer_updates"] += 1
        if scheduler_state is not None and scheduler_state.interval == "batch":
            batch_metrics = collect_batch_metrics(output, y, model) if scheduler_state.needs_metric else {}
            scheduler_state.step(batch_metrics)
        optimizer.zero_grad()
        check_stop(epoch=epoch, batches=batch_index + 1)

    if epoch_measurements is not None:
        epoch_measurements["train_L_gate_mean"] = (gate_penalty_sum / training_examples
                                                   if training_examples else None)
    if num_batches == 0:
        return {}
    return {key: value / num_batches for key, value in grad_norm_sums.items()}


def _log_training_phase(
    epoch: int,
    total_epochs: int,
    phase: str,
    event: str,
    run_history: RunHistory | None,
    duration_sec: float | None = None,
) -> None:
    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "epoch": epoch,
        "total_epochs": total_epochs,
        "phase": phase,
        "event": event,
    }
    if duration_sec is not None:
        record["duration_sec"] = float(duration_sec)
    print(
        "Training phase | " + " | ".join(f"{key}={value}" for key, value in record.items()),
        flush=True,
    )
    run_dir = getattr(run_history, "run_dir", None)
    if run_dir is not None:
        with (Path(run_dir) / "phase_events.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")


def train(model: nn.Module,
          optimizer: torch.optim.Optimizer,
          scheduler_state: SchedulerState | None,
          dataloaders: Dataloaders,
          training_arguments: DictConfig,
          metrics,
          device: str,
          baseline_accuracy_reference: BaselineAccuracyReference | None = None,
          mlflow_logger=None,
          run_history: RunHistory | None = None,
          epoch_end_callback: EpochEndCallback | None = None,
          progress_context: ProgressContext | None = None,
          adaptive_lambda_state: Mapping[str, Any] | None = None,
          adaptive_epoch_offset: int = 0,
          adaptive_reference_by_epoch: Mapping[int, float] | None = None,
          training_ledger: dict[str, Any] | None = None,
          adaptive_rebase: Mapping[str, Any] | None = None,
          runtime_initialized_callback: Callable | None = None,
          exact_resume_checkpoint: Path | None = None) -> dict[str, Any]:

    model.to(device)
    last_train_metrics: dict[str, float] = {}
    last_valid_metrics: dict[str, float] = {}
    total_epochs = int(training_arguments.num_epochs)
    early_stopping = _build_early_stopping(training_arguments, run_history)
    lambda_warmup = _build_lambda_warmup(training_arguments)
    gate_mode_schedule = _build_gate_mode_schedule(training_arguments)
    batchnorm_recalibration = _build_batchnorm_recalibration(training_arguments)
    pre_training_batchnorm_recalibration = _build_pre_training_batchnorm_recalibration(
        training_arguments
    )
    collapse_guard = _build_collapse_guard(training_arguments)
    gradient_norm_cfg = getattr(training_arguments, "gradient_norm_logging", None)
    adaptive_lambda = _build_adaptive_lambda(
        training_arguments,
        model,
        baseline_accuracy_by_epoch=(
            adaptive_reference_by_epoch if adaptive_reference_by_epoch is not None else (
                baseline_accuracy_reference.accuracy_by_epoch
                if baseline_accuracy_reference is not None else None
            )
        ),
        adaptive_lambda_state=adaptive_lambda_state,
    )
    completed_epochs = 0
    stop_info: dict[str, Any] | None = None
    recalibration_info: dict[str, Any] | None = None
    pre_training_recalibration_info: dict[str, Any] | None = None
    if training_ledger is None:
        training_ledger = {"global_training_epoch": int(adaptive_epoch_offset),
            "search_epochs_consumed": 0, "optimizer_updates": 0, "consumed_training_examples": 0}
    if run_history is not None:
        run_history.training_ledger = training_ledger
    stage_metadata = OmegaConf.to_container(
        getattr(training_arguments, "accuracy_guided_stage", OmegaConf.create({})), resolve=True)
    epoch_events_enabled = bool(stage_metadata) or isinstance(adaptive_lambda, AccuracyOnlyLambdaController)

    def _apply_adaptive_lambda(target_model: nn.Module, lambda_coef: float) -> None:
        _set_model_lambda_coef(target_model, lambda_coef, bypass_gumbel=False)

    if adaptive_epoch_offset < 0:
        raise ValueError("adaptive_epoch_offset must be nonnegative.")
    if adaptive_lambda_state is not None:
        if adaptive_lambda is None:
            raise ValueError("Cannot restore adaptive lambda state with its controller disabled.")
        adaptive_lambda.load_state_dict(adaptive_lambda_state)
        if adaptive_lambda.last_epoch > adaptive_epoch_offset:
            raise ValueError("Adaptive lambda state is ahead of the requested epoch offset.")

    if adaptive_lambda is not None:
        if adaptive_rebase is not None:
            if not isinstance(adaptive_lambda, AccuracyOnlyLambdaController):
                raise ValueError("Explicit rebase requires accuracy_only controller")
            adaptive_lambda.rebase(**dict(adaptive_rebase),
                global_training_epoch=training_ledger["global_training_epoch"],
                search_epochs_consumed=training_ledger["search_epochs_consumed"])
        adaptive_lambda.apply_initial_state(
            model,
            apply_lambda=_apply_adaptive_lambda,
        )
        if run_history is not None:
            runtime_metadata = dict(run_history.runtime_metadata)
            if baseline_accuracy_reference is not None:
                runtime_metadata["adaptive_lambda_baseline"] = {
                    "root_dir": str(baseline_accuracy_reference.root_dir),
                    "history_path": str(baseline_accuracy_reference.history_path),
                    "metric_name": baseline_accuracy_reference.metric_name,
                    "num_epochs": len(baseline_accuracy_reference.accuracy_by_epoch),
                    "full_train_time_sec": baseline_accuracy_reference.full_train_time_sec,
                    "num_epochs_executed": baseline_accuracy_reference.num_epochs_executed,
                    "generated_for_current_run": baseline_accuracy_reference.generated_for_current_run,
                    "included_in_full_train_time": False,
                }
            runtime_metadata["adaptive_lambda"] = adaptive_lambda.summary_state()
            run_history.set_runtime_metadata(runtime_metadata)

    epoch_num = 1
    if exact_resume_checkpoint is not None:
        if adaptive_rebase is not None:
            raise ValueError("Exact resume is not a recovery-to-search handoff")
        if any(state is not None for state in (early_stopping, lambda_warmup,
                gate_mode_schedule, batchnorm_recalibration,
                pre_training_batchnorm_recalibration, collapse_guard)):
            raise ValueError("Exact resume of legacy auxiliary schedules/guards is unsupported")
        from .pruning_resume import restore_exact_epoch_checkpoint
        checkpoint = torch.load(exact_resume_checkpoint, map_location=device, weights_only=True)
        epoch_num = restore_exact_epoch_checkpoint(checkpoint, model=model, optimizer=optimizer,
            scheduler_state=scheduler_state, controller=adaptive_lambda, training_ledger=training_ledger,
            dataloader=dataloaders.train_dataloader, expected_stage=stage_metadata)
        if run_history is not None:
            run_history.restore_epoch_selection(checkpoint, Path(exact_resume_checkpoint))
        completed_epochs = epoch_num - 1
    if runtime_initialized_callback is not None:
        runtime_initialized_callback(model, adaptive_lambda)
    if pre_training_batchnorm_recalibration is not None:
        pre_training_recalibration_info = pre_training_batchnorm_recalibration.apply(
            model,
            dataloaders.train_dataloader,
            device=device,
            progress_context=progress_context,
            bn_only=True,
        )
        if run_history is not None:
            runtime_metadata = dict(run_history.runtime_metadata)
            runtime_metadata["pre_training_batchnorm_recalibration"] = (
                pre_training_recalibration_info
            )
            run_history.set_runtime_metadata(runtime_metadata)
    while epoch_num <= total_epochs:
        audit_seed = getattr(training_arguments, "audit_data_seed", None)
        if audit_seed is not None:
            # Independent DataLoader RNG: gate draws and model construction must
            # not change shuffling / worker augmentation seeds between jobs.
            data_epoch = int(getattr(training_arguments, "global_epoch_offset", 0)) + epoch_num
            dataloaders.train_dataloader.generator.manual_seed(int(audit_seed) + data_epoch)
            set_random_seed(int(audit_seed) + data_epoch)
        if lambda_warmup is not None:
            lambda_warmup.step(epoch_num, model)
        if gate_mode_schedule is not None:
            gate_mode_schedule.step(epoch_num, model)
        epoch_start_hook = getattr(model, "on_train_epoch_start", None)
        if callable(epoch_start_hook):
            epoch_start_hook(
                epoch=epoch_num,
                optimizer=optimizer,
                batches_per_epoch=len(dataloaders.train_dataloader),
            )
        epoch_started_at = perf_counter()

        train_started_at = perf_counter()
        _log_training_phase(epoch_num, total_epochs, "train", "start", run_history)

        gradient_norm_logger = (
            GradientNormLogger(
                model,
                log_per_layer=bool(getattr(gradient_norm_cfg, "log_per_layer", True)),
                every_n_batches=int(getattr(gradient_norm_cfg, "every_n_batches", 1)),
            )
            if gradient_norm_cfg is not None
            and bool(getattr(gradient_norm_cfg, "enabled", False))
            else None
        )
        epoch_measurements = {}
        epoch_grad_norms = train_epoch(
            model,
            optimizer,
            dataloaders,
            metrics,
            device,
            total_epochs=total_epochs,
            epoch=epoch_num,
            run_history=run_history,
            scheduler_state=scheduler_state,
            progress_context=progress_context,
            gradient_norm_logger=gradient_norm_logger,
            training_ledger=training_ledger,
            epoch_measurements=epoch_measurements,
        )
        training_ledger["global_training_epoch"] += 1
        if adaptive_lambda is not None:
            training_ledger["search_epochs_consumed"] += 1
        train_time = perf_counter() - train_started_at
        _log_training_phase(epoch_num, total_epochs, "train", "end", run_history, train_time)

        valid_started_at = perf_counter()
        _log_training_phase(epoch_num, total_epochs, "validation", "start", run_history)
        evaluate(
            model,
            dataloaders.valid_dataloader,
            metrics.valid_metrics,
            device,
            total_epochs=total_epochs,
            stage="valid",
            epoch=epoch_num,
            run_history=run_history,
            progress_context=progress_context,
        )
        valid_time = perf_counter() - valid_started_at
        _log_training_phase(epoch_num, total_epochs, "validation", "end", run_history, valid_time)
        post_epoch_started_at = perf_counter()
        _log_training_phase(epoch_num, total_epochs, "post_epoch", "start", run_history)

        train_metrics = dict(metrics.train_metrics.compute())
        if gradient_norm_logger is not None:
            train_metrics.update(gradient_norm_logger.compute())
        valid_metrics = dict(metrics.valid_metrics.compute())
        validation_end_hook = getattr(model, "on_validation_epoch_end", None)
        if callable(validation_end_hook):
            validation_end_hook(
                epoch=epoch_num,
                valid_metrics=valid_metrics,
                optimizer=optimizer,
            )
        train_metrics["lr"] = float(optimizer.param_groups[0]["lr"])
        for group in optimizer.param_groups:
            if group.get("name") == "pretrained":
                train_metrics["lr_pretrained"] = float(group["lr"])
        train_metrics.update(epoch_measurements)
        train_metrics.update({f"train_{key}": value for key, value in (epoch_grad_norms or {}).items()})
        last_train_metrics = train_metrics
        last_valid_metrics = valid_metrics
        observed_epoch_metrics = {
            **train_metrics,
            **valid_metrics,
        }

        best_checkpoint_extra_state = {
            "model_lambda_coef": _resolve_model_lambda_coef(model),
            "gumbel_bypass_enabled": _resolve_model_gumbel_bypass(model),
            "gumbel_train_gate_mode": _resolve_model_gumbel_gate_modes(model)[0],
            "gumbel_eval_gate_mode": _resolve_model_gumbel_gate_modes(model)[1],
        }
        evaluated_runtime = capture_eval_runtime(model)
        if epoch_events_enabled:
            from net_complexity.models.feature_selection import get_gate_regularization_diagnostics
            from net_complexity.metrics._channel_prob import survivor_channel_metrics
            gate_diagnostics = get_gate_regularization_diagnostics(
                model, float(_resolve_model_lambda_coef(model) or 0.0))
            survivor_metrics = survivor_channel_metrics(model)
        else:
            gate_diagnostics = {}
            survivor_metrics = {}

        if run_history is not None:
            run_history.log_channel_history(epoch_num, model)
            run_history.log_gate_history(epoch_num, "valid", model)

        if scheduler_state is not None and scheduler_state.interval == "epoch":
            scheduler_state.step(observed_epoch_metrics)

        updated_best = run_history is not None and run_history.should_update_best(epoch_num, valid_metrics)
        if updated_best and not epoch_events_enabled:
            run_history.save_checkpoint(
                "best.pt",
                model=model,
                optimizer=optimizer,
                epoch=epoch_num,
                metrics=observed_epoch_metrics,
                scheduler_state=scheduler_state,
                extra_state=best_checkpoint_extra_state,
            )

        controller_metrics: dict[str, Any] = {}
        if adaptive_lambda is not None:
            adaptive_step_result = adaptive_lambda.on_epoch_end(
                epoch=(training_ledger["global_training_epoch"]
                       if isinstance(adaptive_lambda, AccuracyOnlyLambdaController)
                       else adaptive_epoch_offset + epoch_num),
                model=model,
                valid_metrics=valid_metrics,
                apply_lambda=_apply_adaptive_lambda,
            )
            controller_metrics = dict(adaptive_step_result.metrics)
            if updated_best and not epoch_events_enabled:
                run_history.update_checkpoint_extra_state(
                    "best.pt", {"adaptive_lambda_state": adaptive_lambda.state_dict(),
                                "adaptive_global_epoch": adaptive_epoch_offset + epoch_num},
                )
            if run_history is not None:
                runtime_metadata = dict(run_history.runtime_metadata)
                runtime_metadata["adaptive_lambda"] = adaptive_lambda.summary_state()
                run_history.set_runtime_metadata(runtime_metadata)

        epoch_event = None
        if epoch_events_enabled:
            controller_state = adaptive_lambda.state_dict() if adaptive_lambda is not None else None
            held_state = stage_metadata.get("held_controller_state") if adaptive_lambda is None else None
            held_alpha = held_state["runtime"]["lambda_coef"] if held_state is not None else None
            if adaptive_lambda is None:
                controller_metrics.update(adaptive_lambda_action="hold",
                    adaptive_lambda_reason="physical_recovery_no_gates")
            clocks = {"global_training_epoch": training_ledger["global_training_epoch"],
                "search_epochs_consumed": training_ledger["search_epochs_consumed"],
                "local_search_epoch": (controller_metrics.get("local_search_epoch", 0))}
            epoch_event = {"version": 1, "epoch": epoch_num,
                "eval_runtime": evaluated_runtime, "continuation_runtime": capture_eval_runtime(model),
                "alpha_used": (held_alpha if held_state is not None
                               else best_checkpoint_extra_state["model_lambda_coef"]),
                "alpha_next": (held_alpha if held_state is not None else _resolve_model_lambda_coef(model)),
                "alpha_semantics": "held_base_no_gate_penalty" if held_state is not None else "search_base",
                "controller_after_feedback": held_state if held_state is not None else controller_state,
                "controller_updates_enabled": adaptive_lambda is not None,
                "controller_feedback": deepcopy(controller_metrics),
                "survivor_channel_metrics": survivor_metrics,
                "train_L_gate_mean": epoch_measurements.get("train_L_gate_mean"),
                "end_epoch_L_gate": gate_diagnostics["actual_L_gate"],
                "clocks": clocks, "consumed_ledger": deepcopy(training_ledger),
                "topology": gate_diagnostics,
                "provenance": {"stage": deepcopy(stage_metadata)}}
            if updated_best:
                # v3 publishes one complete epoch-event atomically. It never
                # exposes a best snapshot awaiting post-controller metadata.
                run_history.save_checkpoint("best.pt", model=model, optimizer=optimizer,
                    epoch=epoch_num, metrics=observed_epoch_metrics, scheduler_state=scheduler_state,
                    extra_state={**best_checkpoint_extra_state, "epoch_event": epoch_event,
                        **({"adaptive_lambda_state": controller_state,
                            "adaptive_global_epoch": training_ledger["global_training_epoch"]}
                           if controller_state is not None else {})})

        post_epoch_extra_metrics = {
            "lambda_used": best_checkpoint_extra_state["model_lambda_coef"],
            "lambda_next": _resolve_model_lambda_coef(model),
            "train_time_sec": float(train_time),
            "valid_time_sec": float(valid_time),
            "epoch_time_sec": float(perf_counter() - epoch_started_at),
            "model_lambda_coef": _resolve_model_lambda_coef(model),
            "gumbel_bypass_enabled": _resolve_model_gumbel_bypass(model),
            "global_training_epoch": training_ledger["global_training_epoch"],
            "search_epochs_consumed": training_ledger["search_epochs_consumed"],
            "optimizer_updates": training_ledger["optimizer_updates"],
            "consumed_training_examples": training_ledger["consumed_training_examples"],
            **({"gate_regularization_diagnostics": gate_diagnostics,
                "actual_L_gate": gate_diagnostics["actual_L_gate"]} if gate_diagnostics else {}),
            **survivor_metrics,
            **controller_metrics,
        }

        if mlflow_logger is not None:
            # Per-channel selector metrics (log_channel_zero_probs=true) are kept
            # in train_metrics/valid_metrics themselves (needed by
            # cyclic_channel_pruning and written to history.csv/summary.json as
            # before) but never pushed to MLflow — with hundreds of channels
            # across a ResNet50/101, that's hundreds of near-static scalar
            # graphs cluttering the MLflow UI for no benefit.
            mlflow_logger.log_metrics(_filter_channel_metrics(train_metrics), step=epoch_num)
            mlflow_logger.log_metrics(_filter_channel_metrics(valid_metrics), step=epoch_num)
            controller_numeric_metrics = {
                key: value
                for key, value in controller_metrics.items()
                if isinstance(value, (int, float))
            }
            if controller_numeric_metrics:
                mlflow_logger.log_metrics(controller_numeric_metrics, step=epoch_num)

        if run_history is not None:
            run_history.save_checkpoint(
                "last.pt",
                model=model,
                optimizer=optimizer,
                epoch=epoch_num,
                metrics={
                    **observed_epoch_metrics,
                    **controller_metrics,
                },
                scheduler_state=scheduler_state,
                extra_state={
                    **post_epoch_extra_metrics,
                    **({"epoch_event": epoch_event} if epoch_event is not None else {}),
                    **({"adaptive_lambda_state": adaptive_lambda.state_dict(),
                        "adaptive_global_epoch": adaptive_epoch_offset + epoch_num}
                       if adaptive_lambda is not None else {}),
                },
            )
            if epoch_event is not None:
                # Every evaluated epoch is available for best_feasible_compact.
                # Byte-copy the atomic last snapshot: no repeated RNG sampling.
                import shutil
                target = run_history.checkpoints_dir / f"epoch_{epoch_num:04d}.pt"
                temporary = target.with_suffix(".pt.tmp")
                shutil.copyfile(run_history.checkpoints_dir / "last.pt", temporary)
                temporary.replace(target)
                run_history.last_epoch_event = deepcopy(epoch_event)
            run_history.log_epoch(
                epoch_num,
                train_metrics,
                valid_metrics,
                extra_metrics=post_epoch_extra_metrics,
            )

        if epoch_end_callback is not None:
            epoch_end_callback(
                epoch_num,
                train_metrics,
                valid_metrics,
                model,
                optimizer,
                run_history,
            )

        collapse_detected: CollapseDetected | None = None
        if collapse_guard is not None:
            try:
                collapse_guard(
                    epoch_num,
                    train_metrics,
                    valid_metrics,
                    model,
                    optimizer,
                    run_history,
                )
            except CollapseDetected as exc:
                collapse_detected = exc
                stop_info = exc.as_dict()
                if mlflow_logger is not None:
                    mlflow_logger.log_params(stop_info)

        should_stop = False
        stop_message: str | None = None
        if early_stopping is not None:
            should_stop = early_stopping.step(epoch_num, valid_metrics)
            if should_stop:
                stop_message = (
                    f"Early stopping at epoch {epoch_num}: "
                    f"best {early_stopping.monitor}={early_stopping.best_value:.6f} "
                    f"at epoch {early_stopping.best_epoch}"
                )

        if collapse_detected is not None:
            should_stop = True
            stop_message = (
                f"Collapse detected at epoch {epoch_num}: "
                f"valid_accuracy={collapse_detected.valid_accuracy:.6f} | "
                f"valid_loss={collapse_detected.valid_loss:.6f} | "
                f"valid_average_zero_prob={collapse_detected.valid_average_zero_prob:.6f} | "
                f"best_val_acc_so_far={collapse_detected.best_val_acc_so_far:.6f} | "
                f"epochs_since_best={collapse_detected.epochs_since_best} | "
                f"consecutive_epochs={collapse_detected.consecutive_epochs}"
            )

        _log_training_phase(
            epoch_num, total_epochs, "post_epoch", "end", run_history,
            perf_counter() - post_epoch_started_at,
        )
        epoch_time = perf_counter() - epoch_started_at
        print(
            _build_epoch_log_line(
                epoch=epoch_num,
                total_epochs=total_epochs,
                train_metrics=train_metrics,
                valid_metrics=valid_metrics,
                extra_metrics=post_epoch_extra_metrics,
                train_time=train_time,
                valid_time=valid_time,
                epoch_time=epoch_time,
                progress_context=progress_context,
            )
        )
        if stop_message is not None:
            print(stop_message)

        if mlflow_logger is not None:
            mlflow_logger.log_metrics(
                {
                    "train_time_sec": float(train_time),
                    "valid_time_sec": float(valid_time),
                    "epoch_time_sec": float(epoch_time),
                },
                step=epoch_num,
            )

        metrics.train_metrics.reset()
        metrics.valid_metrics.reset()
        completed_epochs = epoch_num

        if should_stop:
            break
        epoch_num += 1

    final_epoch = completed_epochs or total_epochs
    if batchnorm_recalibration is not None:
        recalibration_info = batchnorm_recalibration.apply(
            model,
            dataloaders.train_dataloader,
            device=device,
            progress_context=progress_context,
        )
        if recalibration_info.get("applied"):
            recalibrated_valid_started_at = perf_counter()
            evaluate(
                model,
                dataloaders.valid_dataloader,
                metrics.valid_metrics,
                device,
                total_epochs=final_epoch,
                stage="valid",
                epoch=final_epoch,
                run_history=run_history,
                progress_context=progress_context,
            )
            recalibrated_valid_time = perf_counter() - recalibrated_valid_started_at
            recalibrated_valid_metrics = dict(metrics.valid_metrics.compute())
            metrics.valid_metrics.reset()
            last_valid_metrics = recalibrated_valid_metrics
            recalibration_info["post_recalibration_valid_metrics"] = dict(
                recalibrated_valid_metrics
            )
            recalibration_info["post_recalibration_valid_time_sec"] = float(
                recalibrated_valid_time
            )
            print(
                _build_post_recalibration_valid_log_line(
                    recalibrated_valid_metrics,
                    recalibrated_valid_time,
                    progress_context=progress_context,
                )
            )
            if mlflow_logger is not None:
                mlflow_logger.log_metrics(
                    _filter_channel_metrics(
                        _prefix_metric_keys(recalibrated_valid_metrics, "recalibrated")
                    ),
                    step=final_epoch,
                )
        if run_history is not None:
            runtime_metadata = dict(run_history.runtime_metadata)
            runtime_metadata["batchnorm_recalibration"] = recalibration_info
            run_history.set_runtime_metadata(runtime_metadata)
            if recalibration_info.get("applied"):
                run_history.update_last_epoch(
                    {
                        **_prefix_metric_keys(last_valid_metrics, "recalibrated"),
                        "recalibrated_valid_time_sec": float(
                            recalibration_info.get("post_recalibration_valid_time_sec", 0.0)
                        ),
                    }
                )
                run_history.save_checkpoint(
                    "last.pt",
                    model=model,
                    optimizer=optimizer,
                    epoch=final_epoch,
                    metrics={
                        **last_train_metrics,
                        **last_valid_metrics,
                    },
                    scheduler_state=scheduler_state,
                    extra_state={
                        "model_lambda_coef": _resolve_model_lambda_coef(model),
                        "gumbel_bypass_enabled": _resolve_model_gumbel_bypass(model),
                        **(adaptive_lambda.summary_state() if adaptive_lambda is not None else {}),
                        **({"adaptive_lambda_state": adaptive_lambda.state_dict(),
                            "adaptive_global_epoch": adaptive_epoch_offset + final_epoch}
                           if adaptive_lambda is not None else {}),
                    },
                )

    if not bool(getattr(training_arguments, "evaluate_test", True)):
        if run_history is not None:
            run_history.save_summary(
                final_train_metrics=last_train_metrics,
                final_valid_metrics=last_valid_metrics,
                test_metrics={},
                stop_info=stop_info,
            )
        return {
            "last_train_metrics": last_train_metrics,
            "last_valid_metrics": last_valid_metrics,
            "test_metrics": {},
            "test_evaluation_disabled": True,
            **({"pre_training_batchnorm_recalibration": pre_training_recalibration_info}
               if pre_training_recalibration_info is not None else {}),
            **({"adaptive_lambda": adaptive_lambda.summary_state()}
               if adaptive_lambda is not None else {}),
            **({"adaptive_lambda_state": adaptive_lambda.state_dict()}
               if adaptive_lambda is not None else {}),
            "training_ledger": deepcopy(training_ledger),
            "num_epochs_executed": completed_epochs,
            "full_train_time_sec": sum(
                float(row.get("epoch_time_sec", 0.0) or 0.0)
                for row in (run_history.history_records if run_history else [])
            ),
        }

    test_checkpoint_epoch = final_epoch
    if run_history is not None:
        best_checkpoint_path = run_history.checkpoints_dir / "best.pt"
        if not best_checkpoint_path.is_file():
            raise FileNotFoundError(
                "Cannot evaluate the best validation checkpoint because it was not "
                f"created: {best_checkpoint_path}"
            )
        best_checkpoint = _load_model_checkpoint_for_evaluation(
            model,
            best_checkpoint_path,
            device=device,
            gate_mode_schedule=gate_mode_schedule,
        )
        test_checkpoint_epoch = int(best_checkpoint["epoch"])
        runtime_metadata = dict(run_history.runtime_metadata)
        best_checkpoint_hook = getattr(model, "on_best_checkpoint_loaded", None)
        if callable(best_checkpoint_hook):
            postprocessing_info = best_checkpoint_hook(run_dir=run_history.run_dir)
            if isinstance(postprocessing_info, Mapping):
                runtime_metadata["model_postprocessing"] = dict(postprocessing_info)
        runtime_metadata["test_evaluation"] = {
            "checkpoint": str(best_checkpoint_path.relative_to(run_history.run_dir)),
            "checkpoint_epoch": test_checkpoint_epoch,
        }
        run_history.set_runtime_metadata(runtime_metadata)

    evaluate(
        model,
        dataloaders.test_dataloader,
        metrics.test_metrics,
        device,
        total_epochs=final_epoch,
        stage="test",
        epoch=test_checkpoint_epoch,
        run_history=run_history,
        progress_context=progress_context,
    )
    test_metrics = metrics.test_metrics.compute()
    if mlflow_logger is not None:
        mlflow_logger.log_metrics(
            _filter_channel_metrics(test_metrics),
            step=test_checkpoint_epoch,
        )
        mlflow_logger.log_model(model, model_name="final_model")
    if run_history is not None:
        run_history.save_summary(
            final_train_metrics=last_train_metrics,
            final_valid_metrics=last_valid_metrics,
            test_metrics=test_metrics,
            stop_info=stop_info,
        )
    metrics.test_metrics.reset()
    result = {
        "last_train_metrics": last_train_metrics,
        "last_valid_metrics": last_valid_metrics,
        "test_metrics": dict(test_metrics),
        "num_epochs_executed": completed_epochs,
        "full_train_time_sec": sum(
            float(record.get("epoch_time_sec", 0.0) or 0.0)
            for record in (run_history.history_records if run_history is not None else [])
        ),
    }
    if adaptive_lambda is not None:
        result["adaptive_lambda"] = adaptive_lambda.summary_state()
        result["adaptive_lambda_state"] = adaptive_lambda.state_dict()
    result["training_ledger"] = deepcopy(training_ledger)
    if recalibration_info is not None:
        result["batchnorm_recalibration"] = recalibration_info
    if pre_training_recalibration_info is not None:
        result["pre_training_batchnorm_recalibration"] = pre_training_recalibration_info
    if stop_info is not None:
        result.update(stop_info)
    return result


def resolve_device(config: DictConfig) -> str:
    requested_device = getattr(config, "device", None)
    if requested_device is None:
        return "cuda" if torch.cuda.is_available() else "cpu"
    if str(requested_device).startswith("cuda") and not torch.cuda.is_available():
        return "cpu"
    return str(requested_device)


def prepare_metrics(metrics: Metrics):
    metrics.train_metrics = BaseMetric() if len(
        metrics.train_metrics) == 0 else Multimetric(metrics.train_metrics, "train")
    metrics.valid_metrics = BaseMetric() if len(
        metrics.valid_metrics) == 0 else Multimetric(metrics.valid_metrics, "valid")
    metrics.test_metrics = BaseMetric() if len(
        metrics.test_metrics) == 0 else Multimetric(metrics.test_metrics, "test")
    return metrics


def log_training_metadata(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    run_history: RunHistory,
    mlflow_logger: MLflowLogger | None,
    config: DictConfig | None = None,
    runtime_snapshot: Mapping[str, Any] | None = None,
    optimizer_build_info: OptimizerBuildInfo | None = None,
) -> None:
    if mlflow_logger is None:
        return

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )
    params = {
        "run_history.run_id": run_history.run_id,
        "run_history.run_dir": str(run_history.run_dir),
        "model.total_parameters": total_params,
        "model.trainable_parameters": trainable_params,
        "optimizer.type": optimizer.__class__.__name__,
        "optimizer.lr": optimizer.param_groups[0].get("lr"),
        "optimizer.weight_decay": optimizer.param_groups[0].get("weight_decay", 0.0),
        "seed": getattr(config, "seed", None) if config is not None else None,
    }
    if runtime_snapshot is not None:
        params.update({
            "runtime.display_trial": runtime_snapshot.get("display_trial"),
            "runtime.optuna_trial_number": runtime_snapshot.get("optuna_trial_number"),
            "runtime.repeat": runtime_snapshot.get("repeat"),
            "runtime.attempt": runtime_snapshot.get("attempt"),
            "runtime.grid_model_lambda_coef": runtime_snapshot.get("grid_model_lambda_coef"),
            "runtime.trial_params_model_lambda_coef": runtime_snapshot.get("trial_params_model_lambda_coef"),
            "runtime.cfg_model_lambda_coef": runtime_snapshot.get("cfg_model_lambda_coef"),
            "runtime.model_lambda_coef": runtime_snapshot.get("model_lambda_coef"),
            "runtime.gumbel_bypass_enabled": runtime_snapshot.get("gumbel_bypass_enabled"),
            "runtime.run_name": runtime_snapshot.get("run_name"),
        })
    if optimizer_build_info is not None and optimizer_build_info.gate_weight_decay_scale is not None:
        params.update({
            "optimizer.gate_weight_decay_scale": optimizer_build_info.gate_weight_decay_scale,
            "optimizer.gate_param_group_enabled": optimizer_build_info.gate_param_group_enabled,
            "optimizer.num_gates": optimizer_build_info.num_gates,
            "optimizer.num_gate_param_tensors": optimizer_build_info.num_gate_param_tensors,
            "optimizer.gate_weight_decay": optimizer_build_info.gate_weight_decay,
        })
    if optimizer_build_info is not None and optimizer_build_info.pretrained_lr_scale is not None:
        params.update({
            "optimizer.pretrained_lr_scale": optimizer_build_info.pretrained_lr_scale,
            "optimizer.num_pretrained_param_tensors": optimizer_build_info.num_pretrained_param_tensors,
        })
    mlflow_logger.log_params({
        key: value for key, value in params.items() if value is not None
    })
    mlflow_logger.log_metrics(
        {
            "model.total_parameters": float(total_params),
            "model.trainable_parameters": float(trainable_params),
        },
        step=0,
    )


def log_run_artifacts(config: DictConfig, run_history: RunHistory, mlflow_logger: MLflowLogger | None) -> None:
    if mlflow_logger is None:
        return
    if not getattr(config, "mlflow", None) or not getattr(config.mlflow, "log_artifacts", False):
        return

    for artifact_path, artifact_dir in (
        (run_history.config_path, "run_history"),
        (run_history.history_path, "run_history"),
        (run_history.channel_history_path, "run_history"),
        (run_history.gate_history_path, "run_history"),
        (run_history.batch_history_path, "run_history"),
        (run_history.summary_path, "run_history"),
        (run_history.checkpoints_dir / "last.pt", "run_history/checkpoints"),
        (run_history.checkpoints_dir / "best.pt", "run_history/checkpoints"),
    ):
        if artifact_path.exists():
            mlflow_logger.log_artifact(str(artifact_path), artifact_dir)


def run_training(
    config: DictConfig,
    epoch_end_callback: EpochEndCallback | None = None,
    progress_context: ProgressContext | None = None,
    model_initializer: ModelInitializer | None = None,
    optimizer_initializer: OptimizerInitializer | None = None,
    scheduler_initializer: SchedulerInitializer | None = None,
    adaptive_lambda_state: Mapping[str, Any] | None = None,
    adaptive_epoch_offset: int = 0,
    adaptive_reference_by_epoch: Mapping[int, float] | None = None,
    training_ledger: dict[str, Any] | None = None,
    adaptive_rebase: Mapping[str, Any] | None = None,
    runtime_initialized_callback: Callable | None = None,
    exact_resume_checkpoint: Path | None = None,
) -> dict[str, Any]:
    if ((optimizer_initializer is not None or scheduler_initializer is not None)
            and exact_resume_checkpoint is not None):
        raise ValueError(
            "optimizer/scheduler initializers cannot be combined with exact_resume_checkpoint."
        )
    if (_adaptive_lambda_enabled(config.training_arguments)
            and OmegaConf.select(config, "training_arguments.adaptive_lambda.control_mode") == "accuracy_only"
            and adaptive_reference_by_epoch is None):
        raise ValueError("accuracy_only requires an explicit immutable reference; automatic dense training is forbidden")
    if adaptive_reference_by_epoch is not None:
        if not _adaptive_lambda_enabled(config.training_arguments):
            raise ValueError("External adaptive reference requires the adaptive controller enabled.")
        if _resolve_baseline_history_root(config.training_arguments) is not None:
            raise ValueError("External adaptive reference conflicts with baseline_history_dir.")
        if not adaptive_reference_by_epoch or any(
            int(epoch) < 1 or not math.isfinite(float(value)) or not 0 <= float(value) <= 1
            for epoch, value in adaptive_reference_by_epoch.items()
        ):
            raise ValueError("External adaptive reference must contain finite epoch accuracies in [0, 1].")
        # An explicitly supplied validation curve must never trigger hidden
        # baseline training outside the caller's total epoch budget.
        baseline_accuracy_reference = None
    else:
        baseline_accuracy_reference = _ensure_adaptive_baseline_reference(
            config, progress_context=progress_context,
        )
    resolved_seed = set_random_seed(getattr(config, "seed", None))
    device = resolve_device(config)

    depgraph_pruning_cfg = getattr(config, "depgraph_pruning", None)
    depgraph_pruning_enabled = (
        depgraph_pruning_cfg is not None
        and bool(getattr(depgraph_pruning_cfg, "enabled", False))
    )

    aig_static_pruning_cfg = getattr(config, "aig_static_pruning", None)
    aig_static_pruning_enabled = (
        aig_static_pruning_cfg is not None
        and bool(getattr(aig_static_pruning_cfg, "enabled", False))
    )

    channel_pruning_cfg = getattr(config, "channel_pruning", None)
    pruning_enabled = (
        channel_pruning_cfg is not None
        and bool(getattr(channel_pruning_cfg, "enabled", True))
    )

    apply_soft_channel_mask = False
    if depgraph_pruning_enabled:
        # DepGraph baseline: build a torch-pruning-pruned model from a plain
        # trained checkpoint instead of instantiating the full model from config.
        from net_complexity.models.depgraph_pruning import (
            build_depgraph_pruned_model_from_config,
        )
        model = build_depgraph_pruned_model_from_config(config, depgraph_pruning_cfg, device=device)
    elif aig_static_pruning_enabled:
        # Classic-AIG static baseline: convert a trained aig_classic checkpoint
        # into a genuinely static, structurally pruned model (see
        # models/aig_static_pruning.py) instead of instantiating the full
        # (dynamically gated) model from config.
        from net_complexity.models.aig_static_pruning import (
            build_static_aig_model_from_config,
        )
        model = build_static_aig_model_from_config(config, aig_static_pruning_cfg, device=device)
    elif pruning_enabled and bool(getattr(channel_pruning_cfg, "structural", False)):
        # Structural pruning: build a physically narrowed model from scratch
        # instead of instantiating the full model from config.
        from net_complexity.models.channel_pruning import (
            build_structurally_pruned_model_from_config,
        )
        model = build_structurally_pruned_model_from_config(config, channel_pruning_cfg)
    else:
        # Standard path: instantiate from config. A cyclic weight initializer,
        # when supplied, must run before the cumulative soft mask is re-applied:
        # the previous checkpoint contains the previous cycle's channel_mask
        # buffers and must not be allowed to undo newly committed drops.
        model = instantiate(config.model)
        apply_soft_channel_mask = pruning_enabled

    if model_initializer is not None:
        model_initializer(model)

    if apply_soft_channel_mask:
        from net_complexity.models.channel_pruning import apply_channel_mask_from_config
        apply_channel_mask_from_config(model, channel_pruning_cfg)

    layer_skipping_cfg = getattr(config, "layer_skipping", None)
    if layer_skipping_cfg is not None and bool(getattr(layer_skipping_cfg, "enabled", True)):
        from net_complexity.models.layer_skipping import apply_layer_skipping_from_config
        apply_layer_skipping_from_config(model, layer_skipping_cfg)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[model] Parameters: {total_params:,} total | {trainable_params:,} trainable")

    model = model.to(device)
    lambda_warmup = _build_lambda_warmup(config.training_arguments)
    if lambda_warmup is not None and _adaptive_lambda_enabled(config.training_arguments):
        raise ValueError("adaptive_lambda and lambda_warmup cannot be enabled at the same time.")
    if lambda_warmup is not None:
        lambda_warmup.apply_initial_state(model)
    gate_mode_schedule = _build_gate_mode_schedule(config.training_arguments)
    if gate_mode_schedule is not None:
        gate_mode_schedule.apply_initial_state(model)
    if not bool(getattr(config.training_arguments, "evaluate_test", True)):
        # Fail closed for unsupported factories, rather than silently build test.
        dataloaders = instantiate(config.dataloaders, include_test=False)
    else:
        dataloaders = instantiate(config.dataloaders)
    optimizer, optimizer_build_info = _build_optimizer(config, model)
    optimizer_initialization = None
    if optimizer_initializer is not None:
        initialized = optimizer_initializer(model, optimizer)
        optimizer_initialization = dict(initialized or {})
    scheduler_state = _build_scheduler(config, optimizer)
    scheduler_initialization = None
    if scheduler_initializer is not None:
        initialized = scheduler_initializer(model, optimizer, scheduler_state)
        scheduler_initialization = dict(initialized or {})
    metrics = prepare_metrics(instantiate(config.metrics))
    mlflow_logger = MLflowLogger(config) if _is_mlflow_enabled(config) else None
    run_history = RunHistory(config)
    run_history.train_dataloader_generator = getattr(dataloaders.train_dataloader, "generator", None)
    runtime_snapshot = _assert_runtime_lambda_consistency(
        config,
        model,
        run_history,
        progress_context=progress_context,
    )
    runtime_snapshot["measurement_conditions"] = {
        "device": device,
        "batch_size": OmegaConf.select(config, "dataloaders.batch_size"),
        "precision": (
            OmegaConf.select(config, "training_arguments.precision")
            or OmegaConf.select(config, "precision")
            or "fp32"
        ),
        "parallel_training": False,
    }
    runtime_snapshot["model_parameters"] = {
        "total": int(total_params),
        "trainable": int(trainable_params),
    }
    runtime_snapshot["model_initializer_applied"] = model_initializer is not None
    search_handoff = OmegaConf.select(config, "training_arguments.search_handoff")
    if search_handoff is not None:
        runtime_snapshot["search_handoff"] = OmegaConf.to_container(search_handoff, resolve=True)
    runtime_snapshot["optimizer_initializer_applied"] = optimizer_initializer is not None
    if optimizer_initialization is not None:
        runtime_snapshot["optimizer_initialization"] = optimizer_initialization
    runtime_snapshot["scheduler_initializer_applied"] = scheduler_initializer is not None
    if scheduler_initialization is not None:
        runtime_snapshot["scheduler_initialization"] = scheduler_initialization
    if baseline_accuracy_reference is not None:
        runtime_snapshot["adaptive_lambda_baseline"] = {
            "root_dir": str(baseline_accuracy_reference.root_dir),
            "history_path": str(baseline_accuracy_reference.history_path),
            "metric_name": baseline_accuracy_reference.metric_name,
            "num_epochs": len(baseline_accuracy_reference.accuracy_by_epoch),
            "full_train_time_sec": baseline_accuracy_reference.full_train_time_sec,
            "num_epochs_executed": baseline_accuracy_reference.num_epochs_executed,
            "generated_for_current_run": baseline_accuracy_reference.generated_for_current_run,
            "included_in_full_train_time": False,
        }
    run_history.set_runtime_metadata(runtime_snapshot)
    _log_runtime_debug_snapshot(runtime_snapshot)

    result: dict[str, Any]
    if mlflow_logger is not None:
        mlflow_logger.setup()
        log_training_metadata(
            model,
            optimizer,
            run_history,
            mlflow_logger,
            config=config,
            runtime_snapshot=runtime_snapshot,
            optimizer_build_info=optimizer_build_info,
        )

    try:
        result = train(
            model,
            optimizer,
            scheduler_state,
            dataloaders,
            config.training_arguments,
            metrics,
            device,
            baseline_accuracy_reference=baseline_accuracy_reference,
            mlflow_logger=mlflow_logger,
            run_history=run_history,
            epoch_end_callback=epoch_end_callback,
            progress_context=progress_context,
            adaptive_lambda_state=adaptive_lambda_state,
            adaptive_epoch_offset=adaptive_epoch_offset,
            adaptive_reference_by_epoch=adaptive_reference_by_epoch,
            training_ledger=training_ledger,
            adaptive_rebase=adaptive_rebase,
            runtime_initialized_callback=runtime_initialized_callback,
            exact_resume_checkpoint=exact_resume_checkpoint,
        )
    except TrainingInterrupted as exc:
        run_history.save_checkpoint(
            "interrupted.pt", model=model, optimizer=optimizer,
            epoch=exc.epoch, metrics={}, scheduler_state=scheduler_state,
            extra_state={"status": "interrupted", "completed_epochs": exc.epoch - 1,
                         "batches_in_partial_epoch": exc.batches,
                         "consumed_ledger": deepcopy(getattr(run_history, "training_ledger", {})),
                         "resume_status": "partial_epoch_exact_resume_unsupported"},
        )
        raise
    finally:
        log_run_artifacts(config, run_history, mlflow_logger)
        if mlflow_logger is not None:
            mlflow_logger.close()

    result.update({
        "run_id": run_history.run_id,
        "run_dir": str(run_history.run_dir),
        "best_metric_name": run_history.best_metric_name,
        "best_metric_value": run_history.best_metric_value,
        "best_epoch": run_history.best_epoch,
        "seed": resolved_seed,
        "model_parameters": {
            "total": int(total_params),
            "trainable": int(trainable_params),
        },
    })
    if baseline_accuracy_reference is not None:
        result["adaptive_lambda_baseline"] = {
            "root_dir": str(baseline_accuracy_reference.root_dir),
            "history_path": str(baseline_accuracy_reference.history_path),
            "metric_name": baseline_accuracy_reference.metric_name,
            "num_epochs": len(baseline_accuracy_reference.accuracy_by_epoch),
            "full_train_time_sec": baseline_accuracy_reference.full_train_time_sec,
            "num_epochs_executed": baseline_accuracy_reference.num_epochs_executed,
            "generated_for_current_run": baseline_accuracy_reference.generated_for_current_run,
            "included_in_full_train_time": False,
        }
    return result

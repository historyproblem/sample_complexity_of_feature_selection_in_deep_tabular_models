"""Strict adapters for shared-search compact-model comparison protocols.

The iterative protocol schema and runtime remain untouched. One-shot execution
uses a validation-only recent-epoch fallback when the quality threshold has no
feasible search checkpoint.
"""
from __future__ import annotations

from pathlib import Path
from copy import deepcopy
import json
import re

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from .accuracy_guided_config import (
    ROOT, resolved_v3, validate_config_v3, validate_inputs as _validate_v3_inputs,
)

PROTOCOL = "pruning_v3_one_shot_60_90"
ABLATION_PROTOCOL = "pruning_v3_size_ablations_60_90"
FIXED_LAMBDA_GRIDS = ((0.0001, 0.001, 0.01, 0.1), (0.25, 0.5, 1.0, 2.0))
FIXED_SEARCH_LAMBDAS = tuple(value for grid in FIXED_LAMBDA_GRIDS for value in grid)
TIMING_ABLATION = "warmup_init_grid_v1"
STEP_ABLATION = "lambda_5m_10m_v1"
STEP_INITS = (0.01, 0.003, 0.001)
STEP_VALUES = (0.6907755278982137, 0.9210340371976183)
STEP_THRESHOLDS = {"5m": (0.01, 0.03), "10m": (0.00025, 0.0034)}
A5_ABLATION = "lambda_a5_extension_v1"
# Nominal size labels only. Always keep the actual validation-selected size.
A5_THRESHOLDS = {"12m": (0.00025, 0.0032), "16m": (0.00025, 0.0018), "21m": (0.00025, 0.001)}
TWO_MODES_ABLATION = "lambda_two_modes_12h_v1"
# (initial lambda, soft drop, hard drop). Only the weak 0.32 pp counterpart is new.
TWO_MODES = {
    "strong_A2": (0.01, 0.005, 0.03),
    "weak_A6": (0.001, 0.000125, 0.0031),
    "strong_A6": (0.01, 0.000125, 0.0031),
    "weak_A2": (0.001, 0.005, 0.03),
    "weak_032": (0.001, 0.00025, 0.0032),
}
HANDOFF_PROTOCOL = "pruning_v3_optimizer_scheduler_handoff_60_90"
MAPPED_REPEATS_PROTOCOL = "pruning_v3_mapped_optimizer_fresh_scheduler_repeats2_60_90"
QUALITY_RECOVERY_PROTOCOL = "pruning_v3_quality_recovery_single_60_90"
EPOCH_SPLIT_SEARCH_PROTOCOL = "pruning_v3_one_shot_epoch_split_150"
EPOCH_SPLIT_RECOVERY_PROTOCOL = "pruning_v3_quality_recovery_epoch_split_150"
SEARCH_PROTOCOLS = {PROTOCOL, EPOCH_SPLIT_SEARCH_PROTOCOL}
QUALITY_RECOVERY_PROTOCOLS = {QUALITY_RECOVERY_PROTOCOL, EPOCH_SPLIT_RECOVERY_PROTOCOL}
AUTHORIZED_EPOCH_SPLITS = {(30, 120), (45, 105), (60, 90), (75, 75), (90, 60)}
CONFIG_NAME = "experiment/pruning_v3/one_shot_60_90_inherited_vs_scratch"
HANDOFF_CONFIG_NAME = "experiment/pruning_v3/optimizer_scheduler_handoff_60_90_repeats2"
MAPPED_REPEATS_CONFIG_NAME = "experiment/pruning_v3/target5m_mapped_recovery_repeats2"
QUALITY_RECOVERY_CONFIG_NAME = "experiment/pruning_v3/target5m_quality_recovery90"
OUTPUT_NAME = "one_shot_60_90_inherited_vs_scratch"
HANDOFF_OUTPUT_NAME = "optimizer_scheduler_handoff_60_90_repeats2"
MAPPED_REPEATS_OUTPUT_NAME = "target5m_mapped_recovery_repeats2"
QUALITY_RECOVERY_OUTPUT_NAME = "target5m_quality_recovery90"
MAPPED_OPTIMIZER = "mapped_adamw_moments_and_step"
FRESH_SCHEDULER = "fresh_final_stage_cosine"
RESUMED_SCHEDULER = "continue_selected_checkpoint_cosine"


def _require(condition, message):
    if not condition:
        raise ValueError(f"Invalid one-shot pruning configuration: {message}")


def dense_source_paths(source):
    """Locate reference metadata and its original initializer, without loading weights.

    Accept the original dense run tree or its self-contained adaptive copy.
    Never follow historical absolute paths or discover/select a different run.
    """
    _require(bool(str(source).strip()), "dense source must be a directory path")
    source = Path(source).expanduser().resolve()
    _require(not source.is_file(), "dense source must be a directory, not a checkpoint file")
    job = source if source.name == "J1_dense_control" or (source / "pilot_state.json").is_file() else source / "J1_dense_control"
    root = job.parent
    history, config = job / "global_history.csv", job / "resolved_config.yaml"
    bundled_history = root / "adaptive_reference_history.csv"
    bundled_config = root / "J1_dense_control_resolved.yaml"
    # Select a complete known layout, never mix partial metadata pairs silently.
    if (not history.exists() and not config.exists()
            and bundled_history.is_file() and bundled_config.is_file()):
        history, config = bundled_history, bundled_config
    return {"history_path": str(history), "state_path": str(job / "pilot_state.json"),
            "config_path": str(config), "initializer_path": str(root / "shared_random_seed42.pt")}


def compose_config(config_name=CONFIG_NAME, overrides=None, *, dense_source=None):
    name = str(config_name).removesuffix(".yaml")
    _require(re.fullmatch(r"[A-Za-z0-9_-]+(?:/[A-Za-z0-9_-]+)*", name) is not None,
             "config name must be a relative Hydra config path without traversal")
    source_overrides = []
    if dense_source is not None:
        for key, value in dense_source_paths(dense_source).items():
            field = ("accuracy_guided.initializer.path" if key == "initializer_path"
                     else f"accuracy_guided.reference.{key}")
            source_overrides.append(f"{field}={json.dumps(value)}")
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base=None):
        return compose(config_name=name, overrides=source_overrides + list(overrides or []))


def to_v3_config(config):
    """Copy the shared engine/reference schema, never mutate the caller's config."""
    plain = OmegaConf.to_container(config, resolve=True) if OmegaConf.is_config(config) else deepcopy(dict(config))
    _require(isinstance(plain, dict) and "one_shot" in plain, "one_shot mapping is required")
    one = plain.pop("one_shot")
    if one.get("protocol") in {
        HANDOFF_PROTOCOL, MAPPED_REPEATS_PROTOCOL, *QUALITY_RECOVERY_PROTOCOLS,
    }:
        # The shared v3 validator predates per-branch state policies and accepts
        # only its historical restart token. The one-shot adapter validates the
        # truthful public token before normalizing this private compatibility copy.
        plain["accuracy_guided"]["stage_plan"][2]["restart_policy"] = "adamw_cosine_restart"
    if "fixed_search_lambda" in one:
        # The shared schema is an adaptive blueprint. The public one-shot config
        # and actual search stage explicitly disable feedback for this comparator.
        plain["training_arguments"]["adaptive_lambda"]["enabled"] = True
    return OmegaConf.create(plain)


def validate_config(config):
    plain = OmegaConf.to_container(config, resolve=True) if OmegaConf.is_config(config) else config
    _require(isinstance(plain, dict), "root must be a mapping")
    one = plain.get("one_shot")
    _require(isinstance(one, dict), "one_shot mapping is required")
    protocol = one.get("protocol")
    if protocol == ABLATION_PROTOCOL:
        fixed = "fixed_search_lambda" in one
        night = "night_size_window_sweep" in one
        weak_initial = "lambda_initialization_ablation" in one
        timing = "lambda_timing_ablation" in one
        if timing:
            _require(one["lambda_timing_ablation"] == TIMING_ABLATION, "unknown lambda timing ablation")
        _keys = {
            "protocol", "search_epochs", "final_epochs", "branches",
            "scratch_initialization", "inherited_optimizer_state", "random_mask_seed",
            "search_scheduler_eta_min", "search_selection_last_epochs",
            "search_selection_bn_calibration_batches",
        }
        step_grid = "lambda_step_ablation" in one
        if step_grid:
            _keys.add("lambda_step_ablation")
        if timing:
            _keys.add("lambda_timing_ablation")
        if night:
            _keys.add("night_size_window_sweep")
        if weak_initial:
            _keys.add("lambda_initialization_ablation")
        if fixed:
            _keys.add("fixed_search_lambda")
        _require(set(one) == _keys, "size-ablation fields differ")
        block = plain["model"]["backbone"]["resnet_block"]
        internal = block.get("gate_internal_width") is True and block.get("gate_output") is False
        output = block.get("gate_internal_width") is False and block.get("gate_output") is True
        _require(internal or output, "size ablation requires exactly internal or output gates")
        if block.get("train_gate_mode") == "gumbel_hard":
            _require(internal and block.get("beta") == 1.0 and block.get("temperature") == 1.0,
                     "stochastic size ablations require internal gates, Gumbel beta=1 and temperature=1")
        inherited_stochastic = (internal and block.get("train_gate_mode") == "gumbel_hard"
                                and one["branches"] == ["inherited"])
        if fixed:
            _require(not timing and inherited_stochastic, "fixed lambda is an inherited-only stochastic ablation")
            _require(plain["training_arguments"]["adaptive_lambda"]["enabled"] is False,
                     "fixed search must explicitly disable adaptive feedback")
            _require(type(one["fixed_search_lambda"]) in (int, float)
                     and one["fixed_search_lambda"] in FIXED_SEARCH_LAMBDAS
                     and plain["model"]["lambda_coef"] == one["fixed_search_lambda"]
                     and plain["training_arguments"]["adaptive_lambda"]["alpha_init"] == one["fixed_search_lambda"],
                     "fixed search lambda must match the approved coefficient")
        if night:
            _require(not fixed and not timing and not weak_initial and inherited_stochastic
                     and one["night_size_window_sweep"] in {"target4_v1", "target4_wide_v2", "target4_quality8_v1", "night_triplets8_v1"}, "Invalid night-size-window ablation")
            triplet_night = one["night_size_window_sweep"] == "night_triplets8_v1"
            quality_night = one["night_size_window_sweep"] == "target4_quality8_v1"
            wide_night = one["night_size_window_sweep"] == "target4_wide_v2"
            night_modes = ({"paper_resnet50"} if quality_night or triplet_night else
                           {"paper_resnet50", "paper_resnet50_p88", "paper_resnet50_p73"} if wide_night
                           else {"paper_resnet50", "paper_resnet50_p95"})
            night_lambdas = (.0006, .001) if triplet_night else (.0003, .001) if quality_night else (.001, .01) if wide_night else (.001, .003, .01)
            if quality_night or triplet_night:
                adaptive = plain["training_arguments"]["adaptive_lambda"]
                _require(adaptive["soft_drop"] in (.000125, .00025)
                         and adaptive["hard_drop"] in ((.0031, .0032) if triplet_night else (.0031, .0036)),
                         "Large-quality threshold grid changed")
            _require(plain["model"]["gumbel_init_mode"] in night_modes,
                     "Night probes preserve the approved gate initializations")
            _require(plain["model"]["lambda_coef"] == plain["training_arguments"]["adaptive_lambda"]["alpha_init"]
                     and plain["model"]["lambda_coef"] in night_lambdas, "Night probes preserve the approved initial lambdas")
        if weak_initial:
            _require(not fixed and not timing and inherited_stochastic
                     and one["lambda_initialization_ablation"] == "weaker_lambda_v1",
                     "weaker lambda initialization requires inherited stochastic ST only")
            _require(plain["model"]["gumbel_init_mode"] == "paper_resnet50",
                     "weaker lambda probes preserve the original gate initialization")
            _require(plain["model"]["lambda_coef"] == plain["training_arguments"]["adaptive_lambda"]["alpha_init"]
                     and plain["model"]["lambda_coef"] in (.0003, .0001), "Expected approved smaller lambda initializations")
        paired_stochastic = (internal and block.get("train_gate_mode") == "gumbel_hard"
                             and one["branches"] == ["inherited", "scratch"])
        random_stochastic = (internal and block.get("train_gate_mode") == "gumbel_hard"
                             and one["branches"] == ["random"])
        _require(not timing or inherited_stochastic, "timing grid requires inherited-only internal stochastic ST")
        _require(inherited_stochastic or paired_stochastic or random_stochastic
                 or one["branches"] == (["inherited", "scratch", "random"] if internal else ["inherited"]),
                 "size-ablation branches differ from the gate placement")
        _require(one["inherited_optimizer_state"] == "fresh", "all size-ablation optimizers must be fresh")
        _require(one["scratch_initialization"] == "pytorch_default_all_trainable_and_bn",
                 "scratch must reset all parameters and BN")
        _require(type(one["random_mask_seed"]) is int, "random mask seed must be explicit")
        _require(one["search_scheduler_eta_min"] == 0
                 and one["search_selection_bn_calibration_batches"] == 0,
                 "size-ablation search requires cosine floor zero and pre-BN selection")
        _require(plain["accuracy_guided"]["eligibility"]["min_keep_ratio"] == 0.08,
                 "size-ablation floor must remain 0.08")
        criterion = dict(plain["model"]["criterion"])
        _require(criterion.pop("label_smoothing", 0) == 0
                 and criterion == {"_target_": "torch.nn.CrossEntropyLoss"},
                 "size ablations require plain CE / label_smoothing=0")
        if not plain["accuracy_guided"]["smoke"]:
            _require(one["search_selection_last_epochs"] == 30, "candidate window must be epochs31-60")
            _require(plain["accuracy_guided"]["guard"]["train_bn_calibration_batches"] == 200,
                     "physical recovery must use train-only BN200")
        _require(block.get("gate_threshold") == 0.5, "gate threshold must remain0.5")
        _require(plain["optimizer"]["lr"] == 0.001
                 and plain["optimizer"]["weight_decay"] == 0.0005
                 and plain["scheduler"]["eta_min"] == 0, "size-ablation optimizer recipe changed")
        adaptive = plain["training_arguments"]["adaptive_lambda"]
        allowed_initial = (night_lambdas if night else (.0003, .0001) if weak_initial else
                           FIXED_SEARCH_LAMBDAS if fixed else ((0.001, 0.01) if timing else (0.001,)))
        if step_grid:
            study = one["lambda_step_ablation"]
            pair = (adaptive["soft_drop"], adaptive["hard_drop"])
            if study == TWO_MODES_ABLATION:
                _require(adaptive["log_step"] == STEP_VALUES[0]
                         and (adaptive["alpha_init"], *pair) in TWO_MODES.values(),
                         "two-mode study requires a registered setting and the shared numeric step")
            elif study == A5_ABLATION:
                _require(adaptive["alpha_init"] == 0.01 and adaptive["log_step"] == STEP_VALUES[0],
                         "A5 requires the original A initialization and step")
                _require(pair in A5_THRESHOLDS.values(), "invalid A5 thresholds")
            else:
                _require(study == STEP_ABLATION and pair in STEP_THRESHOLDS.values(),
                         "invalid explicit lambda study or thresholds")
            _require(inherited_stochastic
                     and not (night or timing or fixed or weak_initial)
                     and plain["model"]["gumbel_init_mode"] == "paper_resnet50",
                     "explicit step grid requires the original stochastic inherited recipe")
            _require(adaptive["enabled"] is True and adaptive["control_mode"] == "accuracy_only"
                     and adaptive["initial_search_warmup"] == 10 and adaptive["log_step"] in STEP_VALUES
                     and plain["model"]["lambda_coef"] == adaptive["alpha_init"],
                     "invalid explicit lambda step, initialization or threshold pair")
            allowed_initial = STEP_INITS
        _require(adaptive["alpha_init"] in allowed_initial and adaptive["alpha_min"] == 1e-8
                 and adaptive["alpha_max"] == 80,
                 "size-ablation lambda initialization and bounds differ from the authorized study")
        if timing:
            _require(plain["model"]["lambda_coef"] == adaptive["alpha_init"], "model/controller initial lambda differ")
        if not plain["accuracy_guided"]["smoke"]:
            allowed_warmup = (10, 15) if timing else (10,)
            _require(adaptive["initial_search_warmup"] in allowed_warmup and (step_grid or adaptive["log_step"] == "auto")
                     and adaptive["update_every_search_epochs"] == 1,
                     "size-ablation adaptive controller recipe changed")
    elif protocol in SEARCH_PROTOCOLS:
        required_fields = {
            "protocol", "search_epochs", "final_epochs", "branches",
            "scratch_initialization", "inherited_optimizer_state",
        }
        optional_fields = {"search_scheduler_eta_min", "search_selection_last_epochs",
                           "search_selection_bn_calibration_batches"}
        _require(required_fields <= set(one) <= required_fields | optional_fields,
                 f"one_shot unknown={sorted(set(one) - required_fields - optional_fields)}, "
                 f"missing={sorted(required_fields - set(one))}")
        _require(one["branches"] == ["inherited", "scratch"],
                 "exactly inherited and scratch branches required")
        _require(one["scratch_initialization"] == "pytorch_default_all_trainable_and_bn",
                 "scratch must reinitialize every trainable parameter and BN state")
        _require(one["inherited_optimizer_state"] == MAPPED_OPTIMIZER,
                 "inherited branch must map AdamW moments and step from the selected search checkpoint")
        if "search_scheduler_eta_min" in one:
            eta_min = one["search_scheduler_eta_min"]
            _require(type(eta_min) in (float, int) and 0 <= eta_min < plain["optimizer"]["lr"],
                     "search_scheduler_eta_min must be in [0, optimizer.lr)")
    elif protocol in {
        HANDOFF_PROTOCOL, MAPPED_REPEATS_PROTOCOL, *QUALITY_RECOVERY_PROTOCOLS,
    }:
        fields = {
            "protocol", "search_epochs", "final_epochs",
            "search_scheduler_horizon_epochs", "execution_order", "methods", "repeats",
        }
        if protocol in {MAPPED_REPEATS_PROTOCOL, *QUALITY_RECOVERY_PROTOCOLS}:
            fields.add("search_scheduler_eta_min")
        if protocol in QUALITY_RECOVERY_PROTOCOLS:
            fields.add("reuse_search_required")
        optional_fields = {"search_selection_last_epochs", "search_selection_bn_calibration_batches"}
        _require(fields <= set(one) <= fields | optional_fields,
                 f"one_shot unknown={sorted(set(one) - fields - optional_fields)}, "
                 f"missing={sorted(fields - set(one))}")
        expected_methods = ([
                {"id": "fresh_optimizer_fresh_scheduler",
                 "model_state": "selected_surviving_state",
                 "optimizer_state": "fresh", "scheduler_state": FRESH_SCHEDULER},
                {"id": "mapped_optimizer_fresh_scheduler",
                 "model_state": "selected_surviving_state",
                 "optimizer_state": MAPPED_OPTIMIZER, "scheduler_state": FRESH_SCHEDULER},
                {"id": "mapped_optimizer_resumed_scheduler",
                 "model_state": "selected_surviving_state",
                 "optimizer_state": MAPPED_OPTIMIZER, "scheduler_state": RESUMED_SCHEDULER},
            ] if protocol == HANDOFF_PROTOCOL else [
                {"id": "fresh_optimizer_fresh_scheduler",
                 "model_state": "selected_surviving_state",
                 "optimizer_state": "fresh", "scheduler_state": FRESH_SCHEDULER},
            ] if protocol in QUALITY_RECOVERY_PROTOCOLS else [
                {"id": "mapped_optimizer_fresh_scheduler",
                 "model_state": "selected_surviving_state",
                 "optimizer_state": MAPPED_OPTIMIZER, "scheduler_state": FRESH_SCHEDULER},
            ])
        _require(one["methods"] == expected_methods,
                 ("handoff methods must be the three ordered single-change policies"
                  if protocol == HANDOFF_PROTOCOL
                  else "quality recovery requires inherited compact weights with fresh AdamW and cosine"
                  if protocol in QUALITY_RECOVERY_PROTOCOLS
                  else "mapped-repeat recovery requires mapped AdamW and a fresh scheduler"))
        expected_order = ("all_methods_once_then_repeats" if protocol == HANDOFF_PROTOCOL
                          else "single" if protocol in QUALITY_RECOVERY_PROTOCOLS
                          else "repeat_major")
        _require(one["execution_order"] == expected_order,
                 ("execution order must finish every method before later repeats"
                  if protocol == HANDOFF_PROTOCOL
                  else "quality recovery execution order must be single"
                  if protocol in QUALITY_RECOVERY_PROTOCOLS
                  else "mapped-repeat recovery execution order must be repeat_major"))
        _require(plain["accuracy_guided"]["stage_plan"][2]["restart_policy"]
                 == "branch_specific_optimizer_scheduler_handoff",
                 "final recovery restart policy must defer to the explicit method list")
        expected_repeats = ([{"id": "repeat_1", "training_seed": 42}]
                            if protocol in QUALITY_RECOVERY_PROTOCOLS else [
                                {"id": "repeat_1", "training_seed": 42},
                                {"id": "repeat_2", "training_seed": 43},
                            ])
        _require(one["repeats"] == expected_repeats,
                 ("quality recovery uses exactly one seed42 branch"
                  if protocol in QUALITY_RECOVERY_PROTOCOLS
                  else "the authorized paired plan uses repeat seeds 42 then 43"))
        if protocol in QUALITY_RECOVERY_PROTOCOLS:
            _require(one["reuse_search_required"] is True,
                     "quality recovery must reuse the completed configured search")
        _require(type(one["search_epochs"]) is int and type(one["final_epochs"]) is int,
                 "search_epochs and final_epochs must be integers")
        expected_horizon = (one["search_epochs"] + one["final_epochs"]
                            if protocol == HANDOFF_PROTOCOL else one["search_epochs"])
        _require(one["search_scheduler_horizon_epochs"] == expected_horizon,
                 "search scheduler horizon differs from the protocol policy")
        if protocol in {MAPPED_REPEATS_PROTOCOL, *QUALITY_RECOVERY_PROTOCOLS}:
            eta_min = one["search_scheduler_eta_min"]
            _require(type(eta_min) in (float, int) and 0 <= eta_min < plain["optimizer"]["lr"],
                     "search_scheduler_eta_min must be in [0, optimizer.lr)")
    else:
        _require(False, "unsupported one-shot protocol")
    for field in ("search_epochs", "final_epochs"):
        _require(type(one[field]) is int and one[field] > 0, f"{field} must be a positive integer")
    if "search_selection_last_epochs" in one:
        last_epochs = one["search_selection_last_epochs"]
        _require(type(last_epochs) is int and 1 <= last_epochs <= one["search_epochs"],
                 "search_selection_last_epochs must be an integer in [1, search_epochs]")
    selection_bn_batches = one.get("search_selection_bn_calibration_batches", 0)
    _require(type(selection_bn_batches) is int and selection_bn_batches >= 0,
             "search_selection_bn_calibration_batches must be a non-negative integer")
    if selection_bn_batches:
        _require("search_selection_last_epochs" in one,
                 "BN-calibrated search selection requires explicit search_selection_last_epochs")
    shared = to_v3_config(config)
    total = validate_config_v3(shared)
    _require(one["search_epochs"] + one["final_epochs"] == total, "branch budget differs from shared stage plan")
    if not shared.accuracy_guided.smoke:
        split = (one["search_epochs"], one["final_epochs"])
        if protocol in {EPOCH_SPLIT_SEARCH_PROTOCOL, EPOCH_SPLIT_RECOVERY_PROTOCOL}:
            _require(split in AUTHORIZED_EPOCH_SPLITS,
                     "epoch-split study requires one of 30/120, 45/105, 60/90, 75/75, 90/60")
        else:
            _require(split == (60, 90),
                     "only the authorized full 60-search + 90-physical profile is supported")
        _require(shared.seed == shared.dataloaders.seed == shared.dataloaders.loader_seed == 42,
                 "the authorized full profile preserves seed/split 42")
    stages = shared.accuracy_guided.stage_plan
    _require(len(stages) == 3, "one-shot has one search, one export and one physical training stage")
    _require([(stage.id, stage.kind, stage.epochs) for stage in stages] == [
        ("shared_search", "search", one["search_epochs"]), ("export_only", "commit", 0),
        ("final_recovery", "recovery", one["final_epochs"])], "unexpected one-shot stage identities or lengths")
    bn_calibration_batches = shared.accuracy_guided.guard.train_bn_calibration_batches
    if protocol in QUALITY_RECOVERY_PROTOCOLS or protocol == ABLATION_PROTOCOL:
        _require(
            type(bn_calibration_batches) is int and bn_calibration_batches >= 0,
            "quality recovery BN calibration batches must be a non-negative integer",
        )
    else:
        _require(bn_calibration_batches == 0,
                 "comparison protocols forbid BN calibration")
    # The base validator already checks the disabled engine recalibration/warmup,
    # quality-only controller, initial-width normalization, gates and no test access.
    return total


def search_selection_bounds(config):
    """Inclusive epoch bounds; absent options preserve historical run semantics."""
    one = config.one_shot
    end = int(one.search_epochs)
    last_epochs = int(one.get("search_selection_last_epochs", end))
    return end - last_epochs + 1, end


def search_selection_bn_batches(config):
    """Keep candidate calibration separate from the selected branch's recovery pass."""
    return int(config.one_shot.get("search_selection_bn_calibration_batches", 0))


def validate_search_handoff(config, source_config, selected_epoch):
    """Reject an old export whose selection policy or width floor differs."""
    for key in ("train_gate_mode", "eval_gate_mode", "beta", "temperature", "gate_threshold",
                "gate_internal_width", "gate_output", "regularization_normalization"):
        field = "model.backbone.resnet_block." + key
        _require(OmegaConf.select(config, field) == OmegaConf.select(source_config, field),
                 f"reused search has a different gate setting: {key}")
    _require(search_selection_bn_batches(config) == search_selection_bn_batches(source_config),
             "reused search has a different search_selection_bn_calibration_batches policy")
    if "search_selection_last_epochs" not in config.one_shot:
        return
    _require(source_config.one_shot.get("search_selection_last_epochs")
             == config.one_shot.search_selection_last_epochs,
             "reused search has a different search_selection_last_epochs policy")
    _require(source_config.one_shot.search_epochs == config.one_shot.search_epochs,
             "reused search has a different search horizon")
    _require(source_config.accuracy_guided.eligibility.min_keep_ratio
             == config.accuracy_guided.eligibility.min_keep_ratio,
             "reused search has a different min_keep_ratio")
    start, end = search_selection_bounds(config)
    _require(start <= int(selected_epoch) <= end,
             f"reused selected search epoch must be inside {start}-{end}")


def resolved_branch_plan(config):
    """Expand the checked-in branch order into concrete, auditable runs."""
    validate_config(config)
    one = OmegaConf.to_container(config.one_shot, resolve=True)
    if one["protocol"] == ABLATION_PROTOCOL:
        return [
            {"id": name, "method": name, "repeat": "repeat_1",
             "training_seed": int(config.seed),
             "model_state": ("pytorch_default_all_trainable_and_bn" if name == "scratch"
                             else "selected_surviving_state"),
             "optimizer_state": "fresh", "scheduler_state": FRESH_SCHEDULER}
            for name in one["branches"]
        ]
    if one["protocol"] in SEARCH_PROTOCOLS:
        return [
            {"id": "inherited", "method": "inherited", "repeat": "repeat_1",
             "training_seed": int(config.seed), "model_state": "selected_surviving_state",
             "optimizer_state": one["inherited_optimizer_state"],
             "scheduler_state": FRESH_SCHEDULER},
            {"id": "scratch", "method": "scratch", "repeat": "repeat_1",
             "training_seed": int(config.seed), "model_state": one["scratch_initialization"],
             "optimizer_state": "fresh", "scheduler_state": FRESH_SCHEDULER},
        ]
    return [
        {"id": f"{method['id']}__{repeat['id']}", "method": method["id"],
         "repeat": repeat["id"], "training_seed": repeat["training_seed"],
         "model_state": method["model_state"],
         "optimizer_state": method["optimizer_state"],
         "scheduler_state": method["scheduler_state"]}
        for repeat in one["repeats"]
        for method in one["methods"]
    ]


def _reference_origin_info(config, result):
    raw_path = config.accuracy_guided.reference.state_path
    if raw_path is None:
        return result
    path = Path(raw_path)
    if path.is_file():
        reference = json.loads(path.read_text())
        if reference.get("reference_protocol") == "one_shot_dense_reference_v1":
            result = {**result, "reference_origin": reference["reference_origin"],
                "reference_kind": reference["reference_kind"],
                "reference_training_epochs_actually_executed": reference["reference_training_epochs_actually_executed"]}
    return result


def validate_inputs(config):
    validate_config(config)
    # Recovery-only LR ablations may start fresh AdamW at a different LR. Keep
    # every other optimizer field strict, and keep label smoothing tunable only
    # for the explicitly authorized legacy quality-recovery sweep.
    protocol = str(config.one_shot.protocol)
    quality_recovery = protocol == QUALITY_RECOVERY_PROTOCOL
    epoch_split_recovery = protocol == EPOCH_SPLIT_RECOVERY_PROTOCOL
    try:
        kwargs = ({
            "allow_optimizer_lr_difference": True,
            "allow_scheduler_eta_min_difference": True,
            "allow_label_smoothing_difference": True,
        } if quality_recovery else {
            "allow_optimizer_lr_difference": True,
        } if epoch_split_recovery else {})
        return _reference_origin_info(config, _validate_v3_inputs(to_v3_config(config), **kwargs))
    except FileNotFoundError:
        paths = {**dict(config.accuracy_guided.reference),
                 "initializer_path": config.accuracy_guided.initializer.path}
        missing = {key: str(Path(value).resolve()) if value is not None else "<not configured>"
                   for key, value in paths.items() if value is None or not Path(value).is_file()}
        if not missing:
            raise
        details = "\n".join(f"  {key}: {value}" for key, value in missing.items())
        raise FileNotFoundError(
            "Blocked: required immutable reference/initializer inputs missing:\n" + details
            + "\nThese run artifacts are not distributed with Git. Pass --dense-source PATH "
              "to the existing dense run directory (containing J1_dense_control/ and "
              "shared_random_seed42.pt), or to J1_dense_control/ itself. "
              "Explicit --override accuracy_guided.reference.*=PATH and "
              "--override accuracy_guided.initializer.path=PATH take precedence.\n"
              "Locate existing artifacts from the repository root:\n"
              "  find outputs -type f \\( -name shared_random_seed42.pt -o -name pilot_state.json \\) -print\n"
              "For a clean clone, --from-scratch explicitly creates a NEW shared initializer and "
              "trains a NEW dense reference for 150 epochs before the one-shot experiment. "
              "Use --from-scratch --dry-run to preview that separate training cost. "
              "Trained dense weights cannot replace the shared zero-epoch initializer."
        ) from None


def output_paths(config, output_root=None):
    protocol = str(config.one_shot.protocol)
    output_name = (HANDOFF_OUTPUT_NAME if protocol == HANDOFF_PROTOCOL
                   else MAPPED_REPEATS_OUTPUT_NAME if protocol == MAPPED_REPEATS_PROTOCOL
                   else QUALITY_RECOVERY_OUTPUT_NAME if protocol in QUALITY_RECOVERY_PROTOCOLS
                   else OUTPUT_NAME)
    root = (Path(output_root) if output_root is not None
            else Path(config.run_history.root_dir) / output_name).resolve()
    branch_ids = [branch["id"] for branch in resolved_branch_plan(config)]
    return {"root": str(root), **{name: str(root / name)
            for name in ("shared_search", "export_only", *branch_ids)}}


def resolved_one_shot(config, *, check_inputs=True, output_root=None):
    total = validate_config(config)
    protocol = str(config.one_shot.protocol)
    tunable_quality_recovery = protocol == QUALITY_RECOVERY_PROTOCOL
    tunable_epoch_split_recovery = protocol == EPOCH_SPLIT_RECOVERY_PROTOCOL
    shared = resolved_v3(
        to_v3_config(config),
        check_inputs=check_inputs,
        allow_optimizer_lr_difference=(
            tunable_quality_recovery or tunable_epoch_split_recovery
        ),
        allow_scheduler_eta_min_difference=tunable_quality_recovery,
        allow_label_smoothing_difference=tunable_quality_recovery,
    )
    if check_inputs:
        shared["inputs"] = _reference_origin_info(config, shared["inputs"])
    one = OmegaConf.to_container(config.one_shot, resolve=True)
    branches = resolved_branch_plan(config)
    paths = output_paths(config, output_root)
    # Do not expose the inherited iterative guard as this runner's actual policy.
    execution = {
        "shared_search_checkpoint_and_mask": True,
        "search_checkpoint_selection": "best_feasible_compact; reference fixed at shared search end",
        "no_feasible_search": "best_validation_accuracy_among_last_30_search_epochs",
        "export_diagnostics": "before_branch_training; eval/no_grad; weights_and_bn_unchanged",
        "export_diagnostic_quality": "measure opening/export jumps without calibration or training",
        "bn_calibration_batches": 0,
        "branch_plan": branches,
        "branch_gate_penalty": 0,
        "quality_failure": "record_infeasible_keep_shared_architecture; no iterative rollback",
        "iterative_recovery_guard_executed": False,
        "final_test": "separate frozen physical evaluation; never training or selection",
    }
    if "fixed_search_lambda" in one:
        execution.update(search_lambda_policy="fixed", fixed_search_lambda=one["fixed_search_lambda"],
                         search_controller_updates_enabled=False)
    selection_bn_batches = search_selection_bn_batches(config)
    if selection_bn_batches:
        start, end = search_selection_bounds(config)
        execution.update(
            bn_calibration_batches=selection_bn_batches,
            selected_search_export_bn_calibration_batches=selection_bn_batches,
            search_checkpoint_selection_predictor="physical_after_train_bn_calibration",
            search_selection_bn_calibration_batches=selection_bn_batches,
            search_selection_candidate_count=end - start + 1,
            search_selection_bn_forward_batches=(end - start + 1) * selection_bn_batches,
            search_selection_bn_data="train_only; same seed and augmentation stream per candidate",
            search_selection_bn_updates="BN buffers only; no optimizer or controller updates",
        )
    if "search_selection_last_epochs" in one:
        start, end = search_selection_bounds(config)
        execution["search_selection_epoch_window"] = {
            "start": start, "end": end, "applies_to": "feasible_and_fallback",
        }
    if one["protocol"] in SEARCH_PROTOCOLS or one["protocol"] == ABLATION_PROTOCOL:
        execution.update({
            "inherited_initialization": "selected search Conv/BN tensors sliced into the compact architecture",
            "scratch_initialization": one["scratch_initialization"],
            "inherited_optimizer_state": one["inherited_optimizer_state"],
            "scratch_optimizer_state": "fresh",
            "branch_scheduler": "independent new cosine schedule for final_epochs",
        })
        handoff = {"source": "one selected search checkpoint and learned mask",
                   "inherited": execution["inherited_initialization"],
                   "scratch": execution["scratch_initialization"],
                   "gate_reentry": None, "controller_rebase": None,
                   "optimizer": {
                       "inherited": execution["inherited_optimizer_state"],
                       "scratch": execution["scratch_optimizer_state"],
                       "scheduler": execution["branch_scheduler"],
                   }}
        budget = {"shared_search_epochs_executed_once": one["search_epochs"],
                  "physical_training_epochs_per_branch": one["final_epochs"],
                  "per_branch_budget_including_shared_search": total,
                  "total_unique_training_epochs_both_branches": one["search_epochs"] + 2 * one["final_epochs"],
                  "selection_does_not_rewind_consumed_budget": True}
        if one["protocol"] == ABLATION_PROTOCOL:
            execution.update(
                shared_search_checkpoint_and_mask=False,
                shared_search_checkpoint_and_learned_widths=True,
                recovery_bn_calibration_batches=int(config.accuracy_guided.guard.train_bn_calibration_batches),
                search_only_bn_calibration_batches=0,
            )
            budget.pop("total_unique_training_epochs_both_branches")
            budget["total_unique_training_epochs_all_branches"] = one["search_epochs"] + len(branches) * one["final_epochs"]
    else:
        continued_search_scheduler = one["protocol"] == HANDOFF_PROTOCOL
        quality_recovery = one["protocol"] in QUALITY_RECOVERY_PROTOCOLS
        epoch_split_study = one["protocol"] == EPOCH_SPLIT_RECOVERY_PROTOCOL
        execution.update({
            "all_model_initialization": "selected search Conv/BN tensors sliced into one shared compact architecture",
            "search_scheduler": ((
                    f"CosineAnnealingLR(T_max={one['search_scheduler_horizon_epochs']}) so selected "
                    "checkpoint state can be continued without crossing a stage-local cosine minimum"
                ) if continued_search_scheduler else
                f"CosineAnnealingLR(T_max={one['search_scheduler_horizon_epochs']}); recovery uses a fresh cosine"),
            "comparison_axis": (
                "optimizer and scheduler state only" if continued_search_scheduler
                else "search/recovery epoch allocation; ordinary recovery recipe fixed"
                if epoch_split_study
                else "recovery LR, cosine eta_min, or label smoothing; inherited compact weights and fresh state"
                if quality_recovery
                else "recovery seed only; mapped optimizer and fresh scheduler fixed"
            ),
            "paired_recovery_seeds": [repeat["training_seed"] for repeat in one["repeats"]],
            "execution_order": [branch["id"] for branch in branches],
        })
        handoff = {"source": "one selected search checkpoint and learned mask",
                   "model_state": "identical selected surviving state for every branch",
                   "gate_reentry": None, "controller_rebase": None,
                   "methods": one["methods"]}
        budget = {"shared_search_epochs_executed_once": one["search_epochs"],
                  "physical_training_epochs_per_branch": one["final_epochs"],
                  "per_branch_budget_including_shared_search": total,
                  "number_of_physical_branches": len(branches),
                  "total_unique_training_epochs_all_branches": (
                      one["search_epochs"] + len(branches) * one["final_epochs"]),
                  "selection_does_not_rewind_consumed_budget": True}
    return {**shared, "protocol": one["protocol"], "shared_method_protocol": shared["protocol"],
            "stage_plan": OmegaConf.to_container(config.accuracy_guided.stage_plan, resolve=True),
            "resolved_config": OmegaConf.to_container(config, resolve=True),
            "one_shot": one, "execution_policy": execution,
            "handoff": handoff,
            "execution_graph": {"shared": [{"id": "shared_search", "epochs": one["search_epochs"]},
                                             {"id": "export_only", "epochs": 0}],
                                "physical_branches": [{**branch, "epochs": one["final_epochs"]}
                                                      for branch in branches]},
            "budget": budget,
            "output_paths": paths, "output_exists": Path(paths["root"]).exists(),
            "existing_output_policy": "refuse_overwrite_or_resume"}

"""One shared adaptive search and ordered compact-model comparison branches.

The iterative algorithm is not invoked or changed. All optimization uses the
existing engine. Branch policy explicitly controls model, AdamW and cosine
state, including the optimizer/scheduler handoff ablation protocol.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import re
from pathlib import Path
import shutil
import time

from hydra.utils import instantiate
from omegaconf import OmegaConf
import torch

from net_complexity.models.channel_pruning import build_structurally_pruned_model_from_config
from net_complexity.models.channel_routers import RoutedChannelGate, RoutedResNet
from net_complexity.models.feature_selection import (
    get_gate_normalization_metadata, validate_gate_normalization_metadata,
)
from net_complexity.models.pruning_budget import gates, select_learned_closed, validate_mask
from .accuracy_guided_config import code_provenance, file_hash
from .accuracy_guided_pruning import atomic_checkpoint, select_checkpoint_records
from .cyclic_aig import _configure_run_history, _set_num_epochs
from .engine import _build_optimizer, run_training
from .interruption import cooperative_signals, TrainingInterrupted
from .one_shot_pruning_config import (
    ABLATION_PROTOCOL,
    FRESH_SCHEDULER,
    HANDOFF_PROTOCOL,
    MAPPED_OPTIMIZER,
    RESUMED_SCHEDULER,
    ROUTER_REEXPORT_POLICY,
    SEARCH_PROTOCOLS,
    resolved_branch_plan,
    search_selection_bn_batches,
    search_selection_bounds,
    to_v3_config,
    validate_config,
    validate_inputs,
    validate_search_handoff,
)
from .one_shot_progress import epoch_progress, phase_progress, progress_message
from .optimizer_handoff import (
    transfer_adamw_state_to_structural,
    transfer_cosine_scheduler_state,
)
from .pruning_audit import build_structural, committed_equivalence, load_adaptive_reference
from .pruning_measurement import (
    calibrate_bn, compare_predictors, deployment_cost, evaluate_deployment,
    gated_export_equivalence,
    isolated_diagnostic_rng, mask_hash, state_hash, write_json,
)
from .pruning_resume import validate_epoch_eval_checkpoint
from .randomness import set_random_seed


NO_FEASIBLE_FALLBACK_LAST_EPOCHS = 30


def select_search_checkpoint_records(config, records, reference_accuracy, hard_drop):
    """Apply the allowed epoch window before either feasible or fallback selection."""
    start, end = search_selection_bounds(config)
    candidates = [record for record in records if start <= int(record["epoch"]) <= end]
    if not candidates:
        raise ValueError(f"No search checkpoints inside the allowed epoch window {start}-{end}")
    selected, trace = select_checkpoint_records(
        candidates, reference_accuracy, hard_drop, search=True,
        no_feasible_fallback_last_epochs=NO_FEASIBLE_FALLBACK_LAST_EPOCHS,
    )
    trace.update(candidate_epoch_start=start, candidate_epoch_end=end)
    return selected, trace


def materialize_physical_survivor_carrier(carrier, mask):
    """Return the exact full-width predictor represented by physical surgery.

    Structural pruning can only remove the channels present in ``mask``.  A
    learned-closed channel retained by a width floor or a dependency is a real
    channel in the physical graph, so it must be open while selecting and
    validating that graph.  The number of such retained channels is diagnostic
    information, never a rejection threshold.
    """
    materialized = deepcopy(carrier).cpu()
    validate_mask(materialized, mask)
    for name, gate in gates(materialized).items():
        gate.channel_mask.fill_(1)
        if mask.get(name):
            gate.channel_mask[mask[name]] = 0
        gate.set_bypass(True)
    return materialized


def retained_learned_closed_channels(carrier, mask):
    disabled = {name: set(ids) for name, ids in mask.items()}
    return [
        {"boundary": name, "original_id": index}
        for name, gate in gates(carrier).items()
        for index, opened in enumerate(
            (gate.validation_open_rate > gate.min_open_frequency if isinstance(gate, RoutedChannelGate)
             else gate.get_hard_gate_decisions(apply_permanent_mask=False)).tolist()
        )
        if not opened and index not in disabled.get(name, set())
    ]


def reexport_router_mask(carrier, source_mask_hash, epoch, frequency, floor):
    """Reapply the saved validation counts on a disposable search carrier."""
    backbone = carrier.backbone
    if not isinstance(backbone, RoutedResNet) or int(backbone.calibration_epoch) != epoch:
        raise ValueError("Re-export requires routed validation statistics from the selected epoch")
    original, original_selector = select_learned_closed(carrier, {}, floor)
    if mask_hash(original) != source_mask_hash:
        raise ValueError("Original cutoff no longer reproduces the source selection mask")
    for gate in gates(carrier).values():
        gate.min_open_frequency = frequency
    mask, selector = select_learned_closed(carrier, {}, floor)
    selector["source_parameters"] = original_selector["params_after"]
    return mask, selector


def evaluate_search_candidate(config, model, checkpoint, path, train_loader,
                              valid_loader, device, seed):
    """Score a disposable physical candidate after train-only BN recalibration.

    Raw checkpoint tensors/controller state stay immutable. The same seeded
    training examples and augmentation stream are replayed for every candidate;
    validation is evaluated only after calibration, in eval mode.
    """
    batches = search_selection_bn_batches(config)
    if batches and getattr(train_loader, "persistent_workers", False):
        raise ValueError("Candidate BN calibration requires persistent_workers=False")
    before = state_hash(model.state_dict())
    if isinstance(getattr(model, "backbone", None), RoutedResNet) and int(model.backbone.calibration_epoch) != checkpoint["epoch"]:
        raise ValueError("Router validation statistics belong to a different search epoch")
    with isolated_diagnostic_rng(train_loader, valid_loader):
        mask, selector = select_learned_closed(
            model, {}, float(config.accuracy_guided.eligibility.min_keep_ratio),
        )
        calibration = None
        if batches:
            candidate = build_structural(to_v3_config(config), model, mask).cpu()
            if sum(p.numel() for p in candidate.parameters()) != selector["params_after"]:
                raise AssertionError("Candidate physical size differs from selector cost")
            if gates(candidate):
                raise AssertionError("BN selection candidate must be physical and ungated")
            parameters_before = state_hash(dict(candidate.named_parameters()))
            calibration = {
                "requested_batches": batches, "seed": int(seed), "data_split": "train",
                "model_state_hash_before": state_hash(candidate.state_dict()),
            }
            calibrate_bn(candidate, train_loader, device, batches, int(seed), accounting=calibration)
            if state_hash(dict(candidate.named_parameters())) != parameters_before:
                raise AssertionError("Candidate BN calibration changed trainable weights")
            calibration.update(
                trainable_weights_unchanged=True,
                model_state_hash_after=state_hash(candidate.state_dict()),
            )
        else:
            candidate = materialize_physical_survivor_carrier(model, mask)
        metrics = evaluate_deployment(candidate, valid_loader, device)
        candidate.cpu()
    if state_hash(model.state_dict()) != before:
        raise AssertionError("Candidate scoring changed the raw search checkpoint")
    record = {
        "epoch": int(checkpoint["epoch"]), "path": str(path),
        "accuracy": float(metrics["accuracy"]), "ce_loss": float(metrics["ce_loss"]),
        "raw_gated_validation": {
            "accuracy": float(checkpoint["metrics"]["valid_accuracy"]),
            "ce_loss": float(checkpoint["metrics"]["valid_ce_loss"]),
        },
        "selection_predictor": ("physical_after_train_bn_calibration" if batches
                                else "dependency_safe_all_physical_survivors_open"),
        "selection_validation": metrics,
        "retained_learned_closed_channels": retained_learned_closed_channels(model, mask),
        "physical_cost": selector["params_after"], "pruning_mask": mask, "selector": selector,
    }
    if calibration is not None:
        record["selection_bn_calibration"] = calibration
    return record


def physical_architecture_signature(model):
    """Structure and original-coordinate indices, independently of learned values."""
    shapes = {name: {"shape": list(tensor.shape), "dtype": str(tensor.dtype)}
              for name, tensor in model.state_dict().items()}
    indices = {name: tensor.cpu().tolist() for name, tensor in model.named_buffers()
               if not tensor.is_floating_point() and "num_batches_tracked" not in name}
    modules = {}
    attributes = ("in_channels", "out_channels", "kernel_size", "stride", "padding", "groups",
                  "in_features", "out_features", "num_features", "eps", "momentum", "affine")
    for name, module in model.named_modules():
        modules[name] = {"type": type(module).__module__ + "." + type(module).__qualname__,
                         **{key: getattr(module, key) for key in attributes if hasattr(module, key)}}
    return {"state_shapes": shapes, "topology_indices": indices, "modules": modules,
            "trainable": {name: parameter.requires_grad for name, parameter in model.named_parameters()}}


def build_physical_branches(config, selected_carrier, mask, selection_identity):
    """Transfer inherited state; construct scratch without any selected-state load."""
    cfg = to_v3_config(config)
    before = state_hash(selected_carrier.state_dict())
    if selection_identity.get("mask_hash") != mask_hash(mask):
        raise ValueError("Selection identity mask hash differs from the shared physical mask.")
    if selection_identity.get("selected_model_state_hash") != before:
        raise ValueError("Selection identity model hash differs from the selected checkpoint tensors.")
    with isolated_diagnostic_rng():
        inherited = build_structural(cfg, selected_carrier, mask).cpu()
    with isolated_diagnostic_rng():
        set_random_seed(int(config.seed))
        fresh_cfg = deepcopy(cfg)
        fresh_cfg.model.lambda_coef = 0.0
        pruning = OmegaConf.create({"enabled": True, "structural": True, "mode": "explicit", "mask": mask})
        # Fresh constructors initialize stem, classifier, every Conv/BN parameter
        # and every BN running buffer. There is intentionally no transfer/load.
        scratch = build_structurally_pruned_model_from_config(fresh_cfg, pruning).cpu()
    if state_hash(selected_carrier.state_dict()) != before:
        raise AssertionError("Constructing branches changed the selected checkpoint.")
    architecture = physical_architecture_signature(inherited)
    if architecture != physical_architecture_signature(scratch):
        raise AssertionError("Inherited/scratch physical architecture or original-coordinate indices differ.")
    if gates(inherited) or gates(scratch):
        raise AssertionError("Physical branches must contain no gates.")
    for module in scratch.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            if (module.track_running_stats and (int(module.num_batches_tracked) != 0
                    or not torch.equal(module.running_mean, torch.zeros_like(module.running_mean))
                    or not torch.equal(module.running_var, torch.ones_like(module.running_var)))):
                raise AssertionError("Scratch inherited BN running statistics.")
            if module.affine and (not torch.equal(module.weight, torch.ones_like(module.weight))
                                  or not torch.equal(module.bias, torch.zeros_like(module.bias))):
                raise AssertionError("Scratch inherited BN affine state.")
    report = {**selection_identity,
        "architecture_hash": hashlib.sha256(json.dumps(architecture, sort_keys=True).encode()).hexdigest(),
        "inherited": {"initialization": "selected_surviving_state",
                      "initialization_state_hash": state_hash(inherited.state_dict())},
        "scratch": {"initialization": "pytorch_default_all_trainable_and_bn", "seed": int(config.seed),
                    "initialization_state_hash": state_hash(scratch.state_dict())}}
    return inherited, scratch, report


def build_planned_physical_branches(config, selected_carrier, mask, selection_identity, *, search_only=False):
    """Build every planned branch without allowing optimizer policy to affect weights."""
    plan = resolved_branch_plan(config)
    if str(config.one_shot.protocol) == ABLATION_PROTOCOL:
        from .pruning_ablations import build_ablation_branches
        return build_ablation_branches(
            config, selected_carrier, mask, selection_identity, search_only=search_only,
        )
    if str(config.one_shot.protocol) in SEARCH_PROTOCOLS:
        inherited, scratch, report = build_physical_branches(
            config, selected_carrier, mask, selection_identity,
        )
        return {"inherited": inherited, "scratch": scratch}, report

    before = state_hash(selected_carrier.state_dict())
    if selection_identity.get("mask_hash") != mask_hash(mask):
        raise ValueError("Selection identity mask hash differs from the shared physical mask.")
    if selection_identity.get("selected_model_state_hash") != before:
        raise ValueError("Selection identity model hash differs from the selected checkpoint tensors.")
    with isolated_diagnostic_rng():
        template = build_structural(to_v3_config(config), selected_carrier, mask).cpu()
    if state_hash(selected_carrier.state_dict()) != before:
        raise AssertionError("Constructing planned branches changed the selected checkpoint.")
    if gates(template):
        raise AssertionError("Physical handoff branches must contain no gates.")
    architecture = physical_architecture_signature(template)
    architecture_hash = hashlib.sha256(
        json.dumps(architecture, sort_keys=True).encode()
    ).hexdigest()
    initial_hash = state_hash(template.state_dict())
    models = {branch["id"]: deepcopy(template) for branch in plan}
    report = {**selection_identity, "architecture_hash": architecture_hash}
    for branch in plan:
        model = models[branch["id"]]
        if physical_architecture_signature(model) != architecture:
            raise AssertionError("Planned handoff branch architecture differs.")
        if state_hash(model.state_dict()) != initial_hash:
            raise AssertionError("Planned handoff branches do not share identical initial model state.")
        report[branch["id"]] = {
            "initialization": "selected_surviving_state",
            "initialization_state_hash": initial_hash,
        }
    return models, report


def _atomic_copy(source, destination):
    destination = Path(destination)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    shutil.copyfile(source, temporary)
    temporary.replace(destination)


def _paused_search(config, source_root, provenance, search_epochs):
    """Validate an immutable epoch-boundary prefix before creating a new run."""
    source_root = Path(source_root).expanduser().resolve()
    saved = json.loads((source_root / "one_shot_state.json").read_text())
    saved_config = OmegaConf.load(source_root / "resolved_config.yaml")
    if OmegaConf.to_container(saved_config, resolve=True) != OmegaConf.to_container(config, resolve=True):
        raise ValueError("Paused search configuration differs from the requested configuration")
    if (saved.get("status") != "search_paused" or saved.get("test_evaluated") is not False
            or saved.get("selection") is not None or saved.get("export_only") is not None
            or saved.get("branches")):
        raise ValueError("Resume requires a paused search before selection, export, recovery and test")
    original = saved.get("provenance", {})
    for key in ("code", "inputs", "seed", "split_indices_hash", "normalization",
                "resolved_config_sha256", "torch_version", "device"):
        if original.get(key) != provenance.get(key):
            raise ValueError(f"Paused search {key} provenance differs")
    ledger = saved["shared_search_ledger"]
    boundary = ledger["global_training_epoch"]
    if (type(boundary) is not int or not 0 < boundary < search_epochs
            or ledger["search_epochs_consumed"] != boundary):
        raise ValueError("Paused search has an inconsistent consumed epoch budget")
    stage = saved["stages"]["shared_search"]
    path = Path(stage["resume_checkpoint"]).resolve()
    if source_root not in path.parents or not path.is_file():
        raise ValueError("Paused search checkpoint is missing or outside the source run")
    if file_hash(path) != stage["resume_checkpoint_sha256"]:
        raise ValueError("Paused search checkpoint hash differs")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (checkpoint.get("epoch") != boundary or checkpoint.get("consumed_ledger") != ledger
            or checkpoint.get("epoch_event", {}).get("provenance", {}).get("stage") != stage["stage_metadata"]):
        raise ValueError("Paused checkpoint epoch, ledger or stage provenance differs")
    if stage["global_epoch_offset"] != 0 or stage["epochs_allocated"] != search_epochs:
        raise ValueError("Paused search changed the original search horizon")
    for epoch in range(1, boundary + 1):
        if not (path.parent / f"epoch_{epoch:04d}.pt").is_file():
            raise ValueError(f"Paused search is missing preserved epoch {epoch}")
    return saved, path, checkpoint["model_state_hash"]


def run_one_shot_pruning(config, output_root, *, search_only=False, reuse_search_from=None,
                         stop_after_search_epoch=None, search_diagnostics=False,
                         resume_search_from=None, keep_epoch_checkpoints=True,
                         frozen_deployment_callback=None, bounded_checkpoints=False):
    """Execute one shared search/export and, unless requested otherwise, compact branches."""
    reexport_cut = config.one_shot.get("router_reexport_min_open_frequency")
    if reexport_cut is not None and (reuse_search_from is None or search_only):
        raise ValueError("Router re-export requires an existing search checkpoint and a new recovery")
    if search_only and reuse_search_from is not None:
        raise ValueError("search_only and reuse_search_from are mutually exclusive")
    if bounded_checkpoints:
        start, end = search_selection_bounds(config)
        if (str(config.one_shot.protocol) != ABLATION_PROTOCOL or search_selection_bn_batches(config)
                or end - start + 1 > NO_FEASIBLE_FALLBACK_LAST_EPOCHS):
            raise ValueError("Bounded checkpoint storage requires pre-BN ablations with at most30 search candidates")
        if resume_search_from is not None or stop_after_search_epoch is not None or search_diagnostics:
            raise ValueError("Bounded checkpoint storage does not support the archival search-pause/diagnostic API")
    if reuse_search_from is not None and (resume_search_from is not None or search_diagnostics
                                         or stop_after_search_epoch is not None):
        raise ValueError("Completed-search reuse cannot stop, trace or resume search training")
    total = validate_config(config)
    with phase_progress("one-shot", "validating reference inputs"):
        inputs = validate_inputs(config)
    cfg = to_v3_config(config)
    protocol = str(config.one_shot.protocol)
    branch_plan = resolved_branch_plan(config)
    search_epochs, final_epochs = int(config.one_shot.search_epochs), int(config.one_shot.final_epochs)
    if stop_after_search_epoch is not None and (
            not search_only or type(stop_after_search_epoch) is not int
            or not 1 <= stop_after_search_epoch < search_epochs):
        raise ValueError("stop_after_search_epoch requires search_only and an epoch before the full search horizon")
    reference = load_adaptive_reference(cfg.accuracy_guided.reference.history_path, total)
    output_root = Path(output_root).resolve()
    if output_root.exists():
        raise FileExistsError("Refusing overwrite/resume of an existing one-shot output directory.")
    device, seed = str(cfg.device), int(cfg.seed)
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; no silent CPU full run.")
    with phase_progress("shared_search", "loading the zero-epoch initializer into the gated model"):
        set_random_seed(seed)
        carrier = instantiate(cfg.model)
        initial = torch.load(cfg.accuracy_guided.initializer.path, map_location="cpu", weights_only=True)
    if initial.get("trained_epochs") != 0 or initial.get("seed") != seed:
        raise ValueError("Search must start from the reference's matching zero-epoch initializer.")
    mismatch = carrier.load_state_dict(initial["model_state_dict"], strict=False)
    allowed_router_keys = set()
    if isinstance(carrier.backbone, RoutedResNet):
        allowed_router_keys = {"backbone.router_trunks." + name for name in carrier.backbone.router_trunks.state_dict()}
        allowed_router_keys.update({"backbone.calibration_epoch", "backbone.calibration_examples",
                                    "backbone.calibration_batch_count"})
    if mismatch.unexpected_keys or any("gumbel_layer" not in key and key not in allowed_router_keys
                                       for key in mismatch.missing_keys):
        raise ValueError(f"Incompatible zero-epoch backbone initializer: {mismatch}")
    del initial
    normalization = get_gate_normalization_metadata(carrier)
    with phase_progress("one-shot", "preparing validation loader and checking split"), isolated_diagnostic_rng():
        data = instantiate(cfg.dataloaders, include_test=False, loader_seed=seed)
        sample = next(iter(data.valid_dataloader))
    split_hash = mask_hash({name: list(getattr(loader.dataset, "indices", range(len(loader.dataset))))
        for name, loader in (("train", data.train_dataloader), ("valid", data.valid_dataloader))})
    reference_state = json.loads(Path(cfg.accuracy_guided.reference.state_path).read_text())
    if reference_state.get("split_indices_hash") != split_hash:
        raise ValueError("Actual train/validation split differs from the dense reference.")
    image_shape = tuple(sample[0].shape[1:])
    provenance = {"code": code_provenance(), "inputs": inputs, "seed": seed,
        "split_indices_hash": split_hash, "normalization": normalization,
        "resolved_config_sha256": hashlib.sha256(OmegaConf.to_yaml(config, resolve=True).encode()).hexdigest(),
        "torch_version": str(torch.__version__), "device": device,
        "source_weights": "shared_zero_epoch_initializer_only", "dense_reference_weights_loaded": False}
    if reuse_search_from is not None:
        provenance["reused_search_from"] = str(Path(reuse_search_from).expanduser().resolve())
    search_ledger = dict(global_training_epoch=0, search_epochs_consumed=0,
                         optimizer_updates=0, consumed_training_examples=0)
    resumed_ledger = deepcopy(search_ledger)
    resumed_state, resume_checkpoint, resumed_model_hash = None, None, None
    if resume_search_from is not None:
        resumed_state, resume_checkpoint, resumed_model_hash = _paused_search(
            config, resume_search_from, provenance, search_epochs,
        )
        resumed_ledger.update(resumed_state["shared_search_ledger"])
        if (stop_after_search_epoch is not None
                and stop_after_search_epoch <= resumed_ledger["global_training_epoch"]):
            raise ValueError("Operational stop must follow the already consumed prefix")
        search_ledger.update(resumed_ledger)
        provenance["resumed_search_from"] = str(Path(resume_search_from).expanduser().resolve())
    output_root.mkdir(parents=True)
    OmegaConf.save(config, output_root / "resolved_config.yaml", resolve=True)
    state = {"protocol": protocol, "status": "running", "search_only": bool(search_only),
        "test_evaluated": False,
        "provenance": provenance, "per_branch_total_allocated": total,
        "shared_search_ledger": search_ledger, "stages": {}, "selection": None,
        "export_only": None, "branches": {}, "compute_ledger": {}}
    if resumed_state is not None:
        state["resumed_search"] = {"source": provenance["resumed_search_from"],
            "source_checkpoint": str(resume_checkpoint),
            "training_epochs_previously_consumed": resumed_ledger["global_training_epoch"],
            "original_stage_metadata_preserved": True}
    started = time.perf_counter()

    def persist():
        finals = {name: max(0, record["ledger"]["global_training_epoch"] - search_epochs)
                  for name, record in state["branches"].items()}
        reused_search_epochs = (search_ledger["global_training_epoch"]
                                if reuse_search_from is not None else resumed_ledger["global_training_epoch"])
        executed_search_epochs = search_ledger["global_training_epoch"] - reused_search_epochs
        executed_search_updates = (search_ledger["optimizer_updates"] - resumed_ledger["optimizer_updates"]
                                   if reuse_search_from is None else 0)
        executed_search_examples = (search_ledger["consumed_training_examples"] - resumed_ledger["consumed_training_examples"]
                                    if reuse_search_from is None else 0)
        state["compute_ledger"] = {"shared_search_epochs": search_ledger["global_training_epoch"],
            "reused_search_epochs": reused_search_epochs,
            "branch_final_training_epochs": finals,
            "attributed_training_epochs_including_reused_search": (
                search_ledger["global_training_epoch"] + sum(finals.values())
            ),
            "actual_training_epochs_executed": executed_search_epochs + sum(finals.values()),
            "actual_optimizer_updates": executed_search_updates + sum(
                record["ledger"]["optimizer_updates"] - search_ledger["optimizer_updates"]
                for record in state["branches"].values()),
            "actual_consumed_training_examples": executed_search_examples + sum(
                record["ledger"]["consumed_training_examples"] - search_ledger["consumed_training_examples"]
                for record in state["branches"].values())}
        state["wall_seconds"] = time.perf_counter() - started
        write_json(output_root / "one_shot_state.json", state)

    def train_stage(
        name,
        source,
        mask,
        epochs,
        ledger,
        *,
        structural,
        identity=None,
        held_state=None,
        optimizer_initializer=None,
        scheduler_initializer=None,
        optimizer_state_policy="fresh",
        scheduler_state_policy=FRESH_SCHEDULER,
        scheduler_horizon=None,
        scheduler_eta_min=None,
        training_seed=None,
        physical_cost=None,
    ):
        stage_started = time.perf_counter()
        stage_cfg = deepcopy(cfg)
        _set_num_epochs(stage_cfg, epochs)
        if scheduler_horizon is not None:
            OmegaConf.update(stage_cfg, "scheduler.T_max", int(scheduler_horizon), merge=False)
        if scheduler_eta_min is not None:
            OmegaConf.update(stage_cfg, "scheduler.eta_min", float(scheduler_eta_min), merge=False)
        if training_seed is not None:
            OmegaConf.update(stage_cfg, "seed", int(training_seed), merge=False)
            OmegaConf.update(stage_cfg, "dataloaders.loader_seed", int(training_seed), merge=False)
        resuming = not structural and resumed_state is not None
        offset = 0 if resuming else ledger["global_training_epoch"]
        stage_cfg.training_arguments.global_epoch_offset = offset
        stage_cfg.model.lambda_coef = 0.0 if structural else cfg.model.lambda_coef
        stage_cfg.training_arguments.adaptive_lambda.enabled = not structural
        OmegaConf.update(stage_cfg, "channel_pruning", {"enabled": True, "structural": structural,
            "mode": "explicit", "mask": mask}, merge=False, force_add=True)
        OmegaConf.update(stage_cfg, "training_arguments.accuracy_guided_stage", {
            "id": name, "kind": "physical_final" if structural else "search",
            "end_global_epoch": offset + epochs, "provenance": provenance,
            "selection_identity": identity, "held_controller_state": held_state,
            "original_gate_normalization_metadata": normalization}, force_add=True)
        if resuming:
            OmegaConf.update(stage_cfg, "training_arguments.accuracy_guided_stage",
                resumed_state["stages"][name]["stage_metadata"], merge=False)
        stage_cfg.mlflow.run_name = stage_cfg.run_history.run_name = name
        _configure_run_history(stage_cfg, output_root / name / "training")
        source_state = {key: value.detach().cpu().clone() for key, value in source.state_dict().items()}
        initial_hash = state_hash(source_state)
        record = {"epochs_allocated": epochs, "global_epoch_offset": offset, "ledger": ledger,
            "optimizer": OmegaConf.to_container(stage_cfg.optimizer, resolve=True),
            "scheduler": OmegaConf.to_container(stage_cfg.scheduler, resolve=True),
            "training_seed": int(stage_cfg.seed),
            "loader_seed": int(stage_cfg.dataloaders.loader_seed),
            "optimizer_state_initialization": optimizer_state_policy,
            "scheduler_state_initialization": scheduler_state_policy,
            "scheduler_horizon_epochs": int(stage_cfg.scheduler.T_max),
            "initialization_state_hash": initial_hash, "training_initializer_verified": False,
            "stage_metadata": OmegaConf.to_container(
                stage_cfg.training_arguments.accuracy_guided_stage, resolve=True),
            "epoch_events": []}
        if resuming:
            record["epoch_events"] = deepcopy(resumed_state["stages"][name]["epoch_events"])
            record["resumed_state_hash"] = resumed_model_hash
            record["resumed_from_checkpoint"] = str(resume_checkpoint)
        state["stages"][name] = record
        streamed_candidates = []
        removed_checkpoint_count = 0

        def initialize(model):
            model.load_state_dict(source_state, strict=True)

        def initialized(model, controller):
            expected_hash = resumed_model_hash if resuming else initial_hash
            if state_hash(model.state_dict()) != expected_hash:
                raise AssertionError("Final apply_initial_state changed the intended branch weights/BN state.")
            if structural and (gates(model) or model.lambda_coef != 0 or controller is not None):
                raise AssertionError("Physical final training has gates, gate penalty, or live controller.")
            if not structural:
                validate_gate_normalization_metadata(model, normalization)
            record["training_initializer_verified"] = True

        def initialize_optimizer(model, optimizer):
            handoff = optimizer_initializer(model, optimizer)
            record["optimizer_handoff"] = deepcopy(handoff)
            return handoff

        def initialize_scheduler(model, optimizer, scheduler_state):
            handoff = scheduler_initializer(model, optimizer, scheduler_state)
            record["scheduler_handoff"] = deepcopy(handoff)
            return handoff

        def epoch_end(epoch, train, valid, model, optimizer, history):
            nonlocal removed_checkpoint_count
            record["epoch_events"].append({"epoch": epoch, "ledger": deepcopy(ledger),
                "validation": {"accuracy": valid["valid_accuracy"], "ce_loss": valid["valid_ce_loss"]},
                "train_L_gate_mean": train["train_L_gate_mean"]})
            if bounded_checkpoints:
                path = history.checkpoints_dir / f"epoch_{epoch:04d}.pt"
                keep = None
                start, end = search_selection_bounds(config)
                if structural or start <= epoch <= end:
                    if structural:
                        payload = torch.load(path, map_location="cpu", weights_only=True)
                        candidate = {"path": str(path), "epoch": int(payload["epoch"]),
                                     "accuracy": float(payload["metrics"]["valid_accuracy"]),
                                     "ce_loss": float(payload["metrics"]["valid_ce_loss"]),
                                     "physical_cost": physical_cost}
                        del payload
                    else:
                        candidate_model, payload = load_model(path, source)
                        candidate = evaluate_search_candidate(config, candidate_model, payload, path,
                            data.train_dataloader, data.valid_dataloader, device, seed)
                        del candidate_model, payload
                    streamed_candidates.append(candidate)
                    # Keep all scalar/mask evidence, but only the current winner's weights.
                    with (history.run_dir / "selection_candidates.jsonl").open("a") as handle:
                        handle.write(json.dumps(candidate, sort_keys=True) + "\n")
                    if structural:
                        winner, _ = select_checkpoint_records(streamed_candidates, reference[total],
                            float(cfg.training_arguments.adaptive_lambda.hard_drop), search=False)
                    else:
                        winner, _ = select_search_checkpoint_records(config, streamed_candidates,
                            reference[search_epochs], float(cfg.training_arguments.adaptive_lambda.hard_drop))
                    keep = Path(winner["path"])
                for old in history.checkpoints_dir.glob("epoch_*.pt"):
                    if old == keep:
                        continue
                    if old.is_symlink() or not re.fullmatch(r"epoch_[0-9]+\.pt", old.name):
                        raise ValueError(f"Unexpected epoch checkpoint cleanup target: {old}")
                    old.unlink()
                    removed_checkpoint_count += 1
                record["checkpoint_retention"] = {"policy": "online_validation_winner_best_last",
                    "retained_epoch_files": len(list(history.checkpoints_dir.glob("epoch_*.pt"))),
                    "removed_epoch_files": removed_checkpoint_count,
                    "candidate_metrics": str(history.run_dir / "selection_candidates.jsonl")}
            persist()
            epoch_progress(name, epoch, epochs, valid, ledger, time.perf_counter() - stage_started)

        kwargs = {"training_ledger": ledger, "runtime_initialized_callback": initialized}
        if optimizer_initializer is not None:
            kwargs["optimizer_initializer"] = initialize_optimizer
        if scheduler_initializer is not None:
            kwargs["scheduler_initializer"] = initialize_scheduler
        if not structural:
            kwargs.update(adaptive_epoch_offset=0, adaptive_reference_by_epoch=reference)
            if stop_after_search_epoch is not None:
                kwargs["stop_after_epoch"] = stop_after_search_epoch
            if resuming:
                kwargs["exact_resume_checkpoint"] = resume_checkpoint
            if search_diagnostics:
                from .search_reproducibility import SearchReproducibilityTrace
                kwargs["diagnostic_observer"] = SearchReproducibilityTrace(output_root / "search_diagnostics")
        with phase_progress(name, f"training {epochs} epochs on {device}; state={output_root / 'one_shot_state.json'}",
                            ledger=ledger, total_epochs=epochs):
            result = run_training(stage_cfg, model_initializer=initialize, epoch_end_callback=epoch_end, **kwargs)
        if result.get("test_metrics") or not result.get("test_evaluation_disabled"):
            raise AssertionError("One-shot training accessed test data.")
        paused = bool(result.get("operational_stop"))
        expected_epochs = stop_after_search_epoch if paused else epochs
        if result["num_epochs_executed"] != expected_epochs or ledger["global_training_epoch"] != offset + expected_epochs:
            raise RuntimeError("Incomplete training stage; consumed budget cannot be fabricated.")
        record.update(run_dir=result["run_dir"], status="paused" if paused else "completed",
                      epochs_completed=expected_epochs)
        paths = sorted((Path(result["run_dir"]) / "checkpoints").glob("epoch_*.pt"))
        if bounded_checkpoints:
            if len(paths) != 1 or not streamed_candidates:
                raise ValueError("Bounded checkpoint cache is missing the selected epoch")
            record["streamed_candidates"] = streamed_candidates
        elif len(paths) != expected_epochs:
            raise ValueError("Missing complete epoch candidates for validation-only selection.")
        if paused:
            boundary = Path(result["pause_checkpoint"])
            record.update(resume_checkpoint=str(boundary),
                          resume_checkpoint_sha256=file_hash(boundary))
        return paths, record

    def load_model(path, source):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        model = deepcopy(source).cpu()
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        validate_epoch_eval_checkpoint(checkpoint, model)
        return model, checkpoint

    persist()
    try:
        with cooperative_signals():
            if reuse_search_from is None:
                search_scheduler_horizon = (
                    int(config.one_shot.search_scheduler_horizon_epochs)
                    if protocol == HANDOFF_PROTOCOL else search_epochs
                )
                search_scheduler_eta_min = float(
                    getattr(config.one_shot, "search_scheduler_eta_min", cfg.scheduler.eta_min)
                )
                paths, search_record = train_stage(
                    "shared_search",
                    carrier,
                    {},
                    search_epochs,
                    search_ledger,
                    structural=False,
                    scheduler_horizon=search_scheduler_horizon,
                    scheduler_eta_min=search_scheduler_eta_min,
                    scheduler_state_policy="new_search_cosine",
                    training_seed=seed,
                )
                if search_record["status"] == "paused":
                    state.update(status="search_paused", next_search_epoch=stop_after_search_epoch + 1,
                        operational_stop_after_search_epoch=stop_after_search_epoch)
                    persist()
                    progress_message("shared_search", f"paused after epoch {stop_after_search_epoch}; "
                        f"original search horizon={search_epochs}; no selection, export, recovery or test")
                    return state
                candidates = search_record.pop("streamed_candidates", [])
                start, end = search_selection_bounds(config)
                paths = [path for path in paths if start <= int(path.stem.removeprefix("epoch_")) <= end]
                selection_bn_batches = search_selection_bn_batches(config)
                with phase_progress(
                    "selection",
                    f"checking {len(candidates) if bounded_checkpoints else len(paths)} search checkpoints in epochs {start}-{end}; "
                    f"train-only BN batches per candidate={selection_bn_batches}",
                ):
                    for index, path in enumerate([] if bounded_checkpoints else paths, 1):
                        model, checkpoint = load_model(path, carrier)
                        if not start <= int(checkpoint["epoch"]) <= end:
                            raise ValueError("Checkpoint epoch differs from allowed filename window")
                        candidates.append(evaluate_search_candidate(
                            config, model, checkpoint, path, data.train_dataloader,
                            data.valid_dataloader, device, seed,
                        ))
                        if index % 10 == 0 or index == len(paths):
                            progress_message("selection", f"checked {index}/{len(paths)} checkpoints")
                    if bounded_checkpoints:
                        progress_message("selection", f"using all {len(candidates)} online-scored candidates; one epoch file retained")
                selected, selection_trace = select_search_checkpoint_records(
                    config,
                    candidates,
                    reference[search_epochs],
                    float(cfg.training_arguments.adaptive_lambda.hard_drop),
                )
                selection_trace["reference_epoch"] = search_epochs
                if selection_bn_batches:
                    selection_trace.update(
                        selection_predictor="physical_after_train_bn_calibration",
                        bn_calibration_batches=selection_bn_batches,
                        bn_calibration_data="train_only",
                    )
                    state["selection_diagnostic_compute"] = {
                        "candidates": len(candidates), "optimizer_updates": 0, "training_epochs": 0,
                        "bn_batches": sum(c["selection_bn_calibration"]["batches"] for c in candidates),
                        "bn_forward_examples": sum(c["selection_bn_calibration"]["forward_examples"] for c in candidates),
                        "bn_wall_seconds": sum(c["selection_bn_calibration"]["wall_seconds"] for c in candidates),
                    }
                if selection_trace["no_feasible_search"] and not selection_trace["fallback_used"]:
                    state.update(status="no_feasible_search", selection=selection_trace)
                    write_json(output_root / "selection.json", selection_trace)
                    persist()
                    progress_message("selection", "no feasible search checkpoint; stopping before export and branch training")
                    return state
                if selection_trace["fallback_used"]:
                    progress_message(
                        "selection",
                        "no checkpoint met the quality threshold; "
                        f"falling back to best validation in epochs "
                        f"{selection_trace['fallback_epoch_start']}-{search_epochs}",
                    )
            else:
                source_root = Path(reuse_search_from).expanduser().resolve()
                source_state_path = source_root / "one_shot_state.json"
                source_selection_path = source_root / "selection.json"
                source_diagnostics_path = source_root / "export_only/diagnostics.json"
                source_checkpoint_path = source_root / "selected_checkpoint.pt"
                required = (source_state_path, source_selection_path)
                missing = [str(path) for path in required if not path.is_file()]
                if missing:
                    raise FileNotFoundError("Reusable search is incomplete; missing: " + ", ".join(missing))
                source_state = json.loads(source_state_path.read_text())
                source_selection = json.loads(source_selection_path.read_text())
                source_config = OmegaConf.load(source_root / "resolved_config.yaml")
                if search_selection_bn_batches(config) != search_selection_bn_batches(source_config):
                    raise ValueError("Reusable search has a different search_selection_bn_calibration_batches policy")
                if search_selection_bn_batches(config) and source_selection.get("selection_predictor") != "physical_after_train_bn_calibration":
                    raise ValueError("Reusable search lacks post-BN candidate selection evidence")
                source_status = source_state.get("status")
                if reexport_cut is not None:
                    original_recipe = OmegaConf.to_container(config, resolve=True)
                    del original_recipe["one_shot"]["router_reexport_min_open_frequency"]
                    search_stage = source_state.get("stages", {}).get("shared_search", {})
                    if search_stage.get("status") != "completed" or search_stage.get("epochs_completed") != search_epochs:
                        raise ValueError(f"Router re-export requires the completed {search_epochs}-epoch shared search")
                    if original_recipe != OmegaConf.to_container(source_config, resolve=True):
                        raise ValueError("Router re-export must use the source search training recipe")
                elif source_status not in {"search_only_completed", "no_feasible_search"}:
                    raise ValueError(
                        "Reusable search must have status=search_only_completed or no_feasible_search"
                    )
                source_provenance = source_state.get("provenance", {})
                if source_provenance.get("split_indices_hash") != split_hash:
                    raise ValueError("Reusable search used a different train/validation split")
                source_initializer_hash = source_provenance.get("inputs", {}).get(
                    "initializer_model_state_hash"
                )
                if source_initializer_hash != inputs.get("initializer_model_state_hash"):
                    raise ValueError("Reusable search used a different zero-epoch initializer")
                if int(source_state.get("shared_search_ledger", {}).get("search_epochs_consumed", -1)) != search_epochs:
                    raise ValueError("Reusable search did not complete the configured search budget")
                reused_fallback = reexport_cut is None and source_status == "no_feasible_search"
                if reused_fallback:
                    records = source_selection.get("trace")
                    if not isinstance(records, list) or not records:
                        raise ValueError("No-feasible reusable search has no checkpoint trace")
                    selected, selection_trace = select_search_checkpoint_records(
                        config,
                        records,
                        source_selection["reference_accuracy"],
                        source_selection["reference_accuracy"] - source_selection["quality_threshold"],
                    )
                    selection_trace["reference_epoch"] = int(
                        source_selection.get("reference_epoch", search_epochs)
                    )
                    source_checkpoint_path = Path(selected["path"]).expanduser().resolve()
                    if source_root not in source_checkpoint_path.parents:
                        raise ValueError("Fallback checkpoint is outside the reusable search directory")
                    if not source_checkpoint_path.is_file():
                        raise FileNotFoundError(
                            f"Reusable fallback checkpoint is missing: {source_checkpoint_path}"
                        )
                    source_ledger = source_state.get("shared_search_ledger")
                    if not isinstance(source_ledger, dict):
                        raise ValueError("Reusable no-feasible search has no consumed search ledger")
                else:
                    required = (source_checkpoint_path,) if reexport_cut is not None else (source_checkpoint_path, source_diagnostics_path)
                    missing = [str(path) for path in required if not path.is_file()]
                    if missing:
                        raise FileNotFoundError(
                            "Reusable search is incomplete; missing: " + ", ".join(missing)
                        )
                    if file_hash(source_checkpoint_path) != source_selection.get("selected_checkpoint_hash"):
                        raise ValueError("Reusable selected checkpoint hash differs from selection.json")
                    source_mask = source_selection.get("pruning_mask")
                    if not isinstance(source_mask, dict) or mask_hash(source_mask) != source_selection.get("mask_hash"):
                        raise ValueError("Reusable search mask differs from selection.json identity")
                    selected = {
                        "epoch": int(source_selection["selected_epoch"]),
                        "path": str(source_checkpoint_path),
                        "pruning_mask": source_mask,
                    }
                    if reexport_cut is None:
                        source_diagnostics = json.loads(source_diagnostics_path.read_text())
                        selected.update(accuracy=float(source_diagnostics["gated_validation"]["accuracy"]),
                                        ce_loss=float(source_diagnostics["gated_validation"]["ce_loss"]),
                                        physical_cost=int(source_diagnostics["physical_cost"]["physical_total_parameters"]),
                                        selector=source_diagnostics["selector"])
                    if search_selection_bn_batches(config):
                        metrics = source_selection["selection_validation"]
                        selected.update(
                            accuracy=float(metrics["accuracy"]), ce_loss=float(metrics["ce_loss"]),
                            selection_validation=deepcopy(metrics),
                            selection_predictor=source_selection["selection_predictor"],
                            selection_bn_calibration=deepcopy(source_selection["selection_bn_calibration"]),
                        )
                    if reexport_cut is None:
                        selection_trace = deepcopy(source_selection["trace"])
                    else:
                        # The epoch was already selected with the original cutoff.
                        # Do not report the new mask as a winner of that window.
                        selection_trace = {
                            "policy": ROUTER_REEXPORT_POLICY,
                            "source_policy": source_selection["policy"],
                            "selected_epoch": selected["epoch"],
                            "source_mask_hash": source_selection["mask_hash"],
                            "source_frequency": source_config.model.backbone.channel_router.min_open_frequency,
                            "export_frequency": reexport_cut,
                            "quality_threshold": source_selection["quality_threshold"],
                            "reference_epoch": search_epochs,
                        }
                    source_ledger = source_selection.get("search_ledger_consumed")
                    if not isinstance(source_ledger, dict):
                        raise ValueError("Reusable selection has no consumed search ledger")
                if "search_selection_last_epochs" in config.one_shot or search_selection_bn_batches(config):
                    validate_search_handoff(config, source_config, selected["epoch"])
                source_payload = torch.load(source_checkpoint_path, map_location="cpu", weights_only=True)
                if int(source_payload.get("epoch", -1)) != int(selected["epoch"]):
                    raise ValueError("Reusable checkpoint epoch differs from selected epoch")
                search_ledger.update(deepcopy(source_ledger))
                state["stages"]["shared_search"] = {
                    **deepcopy(source_state["stages"]["shared_search"]),
                    "reused_from": str(source_root),
                    "training_performed_by_this_command": False,
                }
                state["reused_search"] = {
                    "source": str(source_root),
                    "source_protocol": source_state.get("protocol"),
                    "source_status": source_status,
                    "training_epochs_reused": search_epochs,
                    "training_epochs_executed_by_this_command": 0,
                }
                del source_payload, source_state, source_selection
                if reused_fallback:
                    state["reused_search"].update(
                        selection_recomputed_from_completed_trace=True,
                        fallback_last_epochs=NO_FEASIBLE_FALLBACK_LAST_EPOCHS,
                    )
                progress_message(
                    "shared_search",
                    f"reusing completed search selection from {source_root}; epoch={selected['epoch']}"
                    + ("; policy=best_validation_last_30_epochs" if reused_fallback else ""),
                )
            start, end = search_selection_bounds(config)
            if not start <= int(selected["epoch"]) <= end:
                raise ValueError(f"Selected search checkpoint must be inside {start}-{end}")
            selected_carrier, checkpoint = load_model(selected["path"], carrier)
            if reexport_cut is not None:
                new_mask, measured = reexport_router_mask(
                    selected_carrier, selection_trace["source_mask_hash"], selected["epoch"],
                    reexport_cut, float(cfg.accuracy_guided.eligibility.min_keep_ratio),
                )
                selection_trace["source_parameters"] = measured["source_parameters"]
                selected.update(pruning_mask=new_mask, physical_cost=measured["params_after"],
                                selector=measured, selection_predictor="fixed_mask_from_saved_validation_frequencies")
                progress_message("export", f"Reused epoch {selected['epoch']}, frequency cutoff {reexport_cut:g}, "
                                 f"{measured['params_after']:,} compact parameters")
            if "optimizer_state_dict" not in checkpoint:
                raise ValueError("Selected search checkpoint has no optimizer_state_dict for handoff.")
            selected_optimizer = None
            if any(branch["optimizer_state"] == MAPPED_OPTIMIZER for branch in branch_plan):
                selected_optimizer, _ = _build_optimizer(cfg, selected_carrier)
                selected_optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            if any(branch["scheduler_state"] == RESUMED_SCHEDULER for branch in branch_plan):
                if "scheduler_state_dict" not in checkpoint or "scheduler_step_count" not in checkpoint:
                    raise ValueError("Selected search checkpoint has no scheduler state for handoff.")
            mask = selected["pruning_mask"]
            materialized_carrier = materialize_physical_survivor_carrier(selected_carrier, mask)
            with isolated_diagnostic_rng(data.valid_dataloader):
                dependency_safe_validation = evaluate_deployment(
                    materialized_carrier, data.valid_dataloader, device
                )
            materialized_carrier.cpu()
            raw_gated_validation = {
                "accuracy": float(checkpoint["metrics"]["valid_accuracy"]),
                "ce_loss": float(checkpoint["metrics"]["valid_ce_loss"]),
            }
            retained_closed = retained_learned_closed_channels(selected_carrier, mask)
            selection_trace["selection_predictor"] = (
                selected.get("selection_predictor", "dependency_safe_all_physical_survivors_open")
            )
            selected_hash = file_hash(selected["path"])
            identity = {"selected_checkpoint_id": f"shared_search:epoch_{selected['epoch']:04d}:{selected_hash[:16]}",
                "selected_checkpoint_hash": selected_hash,
                "selected_model_state_hash": state_hash(selected_carrier.state_dict()), "mask_hash": mask_hash(mask)}
            selection = {**identity, "pruning_mask": mask, "selected_epoch": selected["epoch"],
                "quality_threshold": selection_trace["quality_threshold"], "reference_epoch": search_epochs,
                "policy": selection_trace["policy"], "trace": selection_trace,
                "selection_predictor": selection_trace["selection_predictor"],
                "raw_gated_validation": raw_gated_validation,
                "dependency_safe_validation": dependency_safe_validation,
                "retained_learned_closed_channels": retained_closed,
                "search_ledger_consumed": deepcopy(search_ledger)}
            if search_selection_bn_batches(config):
                selection.update(
                    selection_validation=deepcopy(selected["selection_validation"]),
                    selection_bn_calibration=deepcopy(selected["selection_bn_calibration"]),
                )
            if reuse_search_from is not None:
                selection["reused_search_from"] = str(Path(reuse_search_from).expanduser().resolve())
            _atomic_copy(selected["path"], output_root / "selected_checkpoint.pt")
            state["selection"] = selection
            write_json(output_root / "selection.json", selection)
            if isinstance(selected_carrier.backbone, RoutedResNet):
                backbone = selected_carrier.backbone
                write_json(output_root / "router_validation.json", {
                    **identity, "epoch": int(backbone.calibration_epoch), "split": "validation",
                    "examples": int(backbone.calibration_examples), "batches": int(backbone.calibration_batch_count),
                    "gates": {name: {"open_frequency": g.validation_open_rate.tolist(),
                                     "mean_probability": g.validation_mean_probability.tolist(),
                                     "activation_threshold": g.gate_threshold,
                                     "min_open_frequency": g.min_open_frequency}
                              for name, g in gates(selected_carrier).items()},
                })
            progress_message("selection", f"selected {identity['selected_checkpoint_id']}; physical_parameters={selected['physical_cost']}")
            branch_models, initialization = build_planned_physical_branches(
                config, selected_carrier, mask, identity, search_only=search_only,
            )
            export_model = branch_models[branch_plan[0]["id"]]
            if sum(p.numel() for p in export_model.parameters()) != selected["physical_cost"]:
                raise AssertionError("Selected cost estimate differs from the actual compact tensors.")
            export_dir = output_root / "export_only"
            export_dir.mkdir()
            if protocol == ABLATION_PROTOCOL and not search_only and "random" in branch_models:
                random_mask = initialization["random"]["pruning_mask"]
                with isolated_diagnostic_rng(data.valid_dataloader):
                    random_equivalence = committed_equivalence(
                        selected_carrier, branch_models["random"], random_mask, sample, device,
                        report_path=export_dir / "random_transfer_equivalence.json",
                    )
                    random_cost = deployment_cost(branch_models["random"], image_shape=image_shape)
                    learned_cost = deployment_cost(export_model, image_shape=image_shape)
                for cost_key in ("physical_total_parameters", "conv_linear_macs_per_image"):
                    if random_cost[cost_key] != learned_cost[cost_key]:
                        raise AssertionError("Matched random export changed " + cost_key)
                initialization["random"]["transfer_equivalence"] = random_equivalence
            source_hash = state_hash(selected_carrier.state_dict())
            physical_hash_before_bn = state_hash(export_model.state_dict())
            # The deployable predictor has every physically retained channel
            # open.  Compare exactly that dependency/floor-safe function to the
            # structural graph; keep the raw gated checkpoint as a diagnostic.
            with phase_progress("export_only", "dependency-safe validation comparison before BN recalibration"):
                comparison = compare_predictors(
                    export_model, materialized_carrier, data.valid_dataloader, device
                )
            report = {**identity, "pruning_mask": mask, "architecture_hash": initialization["architecture_hash"],
                "status": "measured", "training_epochs": 0, "bn_calibration_batches": 0,
                "selection_predictor": selection_trace["selection_predictor"],
                "diagnostic_predictor": "dependency_safe_all_physical_survivors_open_before_bn",
                "raw_gated_validation": raw_gated_validation,
                "dependency_safe_validation": comparison["carry_carrier"],
                "gated_validation": comparison["carry_carrier"],
                "physical_validation_before_bn_calibration": comparison["physical"],
                "physical_validation": comparison["physical"],
                "logits_comparison": comparison["carry_vs_physical"], "diagnostic_overhead": comparison["overhead"],
                "selector": selected["selector"],
                "physical_state_hash_before_bn_calibration": physical_hash_before_bn,
                "physical_state_hash": physical_hash_before_bn,
                "physical_cost": deployment_cost(export_model, image_shape=image_shape),
                "search_carrier_cost": deployment_cost(selected_carrier, image_shape=image_shape),
                "search_carrier_scope": "full-width gated carrier, not a compact model"}
            state["export_only"] = report
            write_json(export_dir / "diagnostics.json", report)
            try:
                with phase_progress("export_only", "checking physical Conv/BN transfer equivalence"):
                    report["transfer_equivalence"] = committed_equivalence(selected_carrier, export_model, mask, sample,
                        device, report_path=export_dir / "transfer_equivalence.json")
            except Exception as exc:
                report.update(status="technical_transfer_failure", non_equivalence_reason=str(exc))
                write_json(export_dir / "diagnostics.json", report)
                raise
            report["retained_learned_closed_channels"] = retained_closed
            # Historical key retained for readers of older artifacts.  This is
            # a countable event, not an error and not subject to a maximum.
            report["blocked_closed_survivors_opened_by_export"] = retained_closed
            try:
                report["gated_equivalence"] = gated_export_equivalence(
                    materialized_carrier, export_model, sample, device
                )
                report["gated_equivalent_on_checked_batch"] = True
            except AssertionError as exc:
                report.update(gated_equivalent_on_checked_batch=False,
                    non_equivalence_reason="dependency_safe_gated_export_function_difference",
                    gated_equivalence_error=str(exc))
            try:
                report["raw_gated_equivalence"] = gated_export_equivalence(
                    selected_carrier, export_model, sample, device
                )
                report["raw_gated_equivalent_on_checked_batch"] = True
            except AssertionError as exc:
                report.update(
                    raw_gated_equivalent_on_checked_batch=False,
                    raw_gated_non_equivalence_reason=("input_dependent_masks_replaced_by_fixed_mask"
                        if isinstance(selected_carrier.backbone, RoutedResNet) else "retained_learned_closed_channels_opened"),
                    raw_gated_equivalence_error=str(exc),
                )
            if (source_hash != state_hash(selected_carrier.state_dict())
                    or physical_hash_before_bn != state_hash(export_model.state_dict())):
                raise AssertionError("Export diagnostics modified weights or BN state.")
            report["weights_and_bn_unchanged_before_calibration"] = True
            if not report["gated_equivalent_on_checked_batch"]:
                report["status"] = "technical_gated_export_failure"
            write_json(export_dir / "diagnostics.json", report)
            if report["status"] == "technical_gated_export_failure":
                raise RuntimeError("Dependency-safe gated/physical export mismatch; see export_only/diagnostics.json")

            calibration_requested = 0 if search_only and protocol == ABLATION_PROTOCOL else int(
                cfg.accuracy_guided.guard.train_bn_calibration_batches
            )
            branch_calibration = {}
            calibration_plan = (branch_plan[:1] if search_only and protocol == ABLATION_PROTOCOL else branch_plan)
            for branch_spec in calibration_plan:
                name = branch_spec["id"]
                model = branch_models[name]
                parameters_before = {
                    key: value.detach().cpu().clone()
                    for key, value in model.named_parameters()
                }
                branch_calibration_requested = (max(search_selection_bn_batches(config), calibration_requested)
                    if name == branch_plan[0]["id"] and search_selection_bn_batches(config)
                    else calibration_requested)
                calibration = {"requested_batches": branch_calibration_requested,
                    "batches": 0, "forward_examples": 0, "wall_seconds": 0.0}
                if branch_calibration_requested:
                    if search_selection_bn_batches(config) and getattr(data.train_dataloader, "persistent_workers", False):
                        raise ValueError("Candidate BN calibration requires persistent_workers=False")
                    with phase_progress(name, f"recalibrating BatchNorm for up to {branch_calibration_requested} train batches"):
                        with isolated_diagnostic_rng(data.train_dataloader):
                            calibrate_bn(
                                model,
                                data.train_dataloader,
                                device,
                                branch_calibration_requested,
                                int(branch_spec["training_seed"]),
                                accounting=calibration,
                            )
                if any(
                    not torch.equal(value.detach().cpu(), parameters_before[key])
                    for key, value in model.named_parameters()
                ):
                    raise AssertionError("BN recalibration changed trainable weights.")
                with isolated_diagnostic_rng(data.valid_dataloader):
                    validation_after_bn = evaluate_deployment(
                        model, data.valid_dataloader, device
                    )
                model.cpu()
                calibration.update(
                    validation_after=validation_after_bn,
                    trainable_weights_unchanged=True,
                    state_hash_after=state_hash(model.state_dict()),
                )
                branch_calibration[name] = calibration

            export_name = branch_plan[0]["id"]
            export_calibration = branch_calibration[export_name]
            physical_hash = state_hash(export_model.state_dict())
            report.update(
                physical_state_hash=physical_hash,
                physical_validation=export_calibration["validation_after"],
                bn_calibration_batches=export_calibration["batches"],
                bn_calibration=export_calibration,
                trainable_weights_unchanged=True,
                bn_state_recalibrated=bool(export_calibration["batches"]),
                weights_and_bn_unchanged=not bool(export_calibration["batches"]),
            )
            state["export_only"] = report
            write_json(export_dir / "diagnostics.json", report)
            atomic_checkpoint(export_dir / "deployment.pt", {**identity, "protocol": protocol,
                "artifact_type": "physical_ungated", "model_state_dict": export_model.state_dict(),
                "model_state_hash": physical_hash, "pruning_mask": mask, "training_epochs": 0,
                "bn_calibration_batches": export_calibration["batches"],
                "bn_calibration": export_calibration, "normalization_metadata": normalization})
            persist()
            progress_message("export_only", f"diagnostics saved: {export_dir / 'diagnostics.json'}")
            if search_only:
                state["status"] = "search_only_completed"
                persist()
                progress_message(
                    "one-shot",
                    "search-only run completed after checkpoint selection and physical export; recovery skipped",
                )
                return state
            held_controller = checkpoint["epoch_event"]["controller_after_feedback"]
            for branch_spec in branch_plan:
                name = branch_spec["id"]
                model = branch_models[name]
                branch_dir = output_root / name
                branch_dir.mkdir()
                ledger = deepcopy(search_ledger)
                pre_bn_initialization_hash = initialization[name]["initialization_state_hash"]
                calibrated_initialization_hash = state_hash(model.state_dict())
                branch = {**identity, "protocol": protocol,
                    "artifact_type": "physical_ungated", "branch": name,
                    "method": branch_spec["method"], "repeat": branch_spec["repeat"],
                    "training_seed": branch_spec["training_seed"],
                    "status": "running", "pruning_mask": mask, "architecture_hash": initialization["architecture_hash"],
                    "initialization_state_hash": calibrated_initialization_hash,
                    "pre_bn_calibration_state_hash": pre_bn_initialization_hash,
                    "bn_calibration": deepcopy(branch_calibration[name]),
                    "initialization": initialization[name]["initialization"], "ledger": ledger,
                    "optimizer_state_initialization": branch_spec["optimizer_state"],
                    "scheduler_state_initialization": branch_spec["scheduler_state"],
                    "normalization_metadata": normalization, "provenance": provenance, "test_evaluated": False}
                branch_mask = mask
                branch_identity = identity
                if protocol == ABLATION_PROTOCOL:
                    branch_mask = initialization[name]["pruning_mask"]
                    branch_identity = {**identity, "mask_hash": mask_hash(branch_mask)}
                    branch.update(
                        **branch_identity, pruning_mask=branch_mask,
                        source_learned_mask_hash=identity["mask_hash"],
                        architecture_hash=initialization[name]["architecture_hash"],
                        random_mask_seed=int(config.one_shot.random_mask_seed) if name == "random" else None,
                    )
                state["branches"][name] = branch
                atomic_checkpoint(branch_dir / "initial_state.pt", {**branch,
                    "model_state_dict": model.cpu().state_dict(), "model_state_hash": state_hash(model.state_dict())})
                optimizer_initializer = None
                if branch_spec["optimizer_state"] == MAPPED_OPTIMIZER:
                    if selected_optimizer is None:
                        raise AssertionError("Mapped optimizer branch has no selected source optimizer.")
                    def optimizer_initializer(target_model, target_optimizer):
                        return transfer_adamw_state_to_structural(
                            selected_carrier,
                            selected_optimizer,
                            target_model,
                            target_optimizer,
                        )
                scheduler_initializer = None
                if branch_spec["scheduler_state"] == RESUMED_SCHEDULER:
                    def scheduler_initializer(target_model, target_optimizer, target_scheduler_state):
                        return transfer_cosine_scheduler_state(
                            checkpoint["scheduler_state_dict"],
                            checkpoint["scheduler_step_count"],
                            target_scheduler_state,
                        )
                scheduler_horizon = (
                    total if branch_spec["scheduler_state"] == RESUMED_SCHEDULER
                    else final_epochs
                )
                paths, stage_record = train_stage(
                    name,
                    model,
                    branch_mask,
                    final_epochs,
                    ledger,
                    structural=True,
                    identity=branch_identity,
                    held_state=held_controller,
                    optimizer_initializer=optimizer_initializer,
                    scheduler_initializer=scheduler_initializer,
                    optimizer_state_policy=branch_spec["optimizer_state"],
                    scheduler_state_policy=branch_spec["scheduler_state"],
                    scheduler_horizon=scheduler_horizon,
                    training_seed=branch_spec["training_seed"],
                    physical_cost=selected["physical_cost"],
                )
                final_candidates = stage_record.pop("streamed_candidates", [])
                with phase_progress(name, f"selecting the frozen deployment from {len(final_candidates) if bounded_checkpoints else len(paths)} validation checkpoints"):
                    for path in ([] if bounded_checkpoints else paths):
                        payload = torch.load(path, map_location="cpu", weights_only=True)
                        final_candidates.append({"path": str(path), "epoch": int(payload["epoch"]),
                            "accuracy": float(payload["metrics"]["valid_accuracy"]),
                            "ce_loss": float(payload["metrics"]["valid_ce_loss"]), "physical_cost": selected["physical_cost"]})
                final_selected, final_selection = select_checkpoint_records(final_candidates, reference[total],
                    float(cfg.training_arguments.adaptive_lambda.hard_drop), search=False)
                deployed, _ = load_model(final_selected["path"], model)
                before = state_hash(deployed.state_dict())
                with phase_progress(name, "validating selected frozen deployment"), isolated_diagnostic_rng(data.valid_dataloader):
                    validation = evaluate_deployment(deployed, data.valid_dataloader, device)
                if state_hash(deployed.state_dict()) != before:
                    raise AssertionError("Frozen deployment validation changed state.")
                deployed.cpu()
                feasible = validation["accuracy"] >= final_selection["quality_threshold"]
                branch.update(status="completed" if feasible else "infeasible", validation=validation,
                    quality_feasible=feasible, quality_threshold=final_selection["quality_threshold"],
                    final_cost=deployment_cost(deployed, image_shape=image_shape), model_state_hash=before,
                    selected_final_checkpoint=str(final_selected["path"]), selected_final_epoch=final_selected["epoch"],
                    training_initializer_verified=stage_record["training_initializer_verified"],
                    optimizer_handoff=stage_record.get("optimizer_handoff"),
                    scheduler_handoff=stage_record.get("scheduler_handoff"),
                    final_training_epochs_executed=final_epochs, per_branch_total_allocated=total,
                    selection_policy=final_selection["policy"], reference_epoch=total)
                atomic_checkpoint(branch_dir / "deployment.pt", {**branch, "model_state_dict": deployed.state_dict()})
                write_json(branch_dir / "branch_state.json", branch)
                persist()
                if not keep_epoch_checkpoints:
                    # Only newly generated, finalized branch artifacts; never source-search files.
                    targets = [Path(path) for path in paths]
                    for path in targets:
                        if (not path.is_file() or path.is_symlink() or path.parent.name != "checkpoints"
                                or branch_dir.resolve() not in path.resolve().parents):
                            raise ValueError(f"Refusing unexpected checkpoint cleanup target: {path}")
                    cleanup = {"files": len(targets), "bytes": sum(path.stat().st_size for path in targets)}
                    for path in targets:
                        path.unlink()
                    branch["completed_epoch_checkpoints_removed"] = cleanup
                    write_json(branch_dir / "branch_state.json", branch)
                    persist()
                    progress_message(name, f"removed {cleanup['files']} completed epoch checkpoints; initial/deployment retained")
                progress_message(name, f"{branch['status']}; validation={validation['accuracy']:.4%}; deployment={branch_dir / 'deployment.pt'}")
                if frozen_deployment_callback is not None:
                    # Selection, full epoch accounting and the immutable deployment
                    # are finalized before the optional external test-only observer.
                    frozen_deployment_callback(deployed, deepcopy(branch), output_root)
            if any(branch["ledger"]["global_training_epoch"] != total for branch in state["branches"].values()):
                raise AssertionError("Each branch must consume its complete attributed search+final budget.")
            state["status"] = "completed"
            comparison_summary = {"protocol": protocol, **identity,
                "architecture_hash": initialization["architecture_hash"],
                "validation": {name: branch["validation"] for name, branch in state["branches"].items()},
                "quality_feasible": {name: branch["quality_feasible"] for name, branch in state["branches"].items()},
                "official_test": None, "test_evaluated": False}
            if protocol == ABLATION_PROTOCOL:
                comparison_summary.update(
                    branch_architecture_hashes={name: branch["architecture_hash"] for name, branch in state["branches"].items()},
                    branch_mask_hashes={name: branch["mask_hash"] for name, branch in state["branches"].items()},
                )
            write_json(output_root / "comparison.json", comparison_summary)
            persist()
            return state
    except Exception as exc:
        state.update(status="interrupted" if isinstance(exc, TrainingInterrupted) else "failed",
                     error=f"{type(exc).__name__}: {exc}")
        persist()
        progress_message("one-shot", f"{state['status']}: {state['error']}; state={output_root / 'one_shot_state.json'}")
        raise

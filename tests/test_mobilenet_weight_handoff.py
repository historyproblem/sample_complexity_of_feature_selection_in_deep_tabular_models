"""Trained MobileNet search -> physical recovery, using synthetic CPU data."""
from copy import deepcopy
from functools import partial
import hashlib
import json
import math
from pathlib import Path

from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from net_complexity.metrics.gumbel import GumbelProbMetric
from net_complexity.models.channel_pruning import (
    apply_channel_mask, build_structurally_pruned_model_from_config,
    transfer_gated_weights_to_structural,
)
from net_complexity.models.feature_selection import (
    ClassificationFeatureSelectionWrapper, get_gumbel_modules,
)
from net_complexity.models.mobilenet_v2 import MobileNetV2, MaskedGumbelInvertedResidual
from net_complexity.models.pruned_mobilenet_v2 import PrunedMobileNetV2
from net_complexity.training import cyclic_channel_pruning as cyclic, engine


SETTING = [[1, 8, 1, 1], [6, 8, 1, 1], [6, 16, 1, 2]]
MASK = {
    "backbone.features.2.gumbel_layer": [0],
    "backbone.features.2.mid_gumbel_layer": [1, 4],
    "backbone.features.3.mid_gumbel_layer": [2],
}


@pytest.fixture(autouse=True)
def single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _trained_source():
    model = ClassificationFeatureSelectionWrapper(
        backbone=MobileNetV2(
            num_classes=3, stem_stride=1, inverted_residual_setting=SETTING,
            block=partial(MaskedGumbelInvertedResidual, gate_internal_width=True,
                          force_ones_mask=True),
        ), lambda_coef=0.001,
    )
    with torch.no_grad():
        for index, parameter in enumerate(model.parameters(), 1):
            parameter.add_(index * 1e-4)
        for module in model.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.running_mean.add_(0.125)
                module.running_var.mul_(1.05)
                module.num_batches_tracked.add_(7)
    return model


def _compact(**kwargs):
    return ClassificationFeatureSelectionWrapper(
        backbone=PrunedMobileNetV2(
            pruning_spec={"features.2": {"output": [0], "mid": [1, 4]},
                          "features.3": {"mid": [2]}},
            num_classes=kwargs.pop("num_classes", 3),
            stem_stride=kwargs.pop("stem_stride", 1),
            inverted_residual_setting=SETTING, **kwargs,
        ), lambda_coef=0.0,
    )


def test_mobile_handoff_copies_trained_weights_bn_and_preserves_forward():
    source, target = _trained_source(), _compact()
    source.backbone.pretrained_weights = "synthetic_pretrained_origin"
    source.backbone.pretrained_parameter_names = frozenset(
        name for name, _ in source.backbone.named_parameters()
        if "classifier" not in name and "gumbel_layer" not in name
    )
    apply_channel_mask(source, MASK)
    before = {name: value.clone() for name, value in source.state_dict().items()}
    transfer_gated_weights_to_structural(source, target)
    assert not get_gumbel_modules(target)
    assert sum(p.numel() for p in target.parameters()) < sum(p.numel() for p in source.parameters())
    torch.testing.assert_close(target.backbone.classifier[1].weight,
                               source.backbone.classifier[1].weight, rtol=0, atol=0)
    mid = [index for index in range(48) if index not in {1, 4}]
    output = list(range(1, 8))
    full, compact = source.backbone.features[2], target.backbone.features[2]
    torch.testing.assert_close(compact.branch.expand[0].weight,
                               full.branch.expand[0].weight[mid], rtol=0, atol=0)
    torch.testing.assert_close(compact.branch.depthwise[0].weight,
                               full.branch.depthwise[0].weight[mid], rtol=0, atol=0)
    torch.testing.assert_close(compact.branch.project.weight,
                               full.branch.project.weight[output][:, mid], rtol=0, atol=0)
    torch.testing.assert_close(compact.branch.depthwise[1].running_mean,
                               full.branch.depthwise[1].running_mean[mid], rtol=0, atol=0)
    torch.testing.assert_close(compact.branch.project_bn.running_var,
                               full.branch.project_bn.running_var[output], rtol=0, atol=0)
    assert int(compact.branch.project_bn.num_batches_tracked) == 7
    assert compact.branch.depthwise[0].groups == len(mid)
    assert target.backbone.pretrained_parameter_names == frozenset(
        name for name in source.backbone.pretrained_parameter_names
        if name in dict(target.backbone.named_parameters())
    )
    source.eval()
    target.eval()
    x, y = torch.randn(2, 3, 8, 8), torch.tensor([0, 1])
    with torch.no_grad():
        torch.testing.assert_close(source(x, y).logits, target(x, y).logits,
                                   rtol=2e-4, atol=2e-5)
    for name, value in source.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)


@pytest.mark.parametrize("gate_output", [False, True])
@pytest.mark.parametrize("keep", ["half", "one"])
def test_full_mobile_handoff_all_tensors_and_deterministic_forward(gate_output, keep):
    """Audit all17 blocks, original coordinates and severely narrowed widths."""
    torch.manual_seed(42)
    source = ClassificationFeatureSelectionWrapper(
        backbone=MobileNetV2(
            num_classes=200,
            block=partial(
                MaskedGumbelInvertedResidual, gate_internal_width=True,
                gate_output=gate_output, train_gate_mode="gumbel_hard",
                eval_gate_mode="deterministic_hard", gate_threshold=0.5,
            ),
        ), lambda_coef=0.1, gumbel_init_mode="paper_resnet50",
    )
    # Non-default trained-like weights and BN state prevent an accidental
    # fresh initialization or partial buffer copy from passing this audit.
    with torch.no_grad():
        for index, parameter in enumerate(source.parameters(), 1):
            parameter.add_(index * 1e-5)
        for module in source.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.weight.uniform_(0.7, 1.3)
                module.bias.uniform_(-0.2, 0.2)
                module.running_mean.uniform_(-0.3, 0.3)
                module.running_var.uniform_(0.7, 1.3)
                module.num_batches_tracked.fill_(17)

    mask, spec = {}, {}
    generator = torch.Generator().manual_seed(7)
    gates = get_gumbel_modules(source)
    assert len(gates) == (26 if gate_output else 16)
    for name, gate in gates.items():
        width = gate.logits.shape[0]
        count = width // 2 if keep == "half" else 1
        survivors = set(torch.randperm(width, generator=generator)[:count].tolist())
        dropped = [channel for channel in range(width) if channel not in survivors]
        mask[name] = dropped
        block_name, boundary = name.removeprefix("backbone.").rsplit(".", 1)
        spec.setdefault(block_name, {})[
            "mid" if boundary == "mid_gumbel_layer" else "output"
        ] = dropped
        with torch.no_grad():
            gate.logits[:, 0].zero_()
            gate.logits[:, 1].fill_(4.0)
            gate.logits[dropped, 1] = -4.0
    apply_channel_mask(source, mask)
    source.backbone.pretrained_parameter_names = frozenset(
        name for name, _ in source.backbone.named_parameters()
        if "classifier" not in name and "gumbel_layer" not in name
    )
    before = {name: tensor.clone() for name, tensor in source.state_dict().items()}
    target = ClassificationFeatureSelectionWrapper(
        backbone=PrunedMobileNetV2(pruning_spec=spec, num_classes=200), lambda_coef=0.0,
    )
    transfer_gated_weights_to_structural(source, target)
    assert not get_gumbel_modules(target)

    # Independent reference slicing: do not call the production narrowing
    # helper to form expected tensors. Check every weight and BN buffer.
    checked = set()
    for index, compact in enumerate(target.backbone.features[1:-1], 1):
        full = source.backbone.features[index]
        boundaries = spec.get(f"features.{index}", {})
        mid = [c for c in range(full.hidden_dim) if c not in boundaries.get("mid", [])]
        output = [c for c in range(full.oup) if c not in boundaries.get("output", [])]
        original = full.branch.state_dict()
        for name, actual in compact.branch.state_dict().items():
            expected = original[name]
            if expected.ndim and name.startswith(("expand.", "depthwise.")):
                expected = expected[mid]
            elif expected.ndim and name == "project.weight":
                expected = expected[output][:, mid]
            elif expected.ndim and name.startswith("project_bn."):
                expected = expected[output]
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            checked.add(f"backbone.features.{index}.branch.{name}")
        assert compact.branch.depthwise[0].groups == len(mid)
    for name, actual in target.state_dict().items():
        if name in checked or name.endswith(("active_selection", "active_indices", "mid_active_indices")):
            continue
        torch.testing.assert_close(actual, before[name], rtol=0, atol=0)
        checked.add(name)
    expected_names = {
        name for name in target.state_dict()
        if not name.endswith(("active_selection", "active_indices", "mid_active_indices"))
    }
    assert checked == expected_names
    assert target.backbone.pretrained_parameter_names == source.backbone.pretrained_parameter_names

    source.eval()
    target.eval()
    with torch.no_grad():
        x, y = torch.randn(2, 3, 64, 64), torch.tensor([0, 199])
        torch.testing.assert_close(source(x, y).logits, target(x, y).logits,
                                   rtol=2e-4, atol=2e-5)
    for name, value in source.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)


@pytest.mark.parametrize("kwargs", [{"num_classes": 4}, {"stem_stride": 2}, {"width_mult": 0.5}])
def test_mobile_handoff_rejects_incompatible_topology_before_any_copy(kwargs):
    source, target = _trained_source(), _compact(**kwargs)
    before = {name: value.clone() for name, value in target.state_dict().items()}
    with pytest.raises(ValueError, match="differ"):
        transfer_gated_weights_to_structural(source, target)
    for name, value in target.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)


def test_mobile_handoff_matches_final_mask_when_nonempty_floor_retains_a_closed_gate():
    source = _trained_source()
    source.set_gumbel_gate_modes(eval_gate_mode="deterministic_hard")
    full = source.backbone.features[2]
    with torch.no_grad():
        full.mid_gumbel_layer.logits[:, 0].zero_()
        full.mid_gumbel_layer.logits[:, 1].fill_(-4.0)
        full.mid_gumbel_layer.logits[0, 1] = -2.0
    dropped = list(range(1, full.hidden_dim))
    apply_channel_mask(source, {"backbone.features.2.mid_gumbel_layer": dropped})
    target = ClassificationFeatureSelectionWrapper(
        backbone=PrunedMobileNetV2(
            pruning_spec={"features.2": {"mid": dropped}},
            num_classes=3, stem_stride=1, inverted_residual_setting=SETTING,
        ), lambda_coef=0.0,
    )
    transfer_gated_weights_to_structural(source, target)
    source.eval()
    target.eval()
    x = torch.randn(2, 8, 8, 8)
    with torch.no_grad():
        raw_hard_output = full(x)
        actual = target.backbone.features[2](x)
        # A retained floor channel is part of the final fixed mask even
        # when its live posterior remains below the search threshold.
        full.mid_gumbel_layer.set_gate_modes(eval_gate_mode="ones")
        fixed_mask_output = full(x)
    torch.testing.assert_close(actual, fixed_mask_output, rtol=2e-4, atol=2e-5)
    assert (actual - raw_hard_output).abs().max() > 1e-5


class SyntheticLoaders:
    constructions = []
    test_reads = 0

    def __init__(self, include_test=True, **kwargs):
        self.include_test = include_test
        type(self).constructions.append(include_test)
        generator = torch.Generator().manual_seed(13)
        dataset = TensorDataset(torch.randn(4, 3, 8, 8, generator=generator), torch.arange(4) % 3)
        self.train_dataloader = DataLoader(dataset, batch_size=2, shuffle=True,
                                         generator=torch.Generator().manual_seed(42))
        self.valid_dataloader = DataLoader(dataset, batch_size=2, shuffle=False)
        self._test = DataLoader(dataset, batch_size=2, shuffle=False)

    @property
    def test_dataloader(self):
        assert self.include_test, "Search must not access official test data."
        type(self).test_reads += 1
        return self._test


def _config():
    return OmegaConf.create({
        "seed": 42, "device": "cpu",
        "model": {
            "_target_": "net_complexity.wrappers.ClassificationFeatureSelectionWrapper",
            "lambda_coef": 0.001, "gumbel_init_mode": "paper",
            "criterion": {"_target_": "torch.nn.CrossEntropyLoss", "label_smoothing": 0.0},
            "regularization_loss": {"_target_": "net_complexity.wrappers.get_gumbel_loss", "_partial_": True},
            "backbone": {
                "_target_": "net_complexity.wrappers.MobileNetV2",
                "num_classes": 3, "stem_stride": 1, "inverted_residual_setting": SETTING,
                "block": {"_target_": "net_complexity.wrappers.MaskedGumbelInvertedResidual",
                          "_partial_": True, "gate_internal_width": True, "force_ones_mask": True},
            },
        },
        "dataloaders": {"_target_": __name__ + ".SyntheticLoaders"},
        "optimizer": {"_target_": "torch.optim.AdamW", "lr": 0.001, "weight_decay": 0.0005},
        "scheduler": {"_target_": "torch.optim.lr_scheduler.CosineAnnealingLR",
                      "T_max": 2, "eta_min": 0.0, "interval": "epoch"},
        "metrics": {
            "_target_": "net_complexity.meta.Metrics",
            "train_metrics": [{"_target_": "net_complexity.metrics.base.MultiLossMetric"}],
            "valid_metrics": [{"_target_": "net_complexity.metrics.base.MultiLossMetric"},
                              {"_target_": "net_complexity.metrics.classification.Accuracy"},
                              {"_target_": "net_complexity.metrics.gumbel.GumbelProbMetric"}],
            "test_metrics": [{"_target_": "net_complexity.metrics.classification.Accuracy"}],
        },
        "training_arguments": {
            "num_epochs": 2, "evaluate_test": True,
            "batchnorm_recalibration": {"enabled": False},
            "adaptive_lambda": {"enabled": True, "warmup_epochs": 0, "log_step_init": 0.1,
                                "adaptive_log_step_enabled": False},
        },
        "run_history": {"root_dir": "unused", "monitor": "valid_accuracy", "mode": "max",
                        "use_hydra_output_dir": False},
        "mlflow": {"enabled": False, "run_name": "synthetic_mobile"},
        "cyclic_channel_pruning": {
            "max_cycles": 1, "gumbel_epochs": 2, "recovery_epochs": 1, "final_epochs": 1,
            "drop_mode": "threshold", "g_prob_threshold": 0.5,
            "channel_selection": "handoff_checkpoint",
            "weight_handoff": {"enabled": True, "checkpoint_name": "best.pt"},
            "recovery_batchnorm_recalibration": {"enabled": False, "num_batches": 1},
            "disable_mlflow_for_cycles": True,
        },
    })


def _snapshot(source, mask, epoch):
    with torch.no_grad():
        for gate in get_gumbel_modules(source).values():
            gate.logits[:, 0].zero_()
            gate.logits[:, 1].fill_(4.0)
        for name, channels in mask.items():
            get_gumbel_modules(source)[name].logits[channels, 1] = -4.0
            # Include an exact p(open)==0.5 boundary in public-driver tests:
            # deterministic hard eval closes ties, and export must agree.
            get_gumbel_modules(source)[name].logits[channels[0], 1] = 0.0
    metric = GumbelProbMetric(log_channel_zero_probs=True)
    metric.update(None, None, None, model=source)
    metrics = {"valid_" + name: value for name, value in metric.compute().items()}
    return {
        "epoch": epoch, "model_state_dict": deepcopy(source.state_dict()), "metrics": metrics,
        "extra_state": {"adaptive_lambda_state": {"last_epoch": epoch, "held": True}},
        "optimizer_state_dict": {"deliberately_not_loaded": True},
        "scheduler_state_dict": {"last_epoch": 99},
    }


@pytest.mark.parametrize("checkpoint_name", ["best.pt", "last.pt"])
@pytest.mark.parametrize("calibrate", [False, True])
@pytest.mark.parametrize("replace_checkpoint", [False, True])
def test_public_driver_uses_one_epoch_for_mask_and_trained_weights(
    tmp_path, monkeypatch, checkpoint_name, calibrate, replace_checkpoint,
):
    cfg = _config()
    cfg.cyclic_channel_pruning.weight_handoff.checkpoint_name = checkpoint_name
    cfg.cyclic_channel_pruning.recovery_batchnorm_recalibration.enabled = calibrate
    cfg.training_arguments.evaluate_test = False
    other_mask = {"backbone.features.2.mid_gumbel_layer": [3]}
    saved = {}
    calls = []
    optimizer_initial_states = []
    original_adamw = torch.optim.AdamW

    class RecordingAdamW(original_adamw):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            optimizer_initial_states.append(len(self.state))

    monkeypatch.setattr(torch.optim, "AdamW", RecordingAdamW)

    def training(config, progress_context=None, model_initializer=None):
        is_recovery = bool(config.channel_pruning.structural)
        calls.append(is_recovery)
        if not is_recovery:
            assert not config.training_arguments.evaluate_test
            source = instantiate(config.model)
            trained = _trained_source()
            source.load_state_dict(trained.state_dict(), strict=True)
            best = _snapshot(source, MASK, 1)
            with torch.no_grad():
                source.backbone.classifier[1].bias.add_(2.0)
            last = _snapshot(source, other_mask, 2)
            directory = tmp_path / "search"
            (directory / "checkpoints").mkdir(parents=True)
            torch.save(best, directory / "checkpoints/best.pt")
            torch.save(last, directory / "checkpoints/last.pt")
            saved.update(best=best, last=last, directory=directory)
            return {"run_dir": str(directory), "best_epoch": 1, "num_epochs_executed": 2,
                    "last_valid_metrics": last["metrics"], "full_train_time_sec": 0.0}
        assert model_initializer is not None
        selected = saved[checkpoint_name.removesuffix(".pt")]
        selected_mask = MASK if checkpoint_name == "best.pt" else other_mask
        source_file = saved["directory"] / "checkpoints" / checkpoint_name
        saved["selected_sha256"] = hashlib.sha256(source_file.read_bytes()).hexdigest()
        if replace_checkpoint:
            # Even a later replacement of the path cannot combine a new model
            # with the already chosen mask: the initializer owns the same read.
            replacement = saved["last"] if checkpoint_name == "best.pt" else saved["best"]
            torch.save(replacement, source_file)
        expected_source = instantiate(cfg.model)
        expected_source.load_state_dict(selected["model_state_dict"], strict=True)
        apply_channel_mask(expected_source, selected_mask)
        expected_source.eval()

        def verify_initializer(target):
            model_initializer(target)
            target.eval()
            x, y = torch.randn(2, 3, 8, 8), torch.tensor([0, 1])
            with torch.no_grad():
                torch.testing.assert_close(target(x, y).logits, expected_source(x, y).logits,
                                           rtol=2e-4, atol=2e-5)
            torch.testing.assert_close(target.backbone.classifier[1].bias,
                                       expected_source.backbone.classifier[1].bias, rtol=0, atol=0)

        return engine.run_training(config, model_initializer=verify_initializer)

    monkeypatch.setattr(cyclic, "run_training", training)
    result = cyclic.run_cyclic_channel_pruning_training(cfg, tmp_path / "output")
    assert calls == [False, True]
    assert optimizer_initial_states == [0]
    selection = result["search_selections"][0]
    assert selection["epoch"] == (1 if checkpoint_name == "best.pt" else 2)
    assert selection["pruning_mask"] == (MASK if checkpoint_name == "best.pt" else other_mask)
    assert selection["checkpoint_sha256"] == saved["selected_sha256"]
    assert selection == result["final_result"]["search_handoff"]
    assert selection["held_adaptive_lambda_state"]["last_epoch"] == selection["epoch"]
    assert not result["weight_handoff"]["optimizer_state_transferred"]
    assert result["training_cost"]["num_epochs_executed"] == 3
    final = result["final_result"]
    history = json.loads((Path(final["run_dir"]) / "summary.json").read_text())
    assert history["runtime"]["search_handoff"]["epoch"] == selection["epoch"]
    assert history["runtime"]["search_handoff"]["checkpoint_sha256"] == selection["checkpoint_sha256"]
    assert not history["runtime"]["optimizer_initializer_applied"]
    assert not history["runtime"]["scheduler_initializer_applied"]
    assert ("pre_training_batchnorm_recalibration" in final) is calibrate
    summary = json.loads((tmp_path / "output/cyclic_summary.json").read_text())
    assert summary["search_selections"][0]["epoch"] == selection["epoch"]


def test_real_synthetic_search_and_recovery_evaluate_only_final_deployment(tmp_path):
    SyntheticLoaders.constructions = []
    SyntheticLoaders.test_reads = 0
    result = cyclic.run_cyclic_channel_pruning_training(_config(), tmp_path)
    assert SyntheticLoaders.constructions == [False, True]
    assert SyntheticLoaders.test_reads == 1
    assert result["num_cycles_completed"] == 1
    assert result["search_selections"][0]["epoch"] == result["cycle_results"][0]["best_epoch"]
    assert "test_accuracy" in result["final_result"]["test_metrics"]


@pytest.mark.parametrize("field,value,match", [
    ("cyclic_channel_pruning.max_cycles", 2, "one search-to-recovery"),
    ("cyclic_channel_pruning.channel_selection", "last_valid_metrics", "same handoff_checkpoint"),
    ("cyclic_channel_pruning.final_epochs", 150, "budget"),
    ("cyclic_channel_pruning.final_epochs", 0, "positive epochs"),
    ("training_arguments.adaptive_lambda.enabled", False, "adaptive lambda"),
    ("model.criterion.label_smoothing", 0.1, "label_smoothing"),
])
def test_invalid_one_pass_settings_fail_before_training(tmp_path, monkeypatch, field, value, match):
    cfg = _config()
    OmegaConf.update(cfg, field, value)
    monkeypatch.setattr(cyclic, "run_training", lambda *args, **kwargs: pytest.fail("Unexpected training"))
    with pytest.raises(ValueError, match=match):
        cyclic.run_cyclic_channel_pruning_training(cfg, tmp_path)


def test_profile_exposes_one_pass_and_requires_existing_reference():
    config_dir = Path(__file__).resolve().parents[1] / "configs"
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        cfg = compose(config_name="cyclic_channel_train", overrides=[
            "experiment=mobilenetv2_single_pass_weight_handoff",
        ])
    assert cfg.cyclic_channel_pruning.max_cycles == 1
    assert cfg.cyclic_channel_pruning.gumbel_epochs + cfg.cyclic_channel_pruning.final_epochs == 45
    assert cfg.cyclic_channel_pruning.channel_selection == "handoff_checkpoint"
    assert cfg.model.criterion.label_smoothing == 0
    assert cfg.training_arguments.adaptive_lambda.enabled
    assert cfg.training_arguments.adaptive_lambda.log_step_init == "auto"
    assert cfg.training_arguments.adaptive_lambda.auto_log_step_epoch_fraction == 1.0
    assert cfg.training_arguments.adaptive_lambda.baseline_history_dir is None
    assert not cfg.training_arguments.adaptive_lambda.allow_baseline_generation
    assert not cfg.cyclic_channel_pruning.recovery_batchnorm_recalibration.enabled


def test_missing_reference_cannot_trigger_hidden_dense_training(tmp_path):
    cfg = _config()
    cfg.training_arguments.adaptive_lambda.baseline_history_dir = str(tmp_path / "missing")
    cfg.training_arguments.adaptive_lambda.allow_baseline_generation = False
    with pytest.raises(FileNotFoundError, match="generation is disabled"):
        engine.run_training(cfg)
    assert not (tmp_path / "missing").exists()


def test_required_reference_cannot_fall_back_to_own_best(tmp_path):
    cfg = _config()
    cfg.training_arguments.adaptive_lambda.allow_baseline_generation = False
    with pytest.raises(ValueError, match="existing validation reference"):
        engine.run_training(cfg)


def test_existing_reference_must_cover_the_complete_search(tmp_path):
    cfg = _config()
    reference = tmp_path / "reference"
    reference.mkdir()
    (reference / "history.csv").write_text("epoch,valid_accuracy\n1,0.5\n")
    cfg.training_arguments.adaptive_lambda.baseline_history_dir = str(reference)
    cfg.training_arguments.adaptive_lambda.allow_baseline_generation = False
    with pytest.raises(ValueError, match="every search epoch"):
        engine.run_training(cfg)


def test_mobile_profile_resolves_auto_step_after_ten_epoch_warmup(tmp_path):
    config_dir = Path(__file__).resolve().parents[1] / "configs"
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        profile = compose(config_name="cyclic_channel_train", overrides=[
            "experiment=mobilenetv2_single_pass_weight_handoff",
        ])
    cfg = _config()
    cfg.model.lambda_coef = profile.model.lambda_coef
    cfg.training_arguments.num_epochs = 30
    cfg.training_arguments.adaptive_lambda = deepcopy(profile.training_arguments.adaptive_lambda)
    reference = tmp_path / "reference"
    reference.mkdir()
    (reference / "history.csv").write_text(
        "epoch,valid_accuracy\n" + "".join(f"{epoch},0.5\n" for epoch in range(1, 31))
    )
    cfg.training_arguments.adaptive_lambda.baseline_history_dir = str(reference)
    cfg.run_history.root_dir = str(tmp_path / "preflight")
    captured = []

    class PreflightComplete(Exception):
        pass

    def inspect_controller(model, controller):
        captured.append(controller.step)
        raise PreflightComplete

    with pytest.raises(PreflightComplete):
        engine.run_training(cfg, runtime_initialized_callback=inspect_controller)
    assert captured == [pytest.approx(math.log(10 / 0.0001) / 20)]


@pytest.mark.parametrize("corruption,match", [
    ("missing_metric", "probabilities"),
    ("nan_metric", "probabilities"),
    ("outside_epoch", "outside"),
    ("wrong_best_epoch", "selected epoch"),
])
def test_inconsistent_checkpoint_fails_before_recovery(tmp_path, monkeypatch, corruption, match):
    cfg = _config()
    calls = []

    def search_only(config, **kwargs):
        assert not calls, "Invalid checkpoint must not reach recovery."
        calls.append(True)
        source = instantiate(config.model)
        payload = _snapshot(source, MASK, 1)
        last_metrics = deepcopy(payload["metrics"])
        key = next(key for key in payload["metrics"] if ".channel_" in key)
        if corruption == "missing_metric":
            del payload["metrics"][key]
        elif corruption == "nan_metric":
            payload["metrics"][key] = float("nan")
        elif corruption == "outside_epoch":
            payload["epoch"] = 3
        directory = tmp_path / "search"
        (directory / "checkpoints").mkdir(parents=True)
        torch.save(payload, directory / "checkpoints/best.pt")
        return {"run_dir": str(directory), "num_epochs_executed": 2,
                "best_epoch": 2 if corruption == "wrong_best_epoch" else 1,
                "last_valid_metrics": last_metrics}

    monkeypatch.setattr(cyclic, "run_training", search_only)
    with pytest.raises(ValueError, match=match):
        cyclic.run_cyclic_channel_pruning_training(cfg, tmp_path / "output")
    assert len(calls) == 1

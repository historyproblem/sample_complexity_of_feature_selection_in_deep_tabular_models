"""Optional pre-recovery BN pass; synthetic CPU inputs only."""
from copy import deepcopy

import pytest
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from omegaconf import OmegaConf

from net_complexity.metrics.base import MultiLossMetric
from net_complexity.models.outputs import ClassifModelOutput
from net_complexity.training import cyclic_channel_pruning
from net_complexity.training.engine import prepare_metrics, train
from net_complexity.training.meta import Metrics


class AugmentedTrainDataset(TensorDataset):
    def __getitem__(self, index):
        x, y = super().__getitem__(index)
        return x + torch.rand_like(x) * 0.1, y


class RecoveryModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.bn = nn.BatchNorm2d(1, momentum=0.25)
        self.dropout = nn.Dropout(0.75)
        self.classifier = nn.Linear(4, 2)
        self.observations = []
        self.bn.running_mean.fill_(99.0)
        self.bn.running_var.fill_(99.0)

    def forward(self, x, y):
        self.observations.append({
            "model_training": self.training,
            "bn_training": self.bn.training,
            "dropout_training": self.dropout.training,
            "grad_enabled": torch.is_grad_enabled(),
            "bn_batches_before": int(self.bn.num_batches_tracked),
            "bn_mean_before": self.bn.running_mean.detach().clone(),
            "input": x.detach().clone(),
        })
        features = self.dropout(self.bn(x))
        logits = self.classifier(features.flatten(1))
        loss = F.cross_entropy(logits, y)
        return ClassifModelOutput(
            logits=logits, ce_loss=loss, loss=loss,
            regularization_loss=loss.new_zeros(()),
        )


class TrainValidOnlyLoaders:
    @property
    def test_dataloader(self):
        raise AssertionError("Calibration and recovery must not read test data.")


def _run_tiny_recovery(enabled, *, num_batches=2, resume_checkpoint=None):
    torch.manual_seed(17)
    model = RecoveryModel()
    initial_parameters = {name: p.detach().clone() for name, p in model.named_parameters()}
    x = torch.arange(32, dtype=torch.float32).reshape(8, 1, 2, 2)
    y = torch.arange(8) % 2
    loaders = TrainValidOnlyLoaders()
    loaders.train_dataloader = DataLoader(
        AugmentedTrainDataset(x, y), batch_size=2, shuffle=True,
        generator=torch.Generator().manual_seed(37),
    )
    loaders.valid_dataloader = DataLoader(
        TensorDataset(x, y), batch_size=2, shuffle=False,
        generator=torch.Generator().manual_seed(41),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    original_step = optimizer.step
    step_observations = []

    def tracked_step(*args, **kwargs):
        if not step_observations:
            assert not optimizer.state
            for name, parameter in model.named_parameters():
                torch.testing.assert_close(parameter, initial_parameters[name], rtol=0, atol=0)
        step_observations.append(int(model.bn.num_batches_tracked))
        return original_step(*args, **kwargs)

    optimizer.step = tracked_step
    arguments = OmegaConf.create({
        "num_epochs": 1,
        "evaluate_test": False,
        "batchnorm_recalibration": {"enabled": False},
        "pre_training_batchnorm_recalibration": {
            "enabled": enabled, "num_batches": num_batches,
        },
    })
    metrics = prepare_metrics(Metrics(
        train_metrics=[MultiLossMetric()], valid_metrics=[MultiLossMetric()], test_metrics=[],
    ))
    result = train(
        model, optimizer, scheduler_state=None, dataloaders=loaders,
        training_arguments=arguments, metrics=metrics, device="cpu",
        exact_resume_checkpoint=resume_checkpoint,
    )
    return model, result, step_observations


@pytest.mark.parametrize("enabled", [False, True])
def test_optional_bn_pass_precedes_first_optimizer_step_and_uses_only_train(enabled):
    model, result, steps = _run_tiny_recovery(enabled)
    calibration = [row for row in model.observations if row["bn_training"] and not row["model_training"]]
    training = [row for row in model.observations if row["model_training"]]
    assert len(calibration) == (2 if enabled else 0)
    assert all(not row["dropout_training"] and not row["grad_enabled"] for row in calibration)
    assert training[0]["bn_batches_before"] == (2 if enabled else 0)
    assert steps[0] == (3 if enabled else 1)
    assert len(steps) == 4
    assert result["num_epochs_executed"] == 1
    assert result["training_ledger"]["optimizer_updates"] == 4
    assert model.bn.momentum == 0.25
    assert int(model.bn.num_batches_tracked) == (6 if enabled else 4)
    if enabled:
        expected_mean = torch.cat([row["input"] for row in calibration]).mean((0, 2, 3))
        torch.testing.assert_close(training[0]["bn_mean_before"], expected_mean)
        info = result["pre_training_batchnorm_recalibration"]
        assert info["num_batches_processed"] == 2
        assert info["num_examples_processed"] == 4
        assert info["data_split"] == "train"
        assert info["position"] == "before_training"
        assert info["optimizer_steps"] == 0
    else:
        assert "pre_training_batchnorm_recalibration" not in result
        torch.testing.assert_close(training[0]["bn_mean_before"], torch.tensor([99.0]))


def test_bn_ablation_preserves_training_rng_shuffle_and_parameter_updates():
    without, _, _ = _run_tiny_recovery(False)
    with_calibration, _, _ = _run_tiny_recovery(True)
    plain_batches = [row["input"] for row in without.observations if row["model_training"]]
    calibrated_batches = [row["input"] for row in with_calibration.observations if row["model_training"]]
    for plain, calibrated in zip(plain_batches, calibrated_batches):
        torch.testing.assert_close(plain, calibrated, rtol=0, atol=0)
    for plain, calibrated in zip(without.parameters(), with_calibration.parameters()):
        torch.testing.assert_close(plain, calibrated, rtol=0, atol=0)


@pytest.mark.parametrize("num_batches", [0, -1])
def test_enabled_calibration_rejects_nonpositive_batch_count(num_batches):
    with pytest.raises(ValueError, match="num_batches"):
        _run_tiny_recovery(True, num_batches=num_batches)


def test_exact_resume_cannot_repeat_initial_bn_calibration(tmp_path):
    with pytest.raises(ValueError, match="Exact resume"):
        _run_tiny_recovery(True, resume_checkpoint=tmp_path / "unused.pt")


@pytest.mark.parametrize("enabled", [False, True])
def test_cyclic_driver_applies_bn_option_only_to_recovery(tmp_path, monkeypatch, enabled):
    config = OmegaConf.create({
        "model": {"lambda_coef": 0.01},
        "training_arguments": {"num_epochs": 1, "adaptive_lambda": {"enabled": False}},
        "cyclic_channel_pruning": {
            "max_cycles": 1, "drop_mode": "threshold", "g_prob_threshold": 0.5,
            "gumbel_epochs": 1, "recovery_epochs": 1, "final_epochs": 1,
            "recovery_batchnorm_recalibration": {"enabled": enabled, "num_batches": 2},
        },
        "run_history": {"root_dir": "outputs/runs", "use_hydra_output_dir": False},
        "mlflow": {"enabled": False, "run_name": "bn_ablation"},
    })
    original = OmegaConf.to_container(config, resolve=True)
    calls = []

    def record_training(cfg, **kwargs):
        calls.append(deepcopy(cfg))
        return {"last_valid_metrics": {}, "num_epochs_executed": 1, "full_train_time_sec": 0.0}

    monkeypatch.setattr(cyclic_channel_pruning, "run_training", record_training)
    cyclic_channel_pruning.run_cyclic_channel_pruning_training(config, tmp_path)
    assert len(calls) == 2
    assert "pre_training_batchnorm_recalibration" not in calls[0].training_arguments
    option = calls[1].training_arguments.pre_training_batchnorm_recalibration
    assert option.enabled is enabled
    assert option.num_batches == 2
    assert calls[1].channel_pruning.structural
    assert not calls[1].training_arguments.adaptive_lambda.enabled
    assert OmegaConf.to_container(config, resolve=True) == original

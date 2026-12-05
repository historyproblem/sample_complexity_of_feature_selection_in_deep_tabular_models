"""Recipe and CUDA-only execution guards; no real models/data/training."""
import json
import math
from pathlib import Path
import sys

from omegaconf import OmegaConf
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_mobilenet_one_epoch as smoke


@pytest.fixture(autouse=True)
def restore_threads():
    previous = torch.get_num_threads()
    yield
    torch.set_num_threads(previous)


def test_one_epoch_recipe_preserves_original_auto_horizon_and_stochastic_gates(tmp_path):
    config = smoke.configured(tmp_path / "data", tmp_path / "reference", tmp_path / "out")
    runtime, step = smoke.runtime_config(config)
    assert config.training_arguments.num_epochs == runtime.training_arguments.num_epochs == 1
    assert config.training_arguments.adaptive_lambda.log_step_init == "auto"
    assert step == pytest.approx(math.log(10)) and runtime.scheduler.T_max == 30
    assert runtime.device == "cuda:0" and runtime.training_arguments.evaluate_test is False
    assert runtime.cyclic_channel_pruning.enabled is False
    assert runtime.training_arguments.adaptive_lambda.enabled is True
    assert runtime.training_arguments.adaptive_lambda.warmup_epochs == 10
    assert runtime.training_arguments.adaptive_lambda.allow_baseline_generation is False
    block = runtime.model.backbone.block
    assert block.train_gate_mode == "gumbel_hard" and block.eval_gate_mode == "deterministic_hard"
    assert block.beta == block.temperature == 1 and block.gate_internal_width
    assert not block.gate_output and block.gate_threshold == .5
    assert runtime.model.criterion.label_smoothing == 0
    assert runtime.dataloaders.batch_size == 128 and runtime.dataloaders.num_workers == 0


def test_cuda_guard_blocks_before_data_model_or_output_creation(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(smoke.engine, "run_training", lambda *a, **k: pytest.fail("training started"))
    output = tmp_path / "absent"
    with pytest.raises(ValueError, match="CUDA is required"):
        smoke.main(["--output", str(output)])
    assert not output.exists()


def test_dry_run_needs_no_gpu_or_data_and_never_trains(tmp_path, monkeypatch):
    monkeypatch.setattr(smoke.engine, "run_training", lambda *a, **k: pytest.fail("training started"))
    output = tmp_path / "absent"
    plan = smoke.main(["--dry-run", "--output", str(output)])
    assert plan["training_epochs"] == 1 and plan["recovery_epochs"] == 0
    assert plan["official_test"] is False and plan["device"] == "cuda:0"
    assert not output.exists()


def test_launcher_calls_single_training_phase_with_test_disabled(tmp_path, monkeypatch):
    monkeypatch.setattr(smoke, "preflight", lambda *a: {"cuda": "fake"})
    calls = []

    def fake_training(config, *, training_ledger):
        assert config.training_arguments.num_epochs == 1
        assert not config.training_arguments.evaluate_test and not config.cyclic_channel_pruning.enabled
        calls.append(OmegaConf.to_container(config, resolve=True))
        training_ledger.update(global_training_epoch=1, search_epochs_consumed=1)
        return {"num_epochs_executed": 1, "test_metrics": {}, "test_evaluation_disabled": True}

    monkeypatch.setattr(smoke.engine, "run_training", fake_training)
    output = tmp_path / "run"
    result = smoke.main(["--output", str(output)])
    assert len(calls) == 1 and result["status"] == "completed"
    assert json.loads((output / "result.json").read_text())["result"]["num_epochs_executed"] == 1

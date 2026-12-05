"""Recipe and CUDA-only execution guards; no real models/data/training."""
import json
import math
import os
from pathlib import Path
import subprocess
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


@pytest.mark.parametrize("threads", [16, 64])
def test_thread_variants_keep_one_epoch_and_workers_zero(tmp_path, threads):
    plan = smoke.main(["--cpu-threads", str(threads), "--dry-run"])
    assert plan["cpu_threads"] == threads and plan["dataloader_workers"] == 0
    assert f"cpu{threads}_" in plan["output"]
    assert plan["training_epochs"] == 1 and not plan["official_test"]


@pytest.mark.parametrize("first_exit", [0, 7])
def test_thread_queue_is_sequential_with_separate_outputs_and_no_install(tmp_path, first_exit):
    python = tmp_path / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    # A shell stub records invocations; no model, GPU, imports or training.
    python.write_text('#!/bin/sh\n'
        'printf "%s|%s|%s|%s\\n" "$OMP_NUM_THREADS" "$MKL_NUM_THREADS" '
        '"$OPENBLAS_NUM_THREADS" "$*" >> "$RECORD"\n'
        f'if [ "$OMP_NUM_THREADS" = 16 ]; then exit {first_exit}; fi\n')
    python.chmod(0o755)
    record = tmp_path / "calls.txt"
    result = subprocess.run(["bash", str(ROOT / "scripts/run_mobilenet_one_epoch_threads.sh")],
        cwd=tmp_path, env={**os.environ, "RECORD": str(record)}, capture_output=True, text=True)
    calls = record.read_text().splitlines()
    expected = [16, 64] if first_exit == 0 else [16]
    assert len(calls) == len(expected) and result.returncode == first_exit
    for line, count in zip(calls, expected):
        assert line.startswith(f"{count}|{count}|{count}|")
        assert f"--cpu-threads {count}" in line and f"cuda_cpu{count}_" in line
        assert "-m pip" not in line and "--inspect" not in line
    assert len(list((tmp_path / "outputs/logs").glob("*.log"))) == len(expected)

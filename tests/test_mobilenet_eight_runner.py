"""Eight pressure levels use the existing handoff/reuse protocol."""
import json
import math
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from test_mobilenet_six_runner import FakeTraining, cohort, prepare
from test_prepare_mobilenet_reference import make_archive


MANIFEST = Path(__file__).resolve().parents[1] / "configs/mobilenet_eight_aggressive.json"


def setup_eight(tmp_path):
    archive = tmp_path / "baseline.tar.gz"
    digest, _, _ = make_archive(archive)
    output = tmp_path / "eight"
    reference = prepare.import_reference(archive, output / "reference", digest)
    identity = json.loads((reference / "reference_provenance.json").read_text())
    plan = cohort.build_plan(cohort.load_manifest(MANIFEST), output=output, reference=identity, device="cpu")
    return plan, cohort.compose_configs(plan)


def test_eight_models_complete_in_pairs_then_reuse_without_fitting(tmp_path):
    plan, configs = setup_eight(tmp_path)
    trainer = FakeTraining()
    report = cohort.execute_plan(plan, configs, trainer=trainer)
    assert [kind for kind, _ in trainer.calls] == ["search", "recovery"] * 8
    assert report["status"] == "completed" and report["completed_stage_epochs"] == 360
    assert len(report["models"]) == 8
    assert all(row["physical_parameters"] == 1200000 for row in report["models"])
    assert all(row["bn_batches_processed"] == 200 and row["test_accuracy"] == 0.7 for row in report["models"])
    assert report["models"][-1]["soft_drop"] == 0.99
    assert report["models"][-1]["hard_drop"] == 1
    assert report["models"][-1]["lambda_cutoff"] == 80
    again = FakeTraining()
    assert cohort.execute_plan(plan, configs, trainer=again)["models"] == report["models"]
    assert not again.calls


def test_eight_models_keep_completed_results_if_a_later_search_fails(tmp_path):
    plan, configs = setup_eight(tmp_path)
    with pytest.raises(RuntimeError, match="Injected failure"):
        cohort.execute_plan(plan, configs, trainer=FakeTraining(fail_at=3))
    report = json.loads((Path(plan["output"]) / "comparison.json").read_text())
    assert report["models"][0]["status"] == "completed"
    assert report["models"][0]["test_accuracy"] == 0.7
    assert report["completed_stage_epochs"] == 45


def test_eight_searches_and_recoveries_can_run_separately(tmp_path):
    plan, configs = setup_eight(tmp_path)
    searches = FakeTraining()
    report = cohort.execute_plan(plan, configs, stage="search", trainer=searches)
    assert len(searches.calls) == 8 and report["status"] == "searches_completed"
    recovery = FakeTraining()
    report = cohort.execute_plan(plan, configs, stage="recover", trainer=recovery)
    assert len(recovery.calls) == 8 and report["completed_stage_epochs"] == 360


def test_eight_dry_run_needs_no_data_or_gpu():
    result = subprocess.run([sys.executable, str(cohort.ROOT / "scripts/run_mobilenet_eight.py"), "--dry-run"],
                            cwd=cohort.ROOT, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    plan = json.loads(result.stdout)
    assert len(plan["searches"]) == len(plan["recoveries"]) == 8
    assert plan["unique_training_epochs"] == 360 and plan["per_model_epochs"] == 45


def test_cap_probe_hits_cutoff_even_with_zero_accuracy(tmp_path):
    from net_complexity.training.adaptive_lambda import AdaptiveLambdaController
    plan, configs = setup_eight(tmp_path)
    identifier = plan["manifest"]["searches"][-1]["id"]
    cfg = configs["search"][identifier]
    adaptive = cfg.training_arguments.adaptive_lambda
    slots = math.floor((cfg.training_arguments.num_epochs * adaptive.auto_log_step_epoch_fraction
                        - adaptive.warmup_epochs) / adaptive.update_every_epochs)
    step = math.log(10 / cfg.model.lambda_coef) / slots
    controller = AdaptiveLambdaController(
        initial_lambda_coef=cfg.model.lambda_coef, warmup_epochs=adaptive.warmup_epochs,
        update_every_epochs=adaptive.update_every_epochs, acc_window=adaptive.acc_window,
        lambda_min=adaptive.lambda_min, lambda_max=adaptive.lambda_max,
        log_step_init=step, adaptive_log_step_enabled=False,
        soft_drop=adaptive.soft_drop, hard_drop=adaptive.hard_drop,
        reference_accuracy_by_epoch={epoch: 0.99 for epoch in range(1, 31)},
    )
    trajectory = []
    for epoch in range(1, 31):
        controller.on_epoch_end(epoch=epoch, model=torch.nn.Linear(1, 1),
                                valid_metrics={"valid_accuracy": 0.0}, apply_lambda=lambda model, value: None)
        trajectory.append(controller.lambda_coef)
    warmup = adaptive.warmup_epochs
    assert trajectory[:warmup] == pytest.approx([cfg.model.lambda_coef] * warmup)
    assert trajectory[warmup] == pytest.approx(10)
    assert trajectory[warmup + 1:] == pytest.approx([80] * (29 - warmup))
    assert cfg.model.gumbel_init_mode == "paper_resnet50"
    assert cfg.model.backbone.block.gate_internal_width and not cfg.model.backbone.block.gate_output
    assert cfg.optimizer.pretrained_lr_scale == 1 and cfg.optimizer.gate_weight_decay_scale == 0
    assert cfg.model.criterion.label_smoothing == cfg.model.entropy_regularization_coef == 0


@pytest.mark.parametrize("field,value", [("soft_drop", 1.01), ("warmup_epochs", 30), ("auto_log_step_epoch_fraction", 0)])
def test_invalid_eight_controller_settings_are_rejected(tmp_path, field, value):
    data = json.loads(MANIFEST.read_text())
    data["searches"][-1][field] = value
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        cohort.load_manifest(path)

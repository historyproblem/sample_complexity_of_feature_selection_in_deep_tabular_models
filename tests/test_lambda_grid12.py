"""Config, real feedback controller and queue checks, without a model fit."""
from pathlib import Path
from types import SimpleNamespace
import csv
import math
import sys

import pytest
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_stochastic_st_night_target4 as night
from net_complexity.training.engine import _build_adaptive_lambda
from test_night_target4 import fake_runtime, FakeTester


def test_grid_and_feedback(tmp_path):
    m = night.load_manifest(night.GRID_CONFIG)
    assert [r["id"] for r in m["candidates"]] == [
        f"{v}_{size}m" for v in "AEBCFD" for size in (5, 10)]
    for i, row in enumerate(m["candidates"]):
        cfg = night.configured(m, row, tmp_path)
        assert night.validate_config(cfg) == 150
        init = (0.01, 0.003, 0.001)[i // 2 % 3]
        step = math.log(1000 if i < 6 else 10000) / 10
        a = cfg.training_arguments.adaptive_lambda
        assert cfg.model.lambda_coef == a.alpha_init == init
        assert (a.soft_drop, a.hard_drop) == ((.00025, .0034) if i % 2 else (.01, .03))
        assert cfg.one_shot.branches == ["inherited"]
        assert night.queue.timing_details(cfg)["resolved_log_step"] == pytest.approx(step)
        model = SimpleNamespace(lambda_coef=init)
        for val, direction in [(.95, 1), (.6, -1)]:
            control = _build_adaptive_lambda(cfg.training_arguments, model,
                                             baseline_accuracy_by_epoch=dict.fromkeys(range(1, 61), .9))
            for epoch in range(1, 12):
                assert control.lambda_coef == init
                control.on_epoch_end(epoch=epoch, model=model, valid_metrics={"accuracy": val},
                                     apply_lambda=lambda *_: None)
            assert control.lambda_coef == pytest.approx(init * math.exp(step * direction))


def test_grid_rejects_mixed_modes(tmp_path):
    m = night.load_manifest(night.GRID_CONFIG)
    cfg = night.configured(m, m["candidates"][0], tmp_path)
    cfg.training_arguments.adaptive_lambda.log_step = "auto"
    with pytest.raises(ValueError):
        night.validate_config(cfg)
    cfg.training_arguments.adaptive_lambda.log_step = night.STEP_VALUES[0]
    plain = OmegaConf.to_container(cfg, resolve=True)
    del plain["one_shot"]["lambda_step_ablation"]
    with pytest.raises(ValueError):
        night.validate_config(plain)
    m["candidates"][0]["hard_drop"] = .0032
    with pytest.raises(ValueError):
        night.validate_grid(m)


def test_all_12_in_order_no_size_filter_and_no_retraining(tmp_path):
    m = night.load_manifest(night.GRID_CONFIG)
    events = []
    FakeTester.events = events
    train, review, check = fake_runtime([3900000, 23547338] * 6, events)
    kwargs = dict(trainer=train, reviewer=review, tester_class=FakeTester, check_recovery=check)
    out = tmp_path / "out"
    result = night.execute(m, out, tmp_path, **kwargs)
    assert result["status"] == "target_completed"
    assert result["target_completed_models"] == 12
    assert result["training_epochs_attributed"] == 1800
    assert events == [(stage, r["id"]) for r in m["candidates"] for stage in ("search", "recovery", "test")]
    with (out / "night_comparison.csv").open() as stream:
        assert [float(r["log_step"]) for r in csv.DictReader(stream)] == [r["log_step"] for r in m["candidates"]]
    events.clear()
    night.execute(m, out, tmp_path, **kwargs)
    assert events == [("reuse_test", r["id"]) for r in m["candidates"]]

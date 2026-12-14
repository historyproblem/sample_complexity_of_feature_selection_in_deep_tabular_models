"""Reproduce the two-point A recipe and extend it without fitting the old points."""
import csv
from pathlib import Path
import sys

import pytest
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_stochastic_st_night_target4 as night
from test_night_target4 import fake_runtime, FakeTester


def test_a5_only_changes_hard_tolerance(tmp_path):
    original = night.load_manifest(night.GRID_CONFIG)
    new = night.load_manifest(night.A5_CONFIG)
    base = night.configured(original, original["candidates"][1], tmp_path)
    assert original["candidates"][1]["id"] == "A_10m"
    assert [r["id"] for r in new["candidates"]] == ["A_12m", "A_16m", "A_21m"]
    for row, hard in zip(new["candidates"], (0.0032, 0.0018, 0.001)):
        cfg = night.configured(new, row, tmp_path)
        assert night.validate_config(cfg) == 150
        assert cfg.training_arguments.adaptive_lambda.hard_drop == hard
        assert cfg.training_arguments.adaptive_lambda.soft_drop == .00025
        assert cfg.model.lambda_coef == .01
        assert night.queue.timing_details(cfg)["resolved_log_step"] == .6907755278982137
        ref = OmegaConf.to_container(base, resolve=True)
        ref["one_shot"]["lambda_step_ablation"] = night.A5_ABLATION
        ref["training_arguments"]["adaptive_lambda"]["hard_drop"] = hard
        assert OmegaConf.to_container(cfg, resolve=True) == ref
    plan = night.main(["--dry-run", "--config", str(night.A5_CONFIG)])
    assert plan["maximum_training_epochs"] == 450


def test_reject_other_lambda_and_old_threshold(tmp_path):
    m = night.load_manifest(night.A5_CONFIG)
    row = m["candidates"][0]
    for updates in (dict(lambda_init=.003), dict(hard_drop=.0034), dict(hard_drop=.003),
                    dict(log_step=night.STEP_VALUES[1]), dict(soft_drop=.01)):
        with pytest.raises(ValueError):
            night.configured(m, dict(row, **updates), tmp_path)
    row["id"] = "A_5m"
    with pytest.raises(ValueError):
        night.validate_grid(m)


def test_three_new_tests_then_merge_exactly_five(tmp_path):
    m = night.load_manifest(night.A5_CONFIG)
    events = []
    FakeTester.events = events
    train, review, check = fake_runtime([12000000, 16000000, 23547338], events)
    kwargs = dict(trainer=train, reviewer=review, tester_class=FakeTester, check_recovery=check)
    out = tmp_path / "extension"
    state = night.execute(m, out, tmp_path, **kwargs)
    assert state["training_epochs_attributed"] == 450
    assert events == [(stage, row["id"]) for row in m["candidates"]
                      for stage in ("search", "recovery", "test")]
    events.clear()
    night.execute(m, out, tmp_path, **kwargs)
    assert events == [("reuse_test", r["id"]) for r in m["candidates"]]
    night.combine_a5(tmp_path, out)
    assert not (out / "series_a5.csv").exists()
    old = tmp_path / "outputs/runs/resnet_lambda12_0e1538e5e809"
    old.mkdir(parents=True)
    prior = dict(status="completed", search_validation_accuracy=.89,
                 recovery_validation_accuracy=.94, test_accuracy=.93,
                 selected_search_epoch=40, fallback_used=False)
    grid = night.load_manifest(night.GRID_CONFIG)
    night.persist(old, {"candidates": [
        dict(row, **prior, physical_parameters=5000000 + i * 3000000)
        for i, row in enumerate(grid["candidates"][:3])]})
    source = old / "night_comparison.csv"
    before = source.read_bytes()
    night.combine_a5(tmp_path, out)
    assert before == source.read_bytes()
    with (out / "series_a5.csv").open() as stream:
        assert [r["id"] for r in csv.DictReader(stream)] == [
            "A_5m", "A_10m", "A_12m", "A_16m", "A_21m"]
    source.write_text(source.read_text().replace("A_5m", "B_5m"))
    with pytest.raises(ValueError):
        night.combine_a5(tmp_path, out)

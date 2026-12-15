"""ResNet-50 two-mode schedule, CPU configuration and simulated wall time."""
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_stochastic_st_night_target4 as night
from net_complexity.training.engine import _build_adaptive_lambda
from test_night_target4 import fake_runtime, FakeTester


def test_two_modes_only_change_initial_lambda_and_tolerances(tmp_path):
    study = night.load_manifest(night.TWO_MODES_CONFIG)
    plan = night.main(["--dry-run", "--config", str(night.TWO_MODES_CONFIG)])
    assert plan["maximum_training_epochs"] == 750
    assert plan["window_seconds"] == 43200
    assert plan["parameter_window"] is None
    assert plan["initial_midpoint_reserve_seconds"] == 105 * 60
    expected = [
        ("strong_A2", .01, .005, .03), ("weak_A6", .001, .000125, .0031),
        ("strong_A6", .01, .000125, .0031), ("weak_A2", .001, .005, .03),
        ("weak_032", .001, .00025, .0032),
    ]
    assert [(r["id"], r["lambda_init"], r["soft_drop"], r["hard_drop"])
            for r in plan["candidates"]] == expected
    prior = night.load_manifest(night.GRID_CONFIG)
    base = night.configured(prior, prior["candidates"][0], tmp_path)
    for row, (_, init, soft, hard) in zip(study["candidates"], expected):
        cfg = night.configured(study, row, tmp_path)
        ref = OmegaConf.to_container(base, resolve=True)
        ref["one_shot"]["lambda_step_ablation"] = night.TWO_MODES_ABLATION
        ref["model"]["lambda_coef"] = init
        ref["training_arguments"]["adaptive_lambda"].update(
            alpha_init=init, soft_drop=soft, hard_drop=hard)
        assert OmegaConf.to_container(cfg, resolve=True) == ref
        assert night.validate_config(cfg) == 150
        assert cfg.seed == 42 and cfg.model.gumbel_init_mode == "paper_resnet50"
        assert cfg.one_shot.branches == ["inherited"]
        assert cfg.training_arguments.adaptive_lambda.initial_search_warmup == 10
        assert night.queue.timing_details(cfg)["resolved_log_step"] == math.log(1000) / 10
        model = SimpleNamespace(lambda_coef=init)
        controller = _build_adaptive_lambda(cfg.training_arguments, model,
                                           baseline_accuracy_by_epoch=dict.fromkeys(range(1, 61), .9))
        for epoch in range(1, 12):
            assert controller.lambda_coef == init
            controller.on_epoch_end(epoch=epoch, model=model, valid_metrics={"accuracy": .95},
                                    apply_lambda=lambda *_: None)
        assert controller.lambda_coef == pytest.approx(init * 1.9952623149688795)


def test_refuse_mutated_or_mixed_settings(tmp_path):
    m = night.load_manifest(night.TWO_MODES_CONFIG)
    row = m["candidates"][0]
    for updates in [dict(lambda_init=.003), dict(hard_drop=.0031), dict(log_step="auto"),
                    dict(log_step=.9210340371976183), dict(gate_init="paper_resnet50_p88")]:
        with pytest.raises(ValueError):
            night.configured(m, dict(row, **updates), tmp_path)
    m["candidates"].reverse()
    with pytest.raises(ValueError):
        night.validate_grid(m)


def timed_run(tmp_path, search, recovery):
    events = []
    FakeTester.events = events
    m = night.load_manifest(night.TWO_MODES_CONFIG)
    clock = [0]
    train, review, check = fake_runtime([5000000, 23000000, 17500000, 10000000, 22000000], events)

    def simulate(cfg, path, **kwargs):
        train(cfg, path, **kwargs)
        clock[0] += search if kwargs.get("search_only") else recovery

    def run(deadline=None):
        return night.execute(m, tmp_path / "out", tmp_path, clock=lambda: clock[0],
                             trainer=simulate, reviewer=review, check_recovery=check,
                             tester_class=FakeTester, deadline_unix=deadline)
    return run, events, clock


def test_four_complete_no_short_fifth_or_budget_reset(tmp_path):
    run, events, clock = timed_run(tmp_path, 79 * 60, 90 * 60)
    state = run()
    assert state["training_epochs_attributed"] == 600
    assert state["status"] == "time_budget_reached"
    assert state["deferred_stage"]["id"] == "weak_032"
    assert state["completed_models"] == ["strong_A2", "weak_A6", "strong_A6", "weak_A2"]
    assert events == [(stage, name) for name in state["completed_models"]
                      for stage in ("search", "recovery", "test")]
    assert not (tmp_path / "out/weak_032").exists()
    events.clear()
    assert run(clock[0] + 43200)["operational_time_budget"]["deadline_unix"] == 43200
    assert events == [("reuse_test", name) for name in state["completed_models"]]


@pytest.mark.parametrize("extra,expected", [(0, 5), (1, 4)])
def test_fifth_only_if_midpoint_fits_to_the_second(tmp_path, extra, expected):
    # First four last 615 minutes in total, so there are exactly 105 minutes left.
    run, events, clock = timed_run(tmp_path, 75 * 60, 78 * 60 + 45 + extra)
    state = run()
    assert len(state["completed_models"]) == expected
    assert len(events) == expected * 3 and events[-1][0] == "test"
    if expected == 5:
        assert clock[0] > 43200
        assert state["status"] == "target_completed"


def test_midpoint_updates_for_slow_gpu_and_never_discards_recovery(tmp_path):
    assert night.midpoint_reserve(90 * 60, 120 * 60) == 116 * 60
    assert night.midpoint_reserve(85 * 60, 180 * 60) == 138.5 * 60
    run, events, clock = timed_run(tmp_path, 90 * 60, 114 * 60)
    # After three runs 108 minutes remain: fixed 105 would admit a fourth incorrectly.
    state = run()
    assert state["deferred_stage"]["reserved_seconds"] == 115 * 60
    assert state["training_epochs_attributed"] == 450
    assert len(events) == 9


def test_sudden_search_slowdown_keeps_checkpoint_before_recovery(tmp_path):
    run, events, clock = timed_run(tmp_path, 95 * 60, 90 * 60)
    state = run(deadline=105 * 60)
    assert events == [("search", "strong_A2")]
    assert state["deferred_stage"]["phase"] == "recovery"
    assert state["deferred_stage"]["reserved_seconds"] == 20 * 60
    assert (tmp_path / "out/strong_A2/internal/search/selected_checkpoint.pt").is_file()
    assert run()["status"] == "time_budget_reached"
    assert events == [("search", "strong_A2")]

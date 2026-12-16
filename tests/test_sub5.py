"""Resource and eligibility checks. No CIFAR-10 training."""
from pathlib import Path
import sys
import pytest
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_stochastic_st_night_target4 as night
from test_night_target4 import fake_runtime, FakeTester


def test_preserve_a_except_thresholds(tmp_path):
    grid = night.load_manifest(night.GRID_CONFIG)
    original = night.configured(grid, grid["candidates"][0], tmp_path)
    assert grid["candidates"][0]["id"] == "A_5m"
    m = night.load_manifest(night.SUB5_CONFIG)
    assert len(m["candidates"]) == 9
    for row in m["candidates"]:
        cfg = night.configured(m, row, tmp_path)
        base = OmegaConf.to_container(original, resolve=True)
        for k in ("soft_drop", "hard_drop"):
            base["training_arguments"]["adaptive_lambda"][k] = row[k]
        assert OmegaConf.to_container(cfg, resolve=True) == base
        assert night.validate_config(cfg) == 150
        assert night.resolved_branch_plan(cfg)[0]["training_seed"] == 42
    for changed in [dict(parameter_window={"minimum":1,"maximum":5000000}),
                    dict(seed=43), dict(warmup=15), dict(initializer_model_state_hash="changed")]:
        with pytest.raises(ValueError):
            night.validate_grid(dict(m, **changed))
    assert night.in_window(4999999, m)
    assert not night.in_window(5000000, m)
    assert not night.in_window(5001034, m)


def scenario(tmp_path, sizes, search=80, recovery=74, budget=None, wrong=False, start=0):
    m = night.load_manifest(night.SUB5_CONFIG)
    ids = [r["id"] for r in m["candidates"]]
    events = []
    FakeTester.events = events
    train, review, check = fake_runtime(sizes, events)
    now = [start]

    class Tester(FakeTester):
        def finish(self):
            result = super().finish()
            result["runs"][0]["physical_parameters"] = 5000000 if wrong else sizes[ids.index(self.id)]
            return result

    def timed(*args, **kwargs):
        train(*args, **kwargs)
        now[0] += 60 * (search if kwargs.get("search_only") else recovery)

    state = night.execute(m, tmp_path/"out", tmp_path, clock=lambda:now[0],
                          deadline_unix=budget, trainer=timed, reviewer=review,
                          check_recovery=check, tester_class=Tester)
    return state, events, now[0]


def test_gate_and_time(tmp_path):
    st, ev, end = scenario(tmp_path, [5001034,4999999,5000000,4900000,4750000,5200000,4800000,4700000,4500000])
    tested = [name for step,name in ev if step=="test"]
    assert tested == ["sub5_02","sub5_04","sub5_05"]
    assert st["status"]=="time_budget_reached" and end <= night.SUB5_SECONDS
    assert st["candidates"][0]["status"]=="skipped_parameter_window"
    assert st["candidates"][2]["status"]=="skipped_parameter_window"
    assert st["searches_completed"] == 6


def test_no_hit_spends_only_search(tmp_path):
    state, events, end = scenario(tmp_path,[5100000]*9)
    assert state["training_epochs_attributed"]==540
    assert all(step=="search" for step,_ in events)
    assert state["status"]=="exhausted_candidates" and end==12*3600


def test_fast_gpu_max_five(tmp_path):
    state, events, end = scenario(tmp_path,[4800000]*9,search=70,recovery=65)
    assert state["status"]=="target_completed" and len(state["completed_models"])==5
    assert len(events)==15 and end<=night.SUB5_SECONDS


def test_slow_gpu_adjusts_reserve(tmp_path):
    state, _, _ = scenario(tmp_path,[4800000]*9,search=100,recovery=90)
    assert state["operational_time_budget"]["search_reserve_seconds"]==104*60
    assert state["operational_time_budget"]["recovery_and_test_reserve_seconds"]==94*60


def test_no_unfinished_recovery_and_deadline_persisted(tmp_path):
    state, events, _ = scenario(tmp_path,[4800000]*9,budget=2*3600)
    assert state["deferred_stage"]["phase"]=="recovery"
    assert len(events)==1
    state, events, _ = scenario(tmp_path,[4800000]*9,budget=24*3600,start=81*60)
    assert state["operational_time_budget"]["deadline_unix"]==2*3600
    assert events==[]


def test_final_size_rechecked(tmp_path):
    with pytest.raises(ValueError,match="Tested network"):
        scenario(tmp_path,[4800000]*9,wrong=True)

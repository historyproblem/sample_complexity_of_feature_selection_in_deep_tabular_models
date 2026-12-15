"""Large-side A sweep. No actual model training or data access."""
import csv
from copy import deepcopy
from itertools import product
from pathlib import Path
import sys

import pytest
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_stochastic_st_night_target4 as night
from test_night_target4 import fake_runtime, FakeTester


def test_six_against_both_original_a_recipes(tmp_path):
    base = night.load_manifest(night.GRID_CONFIG)
    new = night.load_manifest(night.LARGE_A_CONFIG)
    rows = new["candidates"]
    assert len(rows) == 6
    assert {(r["soft_drop"], r["hard_drop"]) for r in rows} == set(
        product((.00005, .000125), (.0002, .001, .0032)))
    for old in base["candidates"][:2]:
        assert old["id"] in {"A_5m", "A_10m"}
        prior = night.configured(base, old, tmp_path)
        night.verify_prior_a(prior)
        for row in rows:
            current = night.configured(new, row, tmp_path)
            assert night.validate_config(current) == 150
            expected = OmegaConf.to_container(prior, resolve=True)
            for key in ("soft_drop", "hard_drop"):
                expected["training_arguments"]["adaptive_lambda"][key] = row[key]
            assert OmegaConf.to_container(current, resolve=True) == expected
            assert current.seed == current.dataloaders.seed == current.dataloaders.loader_seed == 42
            assert night.resolved_branch_plan(current)[0]["training_seed"] == 42
    plan = night.main(["--dry-run", "--config", str(night.LARGE_A_CONFIG)])
    assert plan["maximum_training_epochs"] == 900


def test_configuration_guard(tmp_path):
    m = night.load_manifest(night.LARGE_A_CONFIG)
    for k, v in (("seed", 43), ("warmup", 15), ("split_indices_hash", "changed"),
                 ("initializer_model_state_hash", "other"), ("parameter_window", {})):
        with pytest.raises(ValueError):
            night.validate_grid(dict(m, **{k: v}))
    for k, v in (("lambda_init", .001), ("log_step", night.STEP_VALUES[1]),
                 ("gate_init", "paper_resnet50_p88"), ("hard_drop", .0034)):
        bad = deepcopy(m)
        bad["candidates"][0][k] = v
        with pytest.raises(ValueError):
            night.validate_grid(bad)
    cfg = night.configured(m, m["candidates"][0], tmp_path)
    for k, v in (("seed", 43), ("dataloaders.loader_seed", 43), ("optimizer.lr", .002),
                 ("model.gumbel_init_mode", "other"), ("training_arguments.audit_data_seed", 43)):
        bad = deepcopy(cfg)
        OmegaConf.update(bad, k, v)
        with pytest.raises(ValueError):
            night.verify_prior_a(bad)


def test_all_six_get_recovery_and_frozen_test(tmp_path):
    m = night.load_manifest(night.LARGE_A_CONFIG)
    events = []
    FakeTester.events = events
    train, review, check = fake_runtime([5500000, 10000000, 17500000, 20000000, 22000000, 23547338], events)
    kwargs = dict(trainer=train, reviewer=review, tester_class=FakeTester, check_recovery=check)
    out = tmp_path / "out"
    state = night.execute(m, out, tmp_path, **kwargs)
    assert state["training_epochs_attributed"] == 900
    assert state["status"] == "target_completed"
    assert events == [(stage, r["id"]) for r in m["candidates"] for stage in ("search", "recovery", "test")]
    with (out / "night_comparison.csv").open() as stream:
        assert len(list(csv.DictReader(stream))) == 6
    events.clear()
    night.execute(m, out, tmp_path, **kwargs)
    assert events == [("reuse_test", r["id"]) for r in m["candidates"]]

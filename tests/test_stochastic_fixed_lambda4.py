"""Constant search coefficients with real gated optimization, no real CIFAR."""
from pathlib import Path
import sys

from omegaconf import OmegaConf
import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_stochastic_st_followup as queue
import run_stochastic_st_full4 as launcher
from net_complexity.training.one_shot_pruning_config import compose_config, to_v3_config, validate_config
from test_pruning_ablations import fixture as synthetic_config
from test_stochastic_st_followup import arguments

CONFIG = ROOT / "configs/experiment/pruning_v3/stochastic_st_fixed4.yaml"


@pytest.fixture(autouse=True)
def cpu_thread():
    n = torch.get_num_threads(); torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


@pytest.mark.parametrize("config,values", [
    (CONFIG, [.0001, .001, .01, .1]),
    (ROOT / "configs/experiment/pruning_v3/stochastic_st_fixed_stronger4.yaml", [.25, .5, 1., 2.]),
])
def test_constant_grid_budget_and_exact_control_recipe(tmp_path, config, values):
    study = queue.load_study(config)
    plan = launcher.main(["--config", str(config), "--dry-run", "--output", str(tmp_path / "absent")])
    assert plan["models"] == plan["new_searches"] == 4 and plan["new_training_epochs"] == 600
    assert plan["recovery_branches_per_model"] == ["inherited"] and plan["test_after_each_model"]
    assert [r["lambda_const"] for r in plan["models_in_order"]] == values
    for row in study["searches"]:
        cfg = queue.configured(study, row, arguments(None))
        expected = compose_config("experiment/pruning_v3/stochastic_st_inherited", [
            "training_arguments.adaptive_lambda.soft_drop=0.015", "training_arguments.adaptive_lambda.hard_drop=0.05"],
            dense_source=ROOT / study["reference_output"])
        expected.training_arguments.adaptive_lambda.enabled = False
        expected.device = cfg.device
        expected.model.lambda_coef = expected.training_arguments.adaptive_lambda.alpha_init = row["lambda_const"]
        OmegaConf.update(expected, "one_shot.fixed_search_lambda", row["lambda_const"], force_add=True)
        assert OmegaConf.to_container(cfg, resolve=True) == OmegaConf.to_container(expected, resolve=True)
        assert validate_config(cfg) == 150 and cfg.training_arguments.adaptive_lambda.alpha_max == 80
    assert not (tmp_path / "absent").exists()


@pytest.mark.parametrize("value", [.0001, .001, .01, .1, .25, .5, 1., 2.])
def test_actual_search_is_constant_with_penalty_and_recovery_has_no_gates(tmp_path, monkeypatch, value):
    import net_complexity.training.one_shot_pruning as runtime
    import net_complexity.training.engine as engine
    from net_complexity.models.pruning_budget import gates
    cfg = synthetic_config(tmp_path / "inputs")
    cfg.one_shot.branches = ["inherited"]
    cfg.training_arguments.adaptive_lambda.enabled = False
    cfg.model.backbone.resnet_block.train_gate_mode = "gumbel_hard"
    cfg.model.backbone.resnet_block.eval_gate_mode = "deterministic_hard"
    cfg.model.backbone.resnet_block.beta = cfg.model.backbone.resnet_block.temperature = 1.
    cfg.model.lambda_coef = cfg.training_arguments.adaptive_lambda.alpha_init = value
    OmegaConf.update(cfg, "one_shot.fixed_search_lambda", value, force_add=True)
    validate_config(cfg)
    original = engine._build_adaptive_lambda; called = []

    def observe(arguments, model, **kwargs):
        assert not arguments.adaptive_lambda.enabled
        result = original(arguments, model, **kwargs)
        assert result is None
        called.append(model.lambda_coef)
        return result

    monkeypatch.setattr(engine, "_build_adaptive_lambda", observe)
    source = tmp_path / "search"
    state = runtime.run_one_shot_pruning(cfg, source, search_only=True, bounded_checkpoints=True)
    entries = state["stages"]["shared_search"]["epoch_events"]
    assert len(entries) == 3 and all(e["lambda_used"] == e["lambda_next"] == value for e in entries)
    assert all(e["controller_updates_enabled"] is False and e["lambda_policy"] == "fixed" for e in entries)
    assert entries[0]["train_L_gate_mean"] > 0
    assert state["shared_search_ledger"]["search_epochs_consumed"] == 3
    callback = []
    result = runtime.run_one_shot_pruning(cfg, tmp_path / "recovery", reuse_search_from=source,
        bounded_checkpoints=True, keep_epoch_checkpoints=False,
        frozen_deployment_callback=lambda model, branch, path: callback.append(not gates(model)))
    assert called == [value, 0.] and callback == [True]
    branch = result["branches"]["inherited"]
    assert branch["ledger"]["global_training_epoch"] == 5 and branch["ledger"]["search_epochs_consumed"] == 3
    assert result["stages"]["inherited"]["stage_metadata"]["held_controller_state"]["runtime"]["lambda_coef"] == value


def test_other_studies_cannot_change_initial_coefficient_without_fixed_marker():
    cfg = compose_config("experiment/pruning_v3/stochastic_st_inherited")
    cfg.model.lambda_coef = cfg.training_arguments.adaptive_lambda.alpha_init = .1
    with pytest.raises(ValueError): validate_config(cfg)


def test_legacy_schema_adapter_does_not_mutate_public_fixed_policy():
    cfg = compose_config("experiment/pruning_v3/stochastic_st_fixed")
    for value in (cfg, OmegaConf.to_container(cfg, resolve=True)):
        shared = to_v3_config(value)
        assert shared.training_arguments.adaptive_lambda.enabled is True
        assert OmegaConf.create(value).training_arguments.adaptive_lambda.enabled is False


@pytest.mark.parametrize("last_value", [0.1, 1.0, 10.0])
def test_stronger_grid_rejects_mixing_duplicates_and_unapproved_constants(tmp_path, last_value):
    study = queue.load_study(ROOT / "configs/experiment/pruning_v3/stochastic_st_fixed_stronger4.yaml")
    study["searches"][-1]["lambda_const"] = last_value
    path = tmp_path / "changed.yaml"
    path.write_text(yaml.safe_dump(study))
    with pytest.raises(ValueError):
        queue.load_study(path)

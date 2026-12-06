"""Weaker initial adaptive coefficients, preserving gate initialization/recipe."""
from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace

from omegaconf import OmegaConf
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import run_stochastic_st_followup as queue
import run_stochastic_st_weaker_lambda2 as launch
from net_complexity.training.one_shot_pruning_config import compose_config,validate_config


def test_full_budget_auto_steps_and_exact_recipe_diff(tmp_path):
    plan=launch.main(["--dry-run","--shared-root",str(tmp_path)])
    assert plan["models"]==2 and plan["new_training_epochs"]==300
    assert plan["recovery_branches_per_model"]==["inherited"] and plan["test_after_each_model"]
    assert [r["lambda_init"] for r in plan["models_in_order"]]==[.0003,.0001]
    assert [r["resolved_log_step"] for r in plan["models_in_order"]]==pytest.approx([1.0414313176302118,1.151292546497023])
    study=queue.load_study(launch.DEFAULT_CONFIG)
    anchor=queue.load_study(ROOT/"configs/experiment/pruning_v3/stochastic_st_large_search3.yaml")
    args=SimpleNamespace(dense_source=tmp_path/"same_reference",device=None)
    baseline=queue.configured(anchor,anchor["searches"][0],args)
    for row in study["searches"]:
        actual=queue.configured(study,row,args)
        expected=deepcopy(baseline)
        expected.model.lambda_coef=expected.training_arguments.adaptive_lambda.alpha_init=row["lambda_init"]
        OmegaConf.update(expected,"one_shot.lambda_initialization_ablation","weaker_lambda_v1",force_add=True)
        assert OmegaConf.to_container(actual,resolve=True)==OmegaConf.to_container(expected,resolve=True)
        assert actual.model.gumbel_init_mode=="paper_resnet50"
        assert actual.training_arguments.adaptive_lambda.enabled and actual.training_arguments.adaptive_lambda.log_step=="auto"
        assert validate_config(actual)==150
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("value", [.0003,.0001])
def test_old_studies_cannot_silently_change_lambda_initialization(value):
    cfg=compose_config("experiment/pruning_v3/stochastic_st_inherited")
    cfg.model.lambda_coef=cfg.training_arguments.adaptive_lambda.alpha_init=value
    with pytest.raises(ValueError):validate_config(cfg)


def test_weaker_lambda_marker_rejects_gate_initialization_change():
    cfg=compose_config("experiment/pruning_v3/stochastic_st_weaker_lambda")
    cfg.model.gumbel_init_mode="paper"
    with pytest.raises(ValueError,match="gate initialization"):validate_config(cfg)

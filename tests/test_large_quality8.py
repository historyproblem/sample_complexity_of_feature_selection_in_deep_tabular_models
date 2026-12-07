"""Large-model lambda/threshold sweep: CPU config and orchestration checks only."""
from copy import deepcopy
from pathlib import Path
import sys

import pytest
from omegaconf import OmegaConf

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import run_stochastic_st_night_target4 as night
from test_night_target4 import fake_runtime,FakeTester
from net_complexity.training.one_shot_pruning_config import compose_config,validate_config


def test_exact_approved_order_and_dry_run_budget(tmp_path):
    m=night.load_manifest(night.QUALITY8_CONFIG)
    expected=[(.001,.000125,.0036),(.0003,.00025,.0036),(.001,.00025,.0036),(.001,.000125,.0031),
              (.0003,.000125,.0036),(.0003,.000125,.0031),(.001,.00025,.0031),(.0003,.00025,.0031)]
    assert [(r["lambda_init"],r["soft_drop"],r["hard_drop"]) for r in m["candidates"]]==expected
    plan=night.main(["--config",str(night.QUALITY8_CONFIG),"--dry-run","--output",str(tmp_path/"absent")])
    assert plan["max_searches"]==8 and plan["target_full_models"]==4
    assert plan["maximum_training_epochs"]==840 and plan["minimum_training_epochs_if_first_four_qualify"]==600
    assert not (tmp_path/"absent").exists()


def test_all_eight_recipes_only_change_approved_method_parameters(tmp_path):
    m=night.load_manifest(night.QUALITY8_CONFIG)
    baseline=compose_config("experiment/pruning_v3/stochastic_st_inherited",dense_source=tmp_path/"reference")
    for row in m["candidates"]:
        cfg=night.configured(m,row,tmp_path/"reference")
        expected=deepcopy(baseline)
        expected.model.lambda_coef=expected.training_arguments.adaptive_lambda.alpha_init=row["lambda_init"]
        expected.training_arguments.adaptive_lambda.soft_drop=row["soft_drop"]
        expected.training_arguments.adaptive_lambda.hard_drop=row["hard_drop"]
        OmegaConf.update(expected,"one_shot.night_size_window_sweep","target4_quality8_v1",force_add=True)
        assert OmegaConf.to_container(cfg,resolve=True)==OmegaConf.to_container(expected,resolve=True)
        assert validate_config(cfg)==150
        block=cfg.model.backbone.resnet_block
        assert block.train_gate_mode=="gumbel_hard" and block.eval_gate_mode=="deterministic_hard"
        assert block.beta==block.temperature==1 and block.gate_threshold==.5
        assert cfg.model.gumbel_init_mode=="paper_resnet50"
        assert cfg.model.criterion.get("label_smoothing",0)==0
        assert cfg.training_arguments.adaptive_lambda.enabled and cfg.training_arguments.adaptive_lambda.log_step=="auto"
        details=night.queue.timing_details(cfg)
        assert details["resolved_log_step"]==pytest.approx(1.041431317630212 if row["lambda_init"]==.0003 else .9210340371976183)


def test_skip_recovery_test_order_stop_at_four_and_completed_reuse(tmp_path):
    m=night.load_manifest(night.QUALITY8_CONFIG);events=[];FakeTester.events=events
    train,review,check=fake_runtime([12000000,21000000,24000000,18000000,22000000,17500000,20000000,20000000],events)
    output=tmp_path/"out"
    result=night.execute(m,output,tmp_path/"reference",trainer=train,reviewer=review,tester_class=FakeTester,check_recovery=check)
    assert result["status"]=="target_completed" and result["searches_completed"]==6
    assert result["training_epochs_attributed"]==720
    expected=[]
    for i,row in enumerate(m["candidates"][:6]):
        expected.append(("search",row["id"]))
        if i not in (0,2):expected.extend([("recovery",row["id"]),("test",row["id"])])
    assert events==expected
    assert not (output/m["candidates"][6]["id"]).exists()
    assert (output/m["candidates"][0]["id"]/"internal/search/selected_checkpoint.pt").is_file()
    assert result["candidates"][0]["soft_drop"]==m["candidates"][0]["soft_drop"]
    assert result["candidates"][1]["test_accuracy"]==.1  # Test quality is not an acceptance criterion.
    events.clear()
    again=night.execute(m,output,tmp_path/"reference",trainer=train,reviewer=review,tester_class=FakeTester,check_recovery=check)
    assert again["status"]=="target_completed"
    assert len(events)==4 and all(e[0]=="reuse_test" for e in events)


def test_all_eight_miss_means_no_ninth_search_or_recovery(tmp_path):
    m=night.load_manifest(night.QUALITY8_CONFIG);events=[];FakeTester.events=events
    train,review,check=fake_runtime([12000000]*8,events)
    result=night.execute(m,tmp_path/"out",tmp_path/"reference",trainer=train,reviewer=review,tester_class=FakeTester,check_recovery=check)
    assert result["status"]=="exhausted_candidates" and result["completed_models"]==[]
    assert result["searches_completed"]==8 and result["training_epochs_attributed"]==480
    assert len(events)==8 and all(e[0]=="search" for e in events)


@pytest.mark.parametrize("field,value",[("model.gumbel_init_mode","paper_resnet50_p88"),
    ("training_arguments.adaptive_lambda.soft_drop",.001),
    ("training_arguments.adaptive_lambda.hard_drop",.004),
    ("training_arguments.adaptive_lambda.enabled",False),
    ("model.backbone.resnet_block.beta",0),
    ("training_arguments.adaptive_lambda.initial_search_warmup",15)])
def test_quality8_preserves_scientific_guards(tmp_path,field,value):
    m=night.load_manifest(night.QUALITY8_CONFIG)
    cfg=night.configured(m,m["candidates"][0],tmp_path/"reference")
    OmegaConf.update(cfg,field,value)
    with pytest.raises(ValueError):validate_config(cfg)

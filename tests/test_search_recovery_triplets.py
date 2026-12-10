"""Search-size-triplet order, fixed science and relative-time admission; no real fits."""
from copy import deepcopy
from pathlib import Path
import random
import sys

import pytest
from omegaconf import OmegaConf
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import run_search_recovery_triplets as triplets
from test_night_target4 import fake_runtime,FakeTester
from net_complexity.training.one_shot_pruning_config import compose_config,validate_config


def checker(job,cell):return {"validation":{"accuracy":.94}}


def test_exact_grid_shuffled_order_and_plan(tmp_path):
    m=triplets.load_config()
    canonical=[(a,s,h) for a in (.0006,.001) for s in (.000125,.00025) for h in (.0031,.0032)]
    random.Random(20261210).shuffle(canonical)
    assert [(r["lambda_init"],r["soft_drop"],r["hard_drop"]) for r in m["candidates"]]==canonical
    plan=triplets.main(["--dry-run","--hours","10","--output",str(tmp_path/"absent")])
    assert plan["max_searches"]==8 and plan["recoveries_per_accepted_search"]==3
    assert plan["recovery_seeds"]==[42,43,44] and plan["epochs_per_model"]==150
    assert not list(tmp_path.iterdir())


def test_only_approved_method_parameters_change(tmp_path):
    m=triplets.load_config()
    baseline=compose_config("experiment/pruning_v3/stochastic_st_inherited",dense_source=tmp_path/"reference")
    for row in m["candidates"]:
        cfg=triplets.night.configured(m,row,tmp_path/"reference")
        expected=deepcopy(baseline)
        expected.model.lambda_coef=expected.training_arguments.adaptive_lambda.alpha_init=row["lambda_init"]
        expected.training_arguments.adaptive_lambda.soft_drop=row["soft_drop"]
        expected.training_arguments.adaptive_lambda.hard_drop=row["hard_drop"]
        OmegaConf.update(expected,"one_shot.night_size_window_sweep","night_triplets8_v1",force_add=True)
        assert OmegaConf.to_container(cfg,resolve=True)==OmegaConf.to_container(expected,resolve=True)
        assert validate_config(cfg)==150 and cfg.training_arguments.adaptive_lambda.log_step=="auto"
        assert cfg.training_arguments.adaptive_lambda.initial_search_warmup==10
        assert cfg.accuracy_guided.eligibility.min_keep_ratio==.08
        assert cfg.model.criterion.get("label_smoothing",0)==0
        assert cfg.model.backbone.resnet_block.beta==cfg.model.backbone.resnet_block.temperature==1
        assert cfg.model.backbone.resnet_block.train_gate_mode=="gumbel_hard"
        assert cfg.model.backbone.resnet_block.eval_gate_mode=="deterministic_hard"


def test_skip_then_all_three_recovery_tests_before_next_search(tmp_path):
    m=triplets.load_config();events=[];FakeTester.events=events
    train,review,_=fake_runtime([12000000,21000000]+[24000000]*6,events)
    def checked_train(cfg,path,**kwargs):
        if not kwargs.get("search_only"):
            assert kwargs["recovery_training_seed"] in (42,43,44)
            assert kwargs["reuse_search_from"]==tmp_path/"out"/m["candidates"][1]["id"]/"internal/search"
        train(cfg,path,**kwargs)
    result=triplets.execute(m,tmp_path/"out",tmp_path/"reference",hours=0,
        trainer=checked_train,reviewer=review,tester_class=FakeTester,checker=checker)
    first,second,third=[r["id"] for r in m["candidates"][:3]]
    expected=[("search",first),("search",second)]
    for seed in (42,43,44):expected.extend([("recovery",f"{second}_seed{seed}"),("test",f"{second}_seed{seed}")])
    expected.append(("search",third))
    assert events[:9]==expected
    assert result["status"]=="grid_completed" and result["completed_triplets"]==[second]
    assert result["attributed_training_epochs"]==750
    assert result["candidates"][1]["mean_test_accuracy"]==.1  # Poor scores do not reject a candidate.
    assert (tmp_path/"out"/first/"internal/search/selected_checkpoint.pt").is_file()


def test_time_budget_defers_entire_next_triplet_and_resume_reuses_sources(tmp_path):
    m=triplets.load_config();events=[];FakeTester.events=events;now=[0]
    train,review,_=fake_runtime([21000000,22000000]+[12000000]*6,events)
    def timed(cfg,path,**kwargs):
        train(cfg,path,**kwargs);now[0]+=60 if kwargs.get("search_only") else 90
    kwargs=dict(trainer=timed,reviewer=review,tester_class=FakeTester,checker=checker,
                clock=lambda:now[0],search_reserve=60,recovery_reserve=90)
    result=triplets.execute(m,tmp_path/"out",tmp_path/"reference",hours=400/3600,**kwargs)
    first,second=[r["id"] for r in m["candidates"][:2]]
    assert result["status"]=="time_budget_reached" and result["completed_triplets"]==[first]
    assert result["searches_completed"]==2 and result["attributed_training_epochs"]==390
    assert result["deferred_stage"]["phase"]=="recovery_triplet"
    assert not any(e[0]=="recovery" and e[1].startswith(second) for e in events)
    assert (tmp_path/"out"/second/"internal/search/selected_checkpoint.pt").is_file()
    events.clear()
    resumed=triplets.execute(m,tmp_path/"out",tmp_path/"reference",hours=0,**kwargs)
    assert resumed["status"]=="grid_completed" and resumed["completed_triplets"]==[first,second]
    assert ("search",first) not in events and ("search",second) not in events
    assert sum(e[0]=="reuse_test" for e in events)==3
    assert sum(e[0]=="recovery" for e in events)==3


def test_started_triplet_finishes_even_if_runtime_exceeds_estimate(tmp_path):
    m=triplets.load_config();events=[];FakeTester.events=events;now=[0]
    train,review,_=fake_runtime([21000000]*8,events)
    def slow(cfg,path,**kwargs):
        train(cfg,path,**kwargs);now[0]+=20 if kwargs.get("search_only") else 100
    result=triplets.execute(m,tmp_path/"out",tmp_path/"reference",hours=100/3600,clock=lambda:now[0],
        search_reserve=10,recovery_reserve=10,trainer=slow,reviewer=review,tester_class=FakeTester,checker=checker)
    assert result["status"]=="time_budget_reached" and len(result["completed_triplets"])==1
    assert sum(e[0]=="recovery" for e in events)==sum(e[0]=="test" for e in events)==3
    assert result["searches_completed"]==1


def test_all_eight_miss_runs_no_recoveries(tmp_path):
    m=triplets.load_config();events=[];FakeTester.events=events
    train,review,_=fake_runtime([12000000]*8,events)
    result=triplets.execute(m,tmp_path/"out",tmp_path/"reference",hours=0,trainer=train,reviewer=review,
                           tester_class=FakeTester,checker=checker)
    assert result["status"]=="grid_completed" and result["completed_triplets"]==[]
    assert len(events)==8 and result["attributed_training_epochs"]==480


def test_failed_test_stops_before_next_seed_and_next_search(tmp_path):
    class BadTest(FakeTester):
        def finish(self):return {"status":"incomplete","runs":[]}
    m=triplets.load_config();events=[];BadTest.events=events
    train,review,_=fake_runtime([21000000]*8,events)
    with pytest.raises(ValueError,match="Official test incomplete"):
        triplets.execute(m,tmp_path/"out",tmp_path/"reference",hours=0,trainer=train,reviewer=review,
                         tester_class=BadTest,checker=checker)
    first=m["candidates"][0]["id"]
    assert events==[("search",first),("recovery",f"{first}_seed42"),("test",f"{first}_seed42")]


def test_cuda_guard_rejects_local_fit(tmp_path,monkeypatch):
    import torch
    monkeypatch.setattr(torch.cuda,"is_available",lambda:False)
    with pytest.raises(ValueError,match="CUDA required"):triplets.main(["--shared-root",str(tmp_path)])
    assert not list(tmp_path.iterdir())


def test_fresh_invocation_gets_new_relative_time_window(tmp_path):
    m=triplets.load_config();events=[];FakeTester.events=events;now=[0]
    train,review,_=fake_runtime([21000000]+[12000000]*7,events)
    kwargs=dict(trainer=train,reviewer=review,tester_class=FakeTester,checker=checker,
                clock=lambda:now[0],search_reserve=60,recovery_reserve=90)
    result=triplets.execute(m,tmp_path/"out",tmp_path/"reference",hours=50/3600,**kwargs)
    assert result["status"]=="time_budget_reached" and events==[]
    now[0]=1000000
    resumed=triplets.execute(m,tmp_path/"out",tmp_path/"reference",hours=1000/3600,**kwargs)
    assert resumed["status"]=="grid_completed" and len(resumed["completed_triplets"])==1
    assert sum(e[0]=="recovery" for e in events)==3


def test_both_window_boundaries_get_three_recoveries(tmp_path):
    m=triplets.load_config();events=[];FakeTester.events=events
    train,review,_=fake_runtime([17500000,23000000]+[12000000]*6,events)
    result=triplets.execute(m,tmp_path/"out",tmp_path/"reference",hours=0,trainer=train,reviewer=review,
                           tester_class=FakeTester,checker=checker)
    assert len(result["completed_triplets"])==2 and sum(e[0]=="recovery" for e in events)==6


def test_partial_later_recovery_blocks_before_any_fresh_search(tmp_path):
    m=triplets.load_config();events=[];FakeTester.events=events
    train,review,_=fake_runtime([21000000]*8,events)
    row=m["candidates"][-1];out=tmp_path/"out"
    train(None,out/row["id"]/"internal/search",search_only=True)
    triplets.recovery_jobs(row,m,out)[-1]["output"].mkdir(parents=True)
    events.clear()
    def partial(*args):raise ValueError("Partial recovery retained")
    with pytest.raises(ValueError,match="Partial recovery retained"):
        triplets.execute(m,out,tmp_path/"reference",hours=0,trainer=train,reviewer=review,
                         tester_class=FakeTester,checker=partial)
    assert events==[]

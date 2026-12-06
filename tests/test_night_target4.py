"""Night queue acceptance/count/budget semantics; no real data or model training."""
from pathlib import Path
import sys
import random

import pytest
import torch
from torch import nn
from net_complexity.models.feature_selection import ClassificationFeatureSelectionWrapper,GumbelLayer

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import run_stochastic_st_night_target4 as night


def test_window_inclusive_and_plan_budget(tmp_path):
    m=night.load_manifest()
    assert night.in_window(17500000,m) and night.in_window(23000000,m)
    assert not night.in_window(17499999,m) and not night.in_window(23000001,m)
    plan=night.main(["--dry-run","--output",str(tmp_path/"absent")])
    assert plan["maximum_training_epochs"]==1080 and plan["max_searches"]==12
    assert plan["target_full_models"]==4 and not (tmp_path/"absent").exists()


class FakeTester:
    events=[]
    def __init__(self,output,ids,device,branches):self.id=ids[0]
    def callback(self,cfg):return lambda *a:self.events.append(("test",self.id))
    def existing(self,path):self.events.append(("reuse_test",self.id))
    def finish(self):return {"status":"completed","runs":[{"test":{"accuracy":.1}}]}


def fake_runtime(parameters,events):
    def trainer(cfg,path,**kwargs):
        identifier=path.parent.parent.name
        if kwargs.get("search_only"):
            events.append(("search",identifier));path.mkdir(parents=True)
            for name in night.queue.SOURCE_FILES:
                target=path/name;target.parent.mkdir(parents=True,exist_ok=True)
                target.write_bytes(b'fake retained checkpoint')
        else:
            events.append(("recovery",identifier));path.mkdir(parents=True)
            kwargs["frozen_deployment_callback"](None,None,None)
    def review(path,cfg,m,row,**kwargs):
        index=next(i for i, candidate in enumerate(m["candidates"]) if candidate["id"]==row["id"])
        return {"physical_parameters":parameters[index],"validation_accuracy":.91,
                "selected_epoch":32,"fallback_used":False}
    def check(*a):return {"validation":{"accuracy":.94}}
    return trainer,review,check


def test_skips_bad_sizes_stops_at_four_and_never_uses_test_quality(tmp_path):
    m=night.load_manifest();events=[];FakeTester.events=events
    train,review,check=fake_runtime([12000000,21000000,24000000,18000000,22000000,17500000]+[20000000]*6,events)
    result=night.execute(m,tmp_path/"out",tmp_path/"reference",trainer=train,reviewer=review,
                         tester_class=FakeTester,check_recovery=check)
    assert result["status"]=="target_completed" and len(result["completed_models"])==4
    assert result["searches_completed"]==6 and sum(e[0]=="recovery" for e in events)==4
    assert sum(e[0]=="test" for e in events)==4
    assert result["candidates"][0]["status"]==result["candidates"][2]["status"]=="skipped_parameter_window"
    assert (tmp_path/"out"/m["candidates"][0]["id"]/"internal/search/selected_checkpoint.pt").is_file()
    assert not (tmp_path/"out"/m["candidates"][6]["id"]).exists()
    assert result["candidates"][1]["test_accuracy"]==.1  # Poor test is NOT a rejection criterion.
    events.clear()
    again=night.execute(m,tmp_path/"out",tmp_path/"reference",trainer=train,reviewer=review,
                       tester_class=FakeTester,check_recovery=check)
    assert again["status"]=="target_completed" and all(e[0]=="reuse_test" for e in events)


def test_exhausts_twelve_without_recovery_when_all_sizes_miss(tmp_path):
    m=night.load_manifest();events=[];FakeTester.events=events
    train,review,check=fake_runtime([12000000]*12,events)
    result=night.execute(m,tmp_path/"out",tmp_path/"reference",trainer=train,reviewer=review,
                         tester_class=FakeTester,check_recovery=check)
    assert result["status"]=="exhausted_candidates" and result["completed_models"]==[]
    assert len(events)==12 and all(e[0]=="search" for e in events)
    assert result["training_epochs_attributed"]==720


@pytest.mark.parametrize("mode,probability", [("paper_resnet50_p95",.95),
                                                   ("paper_resnet50_p88",.88),
                                                   ("paper_resnet50_p73",.73)])
def test_initialization_changes_only_gate_bias_preserving_jitter_weights_and_rng(mode,probability):
    def model(mode):
        torch.manual_seed(42)
        backbone=nn.Sequential(nn.Linear(4,4),GumbelLayer(1024),nn.BatchNorm1d(4))
        return ClassificationFeatureSelectionWrapper(backbone,lambda_coef=.001,gumbel_init_mode=mode)
    original=model("paper_resnet50");rng=torch.get_rng_state().clone()
    weaker=model(mode)
    assert torch.equal(rng,torch.get_rng_state())
    for key,value in original.state_dict().items():
        if not key.endswith("logits"):assert torch.equal(value,weaker.state_dict()[key]),key
    old=original.backbone[1].logits.detach();new=weaker.backbone[1].logits.detach()
    assert torch.equal(old[:,0],new[:,0])
    assert new.softmax(-1)[:,1].mean().item()==pytest.approx(probability,abs=.001)
    assert torch.all(new.softmax(-1)[:,1]>.5)
    dense={k:v for k,v in original.state_dict().items() if not k.startswith("backbone.1.")}
    weaker.load_state_dict(dense,strict=False)
    assert torch.equal(weaker.backbone[1].logits,new)


def test_night_cuda_guard_blocks_local_fit(tmp_path,monkeypatch):
    monkeypatch.setattr(torch.cuda,"is_available",lambda:False)
    with pytest.raises(ValueError,match="CUDA required"):
        night.main(["--output",str(tmp_path/"absent")])
    assert not (tmp_path/"absent").exists()


def test_failed_test_stops_before_any_additional_training(tmp_path):
    class Incomplete(FakeTester):
        def finish(self):return {"status":"incomplete","runs":[]}
    m=night.load_manifest();events=[];Incomplete.events=events
    train,review,check=fake_runtime([20000000]*12,events)
    with pytest.raises(ValueError,match="test incomplete"):
        night.execute(m,tmp_path/"out",tmp_path/"reference",trainer=train,reviewer=review,
                      tester_class=Incomplete,check_recovery=check)
    first=m["candidates"][0]["id"]
    assert events==[("search",first),("recovery",first),("test",first)]


def test_saved_order_is_one_independent_shuffle_not_training_seed():
    m=night.load_manifest()
    canonical=sorted(m["candidates"],key=lambda row:row["id"])
    expected=list(canonical)
    random.Random(m["candidate_order_seed"]).shuffle(expected)
    assert m["candidates"]==expected and m["candidates"]!=canonical
    assert m["seed"]==42
    assert "_wide_" in m["output"]
    for row in m["candidates"]:
        cfg=night.configured(m,row,Path("/unused_reference"))
        assert cfg.model.gumbel_init_mode==row["gate_init"]
        assert cfg.model.backbone.resnet_block.temperature==1
        assert cfg.model.backbone.resnet_block.beta==1


@pytest.mark.parametrize("state_bytes,expected", [
    (b'{"status":"running","shared_search_ledger":{"search_epochs_consumed":17,"optimizer_updates":5999}}',
     "completed_search_epochs=17/60"),
    (b'{"status":"running","shared_search_ledger":{"search_epochs_consumed":0,"optimizer_updates":0}}',
     "completed_search_epochs=0/60"),
    (b'broken json',"saved state unreadable"),
])
def test_incomplete_search_is_reported_before_any_fit_and_preserved(tmp_path,state_bytes,expected):
    m=night.load_manifest();events=[]
    # A later candidate is incomplete: no earlier fresh candidate may start either.
    source=tmp_path/"out"/m["candidates"][2]["id"]/"internal/search"
    source.mkdir(parents=True)
    (source/"resolved_config.yaml").write_bytes(b'existing config')
    (source/"one_shot_state.json").write_bytes(state_bytes)
    (source/"epoch_checkpoint.pt").write_bytes(b'existing weights')
    before={str(p.relative_to(source)):p.read_bytes() for p in source.rglob("*") if p.is_file()}
    train,review,check=fake_runtime([20000000]*12,events)
    with pytest.raises(ValueError,match="Incomplete search retained") as error:
        night.execute(m,tmp_path/"out",tmp_path/"reference",trainer=train,reviewer=review,
                      tester_class=FakeTester,check_recovery=check)
    assert expected in str(error.value) and "selection.json" in str(error.value)
    assert "--output FRESH_DIRECTORY" in str(error.value)
    assert events==[]
    assert before=={str(p.relative_to(source)):p.read_bytes() for p in source.rglob("*") if p.is_file()}


def test_explicit_new_output_avoids_partial_search_without_removing_it(tmp_path):
    m=night.load_manifest();events=[];FakeTester.events=events
    old=tmp_path/"old_output"/m["candidates"][0]["id"]/"internal/search"
    old.mkdir(parents=True);(old/"one_shot_state.json").write_bytes(b'old incomplete state')
    train,review,check=fake_runtime([20000000]*12,events)
    result=night.execute(m,tmp_path/"new_output",tmp_path/"reference",trainer=train,reviewer=review,
                         tester_class=FakeTester,check_recovery=check)
    assert result["status"]=="target_completed"
    assert sum(e[0]=="search" for e in events)==4
    assert (old/"one_shot_state.json").read_bytes()==b'old incomplete state'

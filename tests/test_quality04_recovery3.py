"""Fixed-source recovery repetitions, CPU configs/mocks only."""
from copy import deepcopy
from pathlib import Path
import sys

import pytest
from omegaconf import OmegaConf
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import run_quality04_recovery3 as repeat
from test_night_target4 import FakeTester


def cell_fixture(tmp_path):
    m=repeat.load_config();study=repeat.night.load_manifest(ROOT/m["source_study"])
    row={**next(r for r in study["candidates"] if r["id"]=="quality_04"),**m["source_pins"]}
    cfg=repeat.night.configured(study,row,tmp_path/"reference")
    return {"source":tmp_path/"original_search","config":cfg,"study":study,"row":row,
            "review":{"physical_parameters":21847263,"selected_epoch":37,"mask_hash":"same_mask",
                      "files":{"selected_checkpoint.pt":"46e1bd4252b7ff08"+"0"*48}}}


def test_exact_three_seeds_budget_and_no_search_plan(tmp_path):
    plan=repeat.main(["--dry-run","--shared-root",str(tmp_path)])
    assert plan["recovery_seeds"]==[43,44,45] and plan["new_search_epochs"]==0
    assert plan["new_training_epochs"]==270 and plan["recoveries"]==3
    assert plan["epochs_per_model_including_reused_search"]==150 and plan["test_after_each_recovery"]
    assert not list(tmp_path.iterdir())


def test_missing_source_blocks_before_any_recovery(tmp_path):
    with pytest.raises(ValueError,match="No search is restarted") as error:
        repeat.prepare_source(repeat.load_config(),tmp_path)
    assert "selected_checkpoint.pt" in str(error.value)


def test_all_three_recoveries_share_source_and_test_immediately(tmp_path,monkeypatch):
    m=repeat.load_config();cell=cell_fixture(tmp_path);events=[];FakeTester.events=events
    monkeypatch.setattr(repeat.queue,"review_source",lambda *a,**k:cell["review"])
    def train(cfg,path,**kwargs):
        assert kwargs["reuse_search_from"]==cell["source"] and "search_only" not in kwargs
        assert kwargs["recovery_training_seed"] in (43,44,45)
        assert kwargs["bounded_checkpoints"] and not kwargs["keep_epoch_checkpoints"]
        assert cfg.seed==42 and cfg.dataloaders.seed==42
        events.append(("recovery",kwargs["recovery_training_seed"]))
        path.mkdir(parents=True)
        kwargs["frozen_deployment_callback"](None,None,None)
    def check(job,cell):return {"validation":{"accuracy":.94}}
    out=tmp_path/"out"
    result=repeat.execute(m,tmp_path,out,cell,trainer=train,tester_class=FakeTester,checker=check)
    assert result["status"]=="completed"
    assert events==[("recovery",43),("test","quality_04_seed43"),("recovery",44),
                    ("test","quality_04_seed44"),("recovery",45),("test","quality_04_seed45")]
    assert all(r["test_accuracy"]==.1 for r in result["runs"])
    assert result["new_seeds_summary"]["count"]==3 and not result["new_seeds_summary"]["includes_original_seed42"]
    events.clear()
    again=repeat.execute(m,tmp_path,out,cell,trainer=train,tester_class=FakeTester,checker=check)
    assert again["status"]=="completed"
    assert events==[("reuse_test","quality_04_seed43"),("reuse_test","quality_04_seed44"),("reuse_test","quality_04_seed45")]


def test_wrong_seed_in_completed_recovery_is_rejected(monkeypatch,tmp_path):
    monkeypatch.setattr(repeat.queue,"check_completed",lambda *a:{"training_seed":44,"initialization":"selected_surviving_state"})
    with pytest.raises(ValueError,match="seed differs"):
        repeat.validate_completed({"seed":43,"output":tmp_path},cell_fixture(tmp_path))


def test_source_recipe_and_log_pins_are_used_before_training(tmp_path,monkeypatch):
    m=repeat.load_config();cell=cell_fixture(tmp_path);source=tmp_path/m["source"]
    source.mkdir(parents=True)
    for name in repeat.queue.SOURCE_FILES:
        p=source/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('{}')
    OmegaConf.save(cell["config"],source/"resolved_config.yaml",resolve=True)
    monkeypatch.setattr(repeat.queue,"validate_inputs",lambda cfg:{"sha256":cell["study"]["reference_sha256"],
                        "initializer_model_state_hash":cell["study"]["initializer_model_state_hash"]})
    def review(path,cfg,study,row,**kwargs):
        assert row["expected_parameters"]==21847263 and row["expected_remaining_channels"]==7275
        assert row["selected_epoch"]==37 and row["selected_checkpoint_sha256_prefix"]=="46e1bd4252b7ff08"
        assert row["expected_validation_accuracy"]==.9166 and not row["expected_fallback"]
        return cell["review"]
    monkeypatch.setattr(repeat.queue,"review_source",review)
    result=repeat.prepare_source(m,tmp_path)
    assert result["source"]==source and result["review"]==cell["review"]


def test_failed_official_test_stops_before_second_recovery(tmp_path,monkeypatch):
    class Incomplete(FakeTester):
        def finish(self):return {"status":"incomplete","runs":[]}
    m=repeat.load_config();cell=cell_fixture(tmp_path);events=[];Incomplete.events=events
    monkeypatch.setattr(repeat.queue,"review_source",lambda *a,**k:cell["review"])
    def train(cfg,path,**kwargs):
        events.append(("recovery",kwargs["recovery_training_seed"]));path.mkdir(parents=True)
        kwargs["frozen_deployment_callback"](None,None,None)
    with pytest.raises(ValueError,match="Official test incomplete"):
        repeat.execute(m,tmp_path,tmp_path/"out",cell,trainer=train,tester_class=Incomplete,
                       checker=lambda *a:{"validation":{"accuracy":.94}})
    assert events==[("recovery",43),("test","quality_04_seed43")]


def test_test_only_mode_never_starts_an_untrained_recovery(tmp_path,monkeypatch):
    m=repeat.load_config();cell=cell_fixture(tmp_path);events=[];FakeTester.events=events
    monkeypatch.setattr(repeat.queue,"review_source",lambda *a,**k:cell["review"])
    result=repeat.execute(m,tmp_path,tmp_path/"out",cell,stage="test",
                         trainer=lambda *a,**k:pytest.fail("test-only attempted training"),
                         tester_class=FakeTester,checker=lambda *a:{})
    assert result["status"]=="test_only_incomplete" and events==[]


def test_cuda_guard_rejects_local_fit(tmp_path,monkeypatch):
    import torch
    monkeypatch.setattr(torch.cuda,"is_available",lambda:False)
    with pytest.raises(ValueError,match="CUDA required"):repeat.main(["--shared-root",str(tmp_path)])
    assert not list(tmp_path.iterdir())


def test_partial_later_recovery_blocks_before_any_new_fit(tmp_path,monkeypatch):
    m=repeat.load_config();cell=cell_fixture(tmp_path);out=tmp_path/"out"
    repeat.jobs(m,out)[-1]["output"].mkdir(parents=True)
    def partial(job,cell):raise ValueError("Partial recovery retained")
    with pytest.raises(ValueError,match="Partial recovery retained"):
        repeat.execute(m,tmp_path,out,cell,trainer=lambda *a,**k:pytest.fail("new fit before partial check"),
                       tester_class=FakeTester,checker=partial)

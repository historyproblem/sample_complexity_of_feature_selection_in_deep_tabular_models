"""Frozen inference and workflow order; no real models/datasets/GPU fitting."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import evaluate_completed_mobilenet as evaluate
import run_stochastic_st_weaker_lambda2 as launch


def test_frozen_inference_has_no_updates_and_counts_all_examples():
    class Tiny(nn.Module):
        def __init__(self):
            super().__init__();self.bn=nn.BatchNorm1d(3);self.head=nn.Linear(3,200)
        def forward(self,x,y): return SimpleNamespace(logits=self.head(self.bn(x)))
    model=Tiny();before=evaluate.state_hash(model)
    loader=DataLoader(TensorDataset(torch.randn(5,3),torch.tensor([0,1,2,3,4])),batch_size=2)
    result,predictions=evaluate.evaluate_frozen(model,loader,"cpu",expected_examples=5)
    assert result["example_count"]==5 and len(predictions)==5
    assert result["accuracy"]==result["correct_count"]/5
    assert evaluate.state_hash(model)==before and not model.training
    assert all(p.grad is None for p in model.parameters())


def test_only_completed_first_recovery_is_required_and_checkpoint_hash_is_checked(tmp_path):
    cohort=tmp_path/"cohort";stage=cohort/"recoveries/run01"
    checkpoint=stage/"final/stamp/checkpoints/best.pt";checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b'fake checkpoint bytes; never deserialized in this metadata check')
    config=checkpoint.parent.parent/"config_resolved.yaml";config.write_text('{}')
    (cohort/"cohort_manifest.json").write_text(json.dumps({"fingerprint":"same"}))
    relative=checkpoint.relative_to(stage).as_posix()
    record={"status":"completed","fingerprint":"same","result":{"physical_parameters":2471657},
            "artifacts":{relative:evaluate.file_hash(checkpoint)}}
    (stage/"cohort_stage.json").write_text(json.dumps(record))
    spec={"cohort":"cohort","run_id":"run01","expected_parameters":2471657}
    found,_,_=evaluate.completed_checkpoint(tmp_path,spec)
    assert found==checkpoint  # Other seven models need not exist or be completed.
    checkpoint.write_bytes(b'changed')
    with pytest.raises(ValueError,match="bytes changed"):evaluate.completed_checkpoint(tmp_path,spec)


def test_mobile_test_precedes_resnet_and_test_only_skips_all_training(tmp_path,monkeypatch):
    monkeypatch.chdir(ROOT)
    events=[]
    monkeypatch.setattr(launch,"mobile_test_step",lambda *a,**k:events.append("mobile_test"))
    monkeypatch.setattr(launch.launcher,"main",lambda *a,**k:events.append("resnet"))
    launch.main(["--shared-root",str(tmp_path),"--stage","run"])
    assert events==["mobile_test","resnet"]
    events.clear()
    launch.main(["--shared-root",str(tmp_path),"--mobile-test-only"])
    assert events==["mobile_test"]


def test_dry_run_counts_mobile_inference_as_zero_training_epochs(tmp_path):
    plan=launch.main(["--dry-run","--shared-root",str(tmp_path)])
    assert plan["new_training_epochs"]==300
    assert plan["completed_mobile_test"]["training_epochs"]==0
    assert plan["completed_mobile_test"]["selection"]=="all_completed"
    assert not list(tmp_path.iterdir())


def test_cuda_guard_prevents_local_mobile_inference(tmp_path,monkeypatch):
    monkeypatch.setattr(torch.cuda,"is_available",lambda:False)
    with pytest.raises(ValueError,match="CUDA required"):
        launch.mobile_test_step(tmp_path)
    assert not list(tmp_path.iterdir())


def test_all_three_completed_models_are_tested_and_unfinished_model_is_skipped(tmp_path,monkeypatch):
    import yaml
    cohort=tmp_path/"cohort"
    cohort.mkdir()
    ids=["run01","run02","run03","run04"]
    (cohort/"cohort_manifest.json").write_text(json.dumps({"fingerprint":"same",
        "manifest":{"runs":[{"id":name} for name in ids]}}))
    checkpoints=[]
    for index,name in enumerate(ids):
        stage=cohort/"recoveries"/name;stage.mkdir(parents=True)
        record={"status":"running" if name=="run04" else "completed","fingerprint":"same"}
        if name!="run04":
            path=stage/"final/stamp/checkpoints/best.pt";path.parent.mkdir(parents=True)
            path.write_bytes(name.encode());checkpoints.append(path)
            (path.parent.parent/"config_resolved.yaml").write_text('{}')
            record.update(result={"physical_parameters":100+index},
                artifacts={path.relative_to(stage).as_posix():evaluate.file_hash(path)})
        (stage/"cohort_stage.json").write_text(json.dumps(record))
    spec={"protocol":"completed_mobilenet_tests_v2","selection":"all_completed",
          "cohort":"cohort","output":"test_results","runtime_commit":"unused","data":"unused"}
    spec_file=tmp_path/"spec.yaml";spec_file.write_text(yaml.safe_dump(spec))
    selected,skipped=evaluate.discover_completed(tmp_path,spec)
    assert [r["run_id"] for r in selected]==ids[:3]
    assert skipped==[{"run_id":"run04","status":"running"}]
    calls=[]
    def fake_evaluation(shared,runtime_root,job,**kwargs):
        calls.append(job["run_id"])
        return {"status":"completed","run_id":job["run_id"]}
    monkeypatch.setattr(evaluate,"evaluate_one",fake_evaluation)
    monkeypatch.setattr(torch.cuda,"is_available",lambda:True)
    report=evaluate.main(["--shared-root",str(tmp_path),"--runtime-root",str(tmp_path),"--spec",str(spec_file)])
    assert report["models"]==3 and calls==ids[:3] and not report["training_performed"]
    checkpoints[1].write_bytes(b'changed source')
    calls.clear()
    with pytest.raises(ValueError,match="bytes changed"):
        evaluate.main(["--shared-root",str(tmp_path),"--runtime-root",str(tmp_path),"--spec",str(spec_file)])
    assert not calls  # All completed sources checked before the first inference.

"""Preflight control checks only; no real models/data/CUDA are executed locally."""
import json
from pathlib import Path
import sys

import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import preflight_restored_server as preflight


def test_success_marker_requires_every_check_and_report_is_saved(tmp_path,capsys):
    seen=[]
    def first(ctx):seen.append("first");return {"files":"present"}
    def second(ctx):seen.append("second");return {"cuda":"mock_only"}
    result=preflight.run({"output":tmp_path},checks=[first,second])
    assert result["status"]=="passed" and seen==["first","second"]
    assert json.loads((tmp_path/"preflight_report.json").read_text())==result
    assert "PREFLIGHT_OK" in capsys.readouterr().out
    assert not result["training_started"] and not result["official_test_inference_performed"]


def test_failure_prevents_later_checks_and_never_emits_success(tmp_path,capsys):
    seen=[]
    def missing_file(ctx):raise FileNotFoundError("required checkpoint")
    def forbidden(ctx):seen.append("should not execute")
    with pytest.raises(FileNotFoundError):preflight.run({"output":tmp_path},checks=[missing_file,forbidden])
    result=json.loads((tmp_path/"preflight_report.json").read_text())
    assert result["status"]=="failed" and result["failed_check"]=="missing_file" and seen==[]
    output=capsys.readouterr().out
    assert "PREFLIGHT_FAILED" in output and "PREFLIGHT_OK" not in output


def test_dependency_metadata_and_import_errors_are_fatal(monkeypatch):
    versions={"torch":"2.6.0+cu126","torchvision":"0.21.0+cu126","torch-pruning":"1.6.1",
              "numpy":"mock","pandas":"mock","mlflow":"mock"}
    commands=[];imports=[]
    monkeypatch.setattr(preflight.subprocess,"run",lambda cmd,check:commands.append(cmd))
    monkeypatch.setattr(preflight.metadata,"version",lambda name:versions[name])
    monkeypatch.setattr(preflight.importlib,"import_module",lambda name:imports.append(name))
    result=preflight.check_dependencies({})
    assert commands==[[sys.executable,"-m","pip","check"]]
    assert "stochastic_pruning_test" in imports and "net_complexity.training.one_shot_pruning" in imports
    assert result["versions"]["torch-pruning"]=="1.6.1"
    versions["torchvision"]="0.21.0+cpu"
    with pytest.raises(ValueError,match="requirements.txt"):preflight.check_dependencies({})
    def broken(name):raise ImportError("missing transitive dependency")
    monkeypatch.setattr(preflight.importlib,"import_module",broken)
    with pytest.raises(ImportError):preflight.check_dependencies({})


def test_missing_cuda_fails_without_local_model_execution(monkeypatch):
    import torch
    monkeypatch.setattr(torch.cuda,"is_available",lambda:False)
    with pytest.raises(RuntimeError,match="never falls back"):preflight.check_cuda({})


def test_all_eight_inputs_preflighted_with_shared_reference(tmp_path,monkeypatch):
    import run_stochastic_st_night_target4 as night
    config=night.QUALITY8_CONFIG;m=night.load_manifest(config);seen=[]
    monkeypatch.setattr(night.fresh,"matching_reference",lambda *args:False)
    def prepare(study,args):
        assert args.reference_archive==tmp_path/"archive.tar.gz"
        args.dense_source=tmp_path/"verified_reference"
    monkeypatch.setattr(night.fresh,"prepare_reference",prepare)
    def validate(cfg):
        seen.append((cfg.model.lambda_coef,cfg.training_arguments.adaptive_lambda.soft_drop,
                     cfg.training_arguments.adaptive_lambda.hard_drop))
        return {"sha256":m["reference_sha256"],"initializer_model_state_hash":m["initializer_model_state_hash"]}
    monkeypatch.setattr(night.queue,"validate_inputs",validate)
    ctx={"config":config,"shared":tmp_path,"output":tmp_path/"out","archive":tmp_path/"archive.tar.gz"}
    result=preflight.check_resnet_inputs(ctx)
    assert result["configurations_verified"]==8 and len(seen)==8 and len(set(seen))==8
    assert ctx["cfg"].model.gumbel_init_mode=="paper_resnet50"


def test_probes_use_synthetic_evaluation_without_optimizer_updates():
    import ast
    tree=ast.parse((ROOT/"scripts/preflight_restored_server.py").read_text())
    calls=[node for node in ast.walk(tree) if isinstance(node,ast.Call)]
    assert not any(isinstance(c.func,ast.Attribute) and c.func.attr=="step" for c in calls)
    evaluations=[c for c in calls if isinstance(c.func,ast.Attribute) and c.func.attr=="evaluate_fixed"]
    assert len(evaluations)==1
    assert any(k.arg=="expected_examples" and isinstance(k.value,ast.Constant) and k.value.value==2
               for k in evaluations[0].keywords)


@pytest.mark.parametrize("preflight_exit",[0,23])
def test_documented_shell_starts_training_only_after_preflight_success(tmp_path,preflight_exit):
    import os
    import subprocess
    doc=(ROOT/"docs/pruning_stochastic_large_quality8.md").read_text()
    command=doc.rsplit('```sh\n',1)[1].split('```')[0]
    tools=tmp_path/"fakebin";tools.mkdir()
    for name in ("git","tail"):
        p=tools/name;p.write_text('#!/bin/sh\nexit 0\n');p.chmod(0o755)
    python=tmp_path/".venv/bin/python";python.parent.mkdir(parents=True)
    python.write_text('#!/bin/sh\nprintf "%s\\n" "$*" >> calls.txt\n'
        'case "$*" in\n'
        f'  *preflight_restored_server.py*) exit {preflight_exit};;\n'
        'esac\nexit 0\n')
    python.chmod(0o755)
    env=dict(os.environ);env["PATH"]=str(tools)+os.pathsep+env["PATH"]
    result=subprocess.run(["bash","-c",command],cwd=tmp_path,env=env,capture_output=True,text=True,timeout=10)
    if not preflight_exit:
        import time
        for _ in range(100):
            if "run_stochastic_st_night_target4.py" in (tmp_path/"calls.txt").read_text():break
            time.sleep(.01)
    calls=(tmp_path/"calls.txt").read_text().splitlines()
    assert result.returncode==preflight_exit
    preflight_index=next(i for i,s in enumerate(calls) if "preflight_restored_server.py" in s)
    assert any("pip install -r" in c for c in calls[:preflight_index])
    training=[i for i,s in enumerate(calls) if "run_stochastic_st_night_target4.py" in s]
    if preflight_exit:assert not training
    else:assert len(training)==1 and training[0]>preflight_index

"""Queue budget/order/source invariants; no real datasets or GPU training."""
from pathlib import Path
import json
import signal
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_resnet_recovery4_then_mobilenet8 as queue


def test_exact_sources_seeds_and_budget(tmp_path):
    plan = queue.main(["--dry-run", "--output", str(tmp_path / "absent")])
    assert plan["resnet_new_searches"] == 0 and plan["resnet_recoveries"] == 4
    assert plan["total_new_training_epochs"] == 720
    assert [j["source"]["id"] for j in plan["resnet_jobs"]] == ["hard032pp"]*2 + ["hard036pp"]*2
    assert [j["seed"] for j in plan["resnet_jobs"]] == [42,43,42,43]
    assert [m["warmup_epochs"] for m in plan["mobilenet"]] == [5,5,5,10,10,15,15,0]
    assert plan["mobilenet"][-1]["auto_log_step_epoch_fraction"] == 1/30
    assert not (tmp_path / "absent").exists()


def test_resnet_worker_only_recovers_and_tests_each_job(tmp_path, monkeypatch):
    import net_complexity.training.one_shot_pruning as runtime
    import stochastic_pruning_test as tests
    config = queue.load_config(queue.DEFAULT)
    cells = {row["id"]: {"config": {}, "source": tmp_path/row["id"], "review": {}}
             for row in config["resnet"]["sources"]}
    events = []

    class Tester:
        def __init__(self, output, ids, device, branches):
            assert len(ids)==4 and branches == ("inherited",)
        def callback(self, config):
            return lambda *a: events.append("test")
        def finish(self): return {"status": "completed"}

    def recover(config, output, **kwargs):
        assert kwargs["reuse_search_from"] in [c["source"] for c in cells.values()]
        assert kwargs["bounded_checkpoints"] and not kwargs["keep_epoch_checkpoints"]
        events.append(kwargs["recovery_training_seed"])
        kwargs["frozen_deployment_callback"](None,None,None)

    monkeypatch.setattr(tests, "DeploymentTests", Tester)
    monkeypatch.setattr(runtime, "run_one_shot_pruning", recover)
    monkeypatch.setattr(queue, "validate_completed", lambda *a: None)
    queue.run_resnet(config, tmp_path, tmp_path/"out", cells)
    assert events == [42,"test",43,"test",42,"test",43,"test"]


@pytest.mark.parametrize("fail_resnet", [False, True])
def test_mobile_preflight_before_resnet_and_no_mobile_training_on_resnet_failure(tmp_path, monkeypatch, fail_resnet):
    config = queue.load_config(queue.DEFAULT)
    output = tmp_path/"out"; runtime = tmp_path/"runtime";runtime.mkdir()
    mobile = tmp_path/"mobile"
    monkeypatch.setattr(queue,"ROOT",runtime)
    monkeypatch.setattr(torch.cuda,"is_available",lambda:True)
    monkeypatch.setattr(queue,"source_cells",lambda *a: {})
    monkeypatch.setattr(queue,"receipt",lambda *a:None)
    events=[]
    def prepare(*a):
        events.append("mobile_preflight")
        (output/"mobilenet").mkdir(parents=True,exist_ok=True)
        return mobile
    monkeypatch.setattr(queue,"prepare_mobile",prepare)
    def run(command,**kwargs):
        if "--stage" in command:
            events.append("resnet_worker")
            if fail_resnet:raise subprocess.CalledProcessError(1,command)
        else:
            events.append("mobile_train")
            queue.resnet.write_json(output/"mobilenet/comparison.json",{"status":"completed"})
    monkeypatch.setattr(queue,"run_child",run)
    args=SimpleNamespace(stage="run",config=queue.DEFAULT)
    if fail_resnet:
        with pytest.raises(subprocess.CalledProcessError):queue.execute_queue(args,config,tmp_path,output)
        assert events==["mobile_preflight","resnet_worker"]
    else:
        result=queue.execute_queue(args,config,tmp_path,output)
        assert result["status"]=="completed"
        assert events==["mobile_preflight","resnet_worker","mobile_train"]


def test_cuda_guard_never_launches_local_training(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda,"is_available",lambda:False)
    monkeypatch.setattr(queue,"execute_queue",lambda *a:pytest.fail("local training reached"))
    with pytest.raises(ValueError,match="CUDA required"):
        queue.main(["--output",str(tmp_path/"absent")])
    assert not (tmp_path/"absent").exists()


def test_missing_second_source_blocks_before_any_recovery(tmp_path, monkeypatch):
    import net_complexity.training.one_shot_pruning as runtime
    config = queue.load_config(queue.DEFAULT)
    monkeypatch.setattr(queue.fresh,"matching_reference",lambda *a:True)
    monkeypatch.setattr(queue.fresh,"prepare_reference",lambda *a:None)
    monkeypatch.setattr(runtime,"run_one_shot_pruning",lambda *a,**k:pytest.fail("fit started"))
    seen=[]
    def review(source, cfg, study, row, **kwargs):
        seen.append(row["id"])
        if row["id"]=="hard036pp":raise FileNotFoundError("second selected checkpoint missing")
        return {"physical_parameters":21923823}
    monkeypatch.setattr(queue.resnet,"review_source",review)
    with pytest.raises(FileNotFoundError,match="second selected"):
        queue.source_cells(config,tmp_path,tmp_path/"out",require_cuda=False)
    assert seen==["hard032pp","hard036pp"]


def test_cancellation_reaches_active_child_and_stops_queue(tmp_path, monkeypatch):
    sent=[]
    before=signal.getsignal(signal.SIGTERM)
    class Child:
        def send_signal(self, sig): sent.append(sig)
        def wait(self):
            # Invoke the installed handler directly: no real process is signalled.
            signal.getsignal(signal.SIGTERM)(signal.SIGTERM,None)
            return 0
    def popen(command,**kwargs):
        assert kwargs["env"]["OMP_NUM_THREADS"] == "8"
        return Child()
    monkeypatch.setattr(queue.subprocess,"Popen",popen)
    with pytest.raises(KeyboardInterrupt,match="Queue stopped"):
        queue.run_child(["fake"],cwd=tmp_path)
    assert sent==[signal.SIGTERM] and signal.getsignal(signal.SIGTERM)==before

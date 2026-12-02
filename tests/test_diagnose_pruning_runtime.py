from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import diagnose_pruning_runtime as diag


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value)


def test_target_matches_training_argv_only():
    argv = [".venv/bin/python", "-u", "scripts/run_stochastic_st_inheritance4.py",
            "--config=configs/experiment/pruning_v3/" + diag.CONFIG, "--stage", "run"]
    assert diag.small4_argv(argv)
    assert not diag.small4_argv(argv + ["--dry-run"])
    assert not diag.small4_argv(argv + ["--stage=inspect"])
    assert not diag.small4_argv([argv[0], "-c", "anything"] + argv[2:])
    assert not diag.small4_argv(argv[:3] + ["--config", "another-experiment.yaml"])


def test_reports_current_process_without_disclosing_extra_fields(tmp_path, monkeypatch):
    proc = tmp_path / "100"
    argv = ["python3.10", "run_stochastic_st_inheritance4.py", "--config", diag.CONFIG, "--unused", "SECRET"]
    _write(proc / "cmdline", "\0".join(argv) + "\0")
    columns = ["S"] + ["0"] * 19
    columns[11], columns[12], columns[19] = "30", "11", "150"
    _write(proc / "stat", "100 (pid) name) " + " ".join(columns))
    _write(proc / "status", "Name:\ttrain\nCpus_allowed_list:\t0-3\nThreads:\t22\n")
    _write(proc / "environ", "OMP_NUM_THREADS=8\0TOKEN=SECRET\0OPENBLAS_NUM_THREADS=not-safe\0")
    _write(proc / "task" / "100" / "children", "101 102")
    for child, name in (("101", "pt_data_worker"), ("102", "helper")):
        _write(tmp_path / child / "comm", name)
        _write(tmp_path / child / "stat", child + " (worker) " + " ".join(columns))
    _write(proc / "fd" / "1",
           "[runtime] torch_cpu_threads=800; torch_interop_threads=300; dataloader_workers_requested=2\n"
           "[runtime] torch_cpu_threads=8; torch_interop_threads=3; dataloader_workers_requested=2; pid=100\n"
           "[loaders] pid=100 profile=hard_4pp phase=search train_workers=1 train_batch_size=128 "
           "train_pin_memory=True valid_workers=1 valid_batch_size=128 valid_pin_memory=True\n"
           "[runtime] torch_cpu_threads=4096; torch_interop_threads=1; dataloader_workers_requested=42; pid=2\n")
    saved = tmp_path / "saved.yaml"
    _write(saved, "dataloaders: {batch_size: 128, num_workers: 2}\napi_key: SECRET")
    monkeypatch.setattr(diag, "PROC", tmp_path)
    monkeypatch.setattr(diag, "python_probe", lambda: {"intra_op_threads": 6})
    monkeypatch.setattr(diag, "nvidia", lambda _, fields: [{"pid": "100", "gpu_uuid": "GPU-X"},
                                                          {"pid": "99", "gpu_uuid": "hidden"}])
    monkeypatch.setattr(diag, "gpu_snapshot", lambda: [])
    result = diag.collect(100, 0.001, saved)
    live = result["target_process"]
    assert live["status"] == "matching small4 launcher"
    assert live["os_thread_count"] == 22
    assert live["initial_thread_environment"]["OMP_NUM_THREADS"] == "8"
    logs = live["pid_matched_startup_and_latest_sampled_loader_log"]
    assert logs["runtime"]["torch_cpu_threads"] == 8
    assert logs["loaders"]["train_pin_memory"] is True
    assert (live["observed_pt_data_worker_child_counts"], live["cpu_percent_one_core_100"]) == ([1, 1], 0)
    assert result["diagnostic_python_process"]["intra_op_threads"] == 6
    assert result["saved_search_loader_request"]["num_workers"] == 2
    assert "SECRET" not in repr(result) and "not-safe" not in repr(result) and "hidden" not in repr(result)


def test_target_exit_during_probe_drops_observations(tmp_path, monkeypatch):
    proc = tmp_path / "99"
    _write(proc / "stat", "99 (python) S " + "0 " * 18 + "77")
    _write(proc / "cmdline", "python\0run_stochastic_st_full4.py\0--config\0" + diag.CONFIG)
    monkeypatch.setattr(diag, "PROC", tmp_path)
    monkeypatch.setattr(diag, "gpu_snapshot", lambda: None)
    monkeypatch.setattr(diag, "nvidia", lambda *args: None)
    monkeypatch.setattr(diag, "python_probe", lambda: {})
    monkeypatch.setattr(diag.time, "sleep", lambda _: (proc / "stat").unlink())
    live = diag.collect(99, 1, tmp_path / "missing.yaml")["target_process"]
    assert set(live) == {"pid", "status"}
    assert "during sample" in live["status"]


@pytest.mark.parametrize("version", [1, 2])
def test_cgroup_quota_includes_visible_ancestors(tmp_path, version):
    proc = tmp_path / "100"
    cg = proc / "root" / "sys/fs/cgroup"
    membership = "0::/parent/job" if version == 2 else "3:cpu,cpuacct:/parent/job"
    mount = "cgroup2 cgroup rw" if version == 2 else "cgroup cgroup rw,cpu,cpuacct"
    _write(proc / "cgroup", membership)
    _write(proc / "mountinfo", "30 20 0:27 /parent /sys/fs/cgroup rw - " + mount)
    for folder, quota in [(cg, 150000), (cg / "job", 400000)]:
        if version == 2:
            _write(folder / "cpu.max", str(quota) + " 100000")
        else:
            _write(folder / "cpu.cfs_quota_us", str(quota))
            _write(folder / "cpu.cfs_period_us", "100000")
    result = diag.cgroups(proc)
    assert result["versions"] == [version]
    assert result["min_visible_finite_cpu_quota_cores"] == 1.5


def test_pipe_stdout_is_never_opened(tmp_path, monkeypatch):
    stdout = tmp_path / "fd" / "1"
    stdout.parent.mkdir()
    diag.os.mkfifo(stdout)
    with monkeypatch.context() as changes:
        def refuse_open(*args, **kwargs):
            raise AssertionError("A pipe open can interfere with the training log")

        changes.setattr(diag.os, "open", refuse_open)
        assert diag.logged_runtime(tmp_path) == {}


def test_nvidia_fallback_retains_old_driver_inventory(monkeypatch):
    def nvidia(query, fields):
        assert query == "gpu"
        if "compute_cap" in fields:
            return None
        return [{key: value for key, value in zip(fields, ["GPU-X", "model", "driver", "1024", "256", "36"])}]

    monkeypatch.setattr(diag, "nvidia", nvidia)
    row, = diag.gpu_snapshot()
    assert row["utilization.gpu"] == "36" and row["name"] == "model" and "compute_cap" not in row

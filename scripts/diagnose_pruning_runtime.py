"""Read-only small4 runtime snapshot. Run in the training repository's Linux shell."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import stat as file_stat
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path


PROC = Path("/proc")
THREAD_ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
CONFIG = "stochastic_st_inheritance_small4.yaml"
RESOLVED = Path("outputs/runs/pruning_stochastic_inheritance_small4_20261202") / (
    "hard_4pp/internal/search/resolved_config.yaml"
)
RUNNERS = {"run_stochastic_st_inheritance4.py", "run_stochastic_st_full4.py"}


def read(path):
    try:
        return path.read_text(errors="replace").strip()
    except OSError:
        return None


def thread_env(items):
    values = {}
    for key, value in items:
        if key in THREAD_ENV:
            values[key] = value if re.fullmatch(r"[\d, \t]{1,64}", value) else "non-numeric setting"
    return {key: values.get(key) for key in THREAD_ENV}


def small4_argv(argv):
    if not argv or not re.fullmatch(r"python(?:[23](?:\.\d+)?)?", Path(argv[0]).name):
        return False
    args = list(argv[1:])
    while args and args[0] in ("-u", "-B", "-O"):
        args.pop(0)
    if not args or Path(args.pop(0)).name not in RUNNERS or "--dry-run" in args:
        return False
    options = {}
    for i, arg in enumerate(args):
        key, equals, value = arg.partition("=")
        if key in ("--config", "--stage"):
            options[key] = value if equals else (args[i + 1] if i + 1 < len(args) else "")
    return Path(options.get("--config", "")).name == CONFIG and options.get("--stage", "run") in ("run", "search")


def stat(path):
    # The parenthesized comm (field 2) may itself contain spaces and parentheses.
    raw = read(path / "stat")
    if raw is None:
        return None
    cols = raw.rsplit(")", 1)[-1].split()
    try:
        return {"state": cols[0], "ticks": int(cols[11]) + int(cols[12]), "start": int(cols[19])}
    except (IndexError, ValueError):
        return None


def identify(path):
    sample = stat(path)
    if sample is None:
        return None, "absent or inaccessible"
    if sample["state"] in ("Z", "X"):
        return None, "exited"
    try:
        argv = os.fsdecode((path / "cmdline").read_bytes()).rstrip("\0").split("\0")
    except OSError:
        return None, "cannot verify command"
    return (sample, "matching small4 launcher") if small4_argv(argv) else (None, "different command")


def process_snapshot(path):
    info = stat(path)
    if info is None:
        return None
    workers = {}
    children = read(path / "task" / path.name / "children")
    for pid in (children or "").split():
        child = path.parent / pid
        observed = stat(child)
        if observed and read(child / "comm") == "pt_data_worker":
            workers[pid] = observed
    info["pt_data_worker_children"] = workers if children is not None else None
    info["main_thread_wchan"] = read(path / "wchan")
    return info


def cpu_percent(a, b, elapsed, hz):
    if a is None or b is None or a["start"] != b["start"]:
        return None
    return round(100 * (b["ticks"] - a["ticks"]) / hz / elapsed, 1)


def cgroups(path):
    # Use the target's mounts. Aggregate quotas up to its visible mount roots.
    groups = {}
    for line in (read(path / "cgroup") or "").splitlines():
        _, controllers, directory = line.split(":", 2)
        for controller in controllers.split(","):
            groups[controller] = Path(directory)
    quotas = []
    memory = []
    versions = set()
    for line in (read(path / "mountinfo") or "").splitlines():
        before, _, after = line.partition(" - ")
        fs = after.split()
        if not fs or fs[0] not in ("cgroup", "cgroup2"):
            continue
        version = 2 if fs[0] == "cgroup2" else 1
        controllers = [""] if version == 2 else sorted({"cpu", "memory"}.intersection(fs[2].split(",")))
        root, mount = [Path(re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), field))
                       for field in before.split()[3:5]]
        for controller in controllers:
            directory = groups.get(controller)
            if directory is None or ".." in directory.parts:
                continue
            try:
                relative = directory.relative_to(root)
            except ValueError:
                # A private cgroup namespace can report "/" under a subtree mount.
                if directory != Path("/"):
                    continue
                relative = Path(".")
            base = path / "root" / mount.relative_to("/")
            leaf = base / relative
            if not leaf.is_dir():
                continue
            versions.add(version)
            # Stop at the visible root. Limits above a delegated mount can be hidden.
            location = leaf
            while True:
                if version == 2:
                    cpu = (read(location / "cpu.max") or "").split()
                    mem = read(location / "memory.max")
                else:
                    cpu = [read(location / name) for name in ("cpu.cfs_quota_us", "cpu.cfs_period_us")]
                    mem = read(location / "memory.limit_in_bytes")
                if len(cpu) == 2 and all(v and v.isdigit() and int(v) > 0 for v in cpu):
                    quotas.append(int(cpu[0]) / int(cpu[1]))
                if mem and mem.isdigit() and int(mem) < 2 ** 60:
                    memory.append(int(mem))
                if location == base:
                    break
                location = location.parent
    return {"versions": sorted(versions), "min_visible_finite_cpu_quota_cores": min(quotas, default=None),
            "min_visible_finite_memory_bytes": min(memory, default=None)}


def cpu_limits(path):
    status = dict(line.split(":", 1) for line in (read(path / "status") or "").splitlines() if ":" in line)
    return {"affinity_cpus": status.get("Cpus_allowed_list", "").strip() or None,
            "os_thread_count": int(status["Threads"]) if "Threads" in status else None,
            "cgroup": cgroups(path)}


def nvidia(query, fields):
    try:
        proc = subprocess.run(["nvidia-smi", f"--query-{query}=" + ",".join(fields),
                               "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=4)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode:
        return None
    return [dict(zip(fields, row)) for row in csv.reader(proc.stdout.splitlines(), skipinitialspace=True)
            if len(row) == len(fields)]


def gpu_snapshot():
    fields = ["uuid", "name", "driver_version", "memory.total", "memory.used", "utilization.gpu"]
    devices = nvidia("gpu", fields + ["compute_cap"])
    if devices is None:
        devices = nvidia("gpu", fields)
    return devices


def saved_loader(path):
    import yaml

    try:
        with path.open() as handle:
            loader = yaml.safe_load(handle)["dataloaders"]
        pin = loader.get("pin_memory")
        if pin is not None and not isinstance(pin, bool):
            raise ValueError("Invalid pin_memory")
        return {"source": str(path), "batch_size": int(loader["batch_size"]),
                "num_workers": int(loader["num_workers"]), "pin_memory": pin,
                "pin_memory_policy": "CUDA availability" if pin is None else "explicit"}
    except (OSError, TypeError, KeyError, AttributeError, ValueError, yaml.YAMLError):
        return {"source": str(path), "status": "unavailable or invalid"}


def logged_runtime(path):
    # A Linux fd can also be a pipe or a terminal. Open only regular stdout
    # files, with a new file description and bounded reads independent of size.
    stdout = path / "fd" / "1"
    try:
        if not file_stat.S_ISREG(stdout.stat().st_mode):
            return {}
        fd = os.open(stdout, os.O_RDONLY | os.O_NONBLOCK | os.O_NOCTTY)
        with os.fdopen(fd, "rb") as handle:
            info = os.fstat(handle.fileno())
            if not file_stat.S_ISREG(info.st_mode):
                return {}
            chunks = [handle.read(64 * 1024)]
            if info.st_size > 64 * 1024:
                handle.seek(max(64 * 1024, info.st_size - 128 * 1024))
                chunks.append(handle.read(128 * 1024))
    except OSError:
        return {}

    observed = {}
    prefixes = {
        "[runtime]": ("torch_cpu_threads", "torch_interop_threads", "dataloader_workers_requested"),
        "[loaders]": ("train_workers", "train_batch_size", "train_pin_memory",
                      "valid_workers", "valid_batch_size", "valid_pin_memory"),
    }
    for line in b"\n".join(chunks).decode(errors="replace").splitlines():
        prefix = line.partition(" ")[0]
        if prefix in prefixes:
            fields = dict(re.findall(r"(?:^|\s)([a-z_]+)=(\d+|True|False)(?=[;\s]|$)", line))
            if fields.get("pid") == path.name and all(k in fields for k in prefixes[prefix]):
                observed[prefix.strip("[]")] = {
                    k: int(fields[k]) if fields[k].isdigit() else fields[k] == "True"
                    for k in prefixes[prefix]
                }
    return observed


def python_probe():
    import torch

    version = torch.__version__
    pair = ".".join(version.split(".")[:2])
    return {"pid": os.getpid(), "torch": version, "torch_built_with_cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(), "torch_docs": f"https://pytorch.org/docs/{pair}/",
            "intra_op_threads": torch.get_num_threads(), "inter_op_threads": torch.get_num_interop_threads(),
            "thread_environment": thread_env(os.environ.items()), **cpu_limits(PROC / "self")}


def collect(pid, interval, resolved):
    path = PROC / str(pid)
    initial, status = identify(path)
    target = {"pid": pid, "status": status}
    if initial:
        target.update(cpu_limits(path))
        target["pid_matched_startup_and_latest_sampled_loader_log"] = logged_runtime(path)
        try:
            env = (path / "environ").read_bytes().split(b"\0")
            pairs = (os.fsdecode(item).split("=", 1) for item in env if b"=" in item)
            target["initial_thread_environment"] = thread_env(pairs)
        except OSError:
            target["initial_thread_environment"] = None
    gpu_start = gpu_snapshot()
    first = process_snapshot(path) if initial else None
    start = time.monotonic()
    time.sleep(interval)
    last = process_snapshot(path) if initial else None
    elapsed = time.monotonic() - start
    gpu_end = gpu_snapshot()
    apps = nvidia("compute-apps", ["pid", "gpu_uuid", "used_gpu_memory"])
    end_id, _ = identify(path) if initial else (None, None)
    if initial and (not end_id or end_id["start"] != initial["start"] or not first or not last):
        target = {"pid": pid, "status": "exited, changed or inaccessible during sample"}
    elif initial:
        hz = os.sysconf("SC_CLK_TCK")
        worker_a, worker_b = first["pt_data_worker_children"], last["pt_data_worker_children"]
        target.update({
            "sample_seconds": round(elapsed, 2), "cpu_percent_one_core_100": cpu_percent(first, last, elapsed, hz),
            "main_thread_wchan_samples": [first["main_thread_wchan"], last["main_thread_wchan"]],
            "os_state_samples": [first["state"], last["state"]],
            "observed_pt_data_worker_child_counts": [len(s) if s is not None else None for s in (worker_a, worker_b)],
            "worker_cpu_percent_one_core_100": {
                p: cpu_percent((worker_a or {}).get(p), sample, elapsed, hz) for p, sample in worker_b.items()
            } if worker_b is not None else None,
            "nvidia_compute_rows_matching_numeric_pid": [r for r in apps if r["pid"] == str(pid)]
            if apps is not None else None,
        })
    return {
        "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "target_process": target, "saved_search_loader_request": saved_loader(resolved),
        "device_wide_samples_mib_and_percent": [gpu_start, gpu_end], "diagnostic_python_process": python_probe(),
        "interpretation": ("GPU utilization includes other clients. PID namespaces may hide GPU matches. "
                           "Missing PID-tagged log fields are unknown. Worker counts are named children at two instants. "
                           "Low GPU activity with busy workers motivates an input-path benchmark. "
                           "Attributing waits to data loading requires a controlled measurement."),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pid", type=int, default=142087)
    parser.add_argument("--sample-seconds", type=float, default=2.0)
    parser.add_argument("--resolved-config", type=Path, default=RESOLVED,
                        help="Saved search config to report separately from live observations.")
    args = parser.parse_args()
    if args.pid <= 0 or not math.isfinite(args.sample_seconds) or not 0 < args.sample_seconds <= 30:
        parser.error("Use a positive PID and a sample interval in (0, 30] seconds.")
    print(json.dumps(collect(args.pid, args.sample_seconds, args.resolved_config), indent=2))


if __name__ == "__main__":
    main()

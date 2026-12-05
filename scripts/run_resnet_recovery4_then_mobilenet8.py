"""CUDA queue: four inherited ResNet recoveries, then eight MobileNet30+15 fits."""
import argparse
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys

import yaml
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_stochastic_st_followup as resnet
import run_stochastic_st_full4 as fresh
from net_complexity.training.one_shot_progress import progress_style, progress_profile

DEFAULT = ROOT / "configs/resnet_recovery4_then_mobilenet8.yaml"


@contextmanager
def queue_lock(output):
    output.mkdir(parents=True, exist_ok=True)
    with resnet.queue_lock(output):
        yield


def load_config(path):
    value = yaml.safe_load(Path(path).read_text())
    resnet.require(value["protocol"] == "resnet_recovery4_then_mobilenet8_v1"
                   and value["cpu_threads"] == 8, "Expected the CPU8 combined queue")
    r = value["resnet"]
    resnet.require(r["recovery_seeds"] == [42, 43]
        and [(x["id"], x["parameters"], x["channels"], x["fallback"]) for x in r["sources"]]
        == [("hard032pp", 21923823, 7287, False), ("hard036pp", 18302294, 6602, True)],
        "Expected the first two latest sources and two independent recovery seeds")
    mobile = json.loads((ROOT / value["mobilenet"]["manifest"]).read_text())
    expected = [(.03,.06,.10,5),(.1,.06,.10,5),(.1,.10,.15,5),(.1,.06,.10,10),
                (.1,.10,.15,10),(.1,.06,.10,15),(.1,.10,.15,15),(1.,.99,1.,0)]
    resnet.require([(x["lambda_init"], x["soft_drop"], x["hard_drop"], x["warmup_epochs"])
                    for x in mobile["searches"]] == expected, "MobileNet grid differs from requested table")
    resnet.require(all((x["search_epochs"], x["recovery_epochs"]) == (30,15)
                       for x in mobile["searches"]) and len(mobile["runs"]) == 8,
                   "Expected eight complete30+15 MobileNet models")
    return value


def jobs(config, output):
    return [{"id": f"{source['id']}_seed{seed}", "source": source, "seed": seed,
             "output": str(output / "resnet" / f"{source['id']}_seed{seed}" / "internal/recovery")}
            for source in config["resnet"]["sources"] for seed in config["resnet"]["recovery_seeds"]]


def thread_environment():
    return {**os.environ, "OMP_NUM_THREADS": "8", "MKL_NUM_THREADS": "8", "OPENBLAS_NUM_THREADS": "8"}


def run_child(command, *, cwd):
    """Forward queue cancellation to its active training process only."""
    child = subprocess.Popen(command, cwd=cwd, env=thread_environment())
    stopped = []
    def forward(signum, frame):
        stopped.append(signum)
        try:
            child.send_signal(signum)
        except ProcessLookupError:
            pass
    previous = {sig: signal.signal(sig, forward) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        code = child.wait()
        if stopped:
            raise KeyboardInterrupt("Queue stopped; the next training phase will not start")
        if code:
            raise subprocess.CalledProcessError(code, command)
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def mobile_command(config, shared, output, runtime, *, inspect=False):
    command = [sys.executable, "-u", str(runtime / "scripts/run_mobilenet_six.py"),
        "--config", str(ROOT / config["mobilenet"]["manifest"]),
        "--output", str(output / "mobilenet"), "--data-root", str(shared / config["mobilenet"]["data"]),
        "--device", "cuda:0"]
    return command + (["--inspect"] if inspect else [])


def prepare_mobile(config, shared, output):
    commit = config["mobilenet"]["runtime_commit"]
    runtime = shared / "outputs/pro_model_review" / f"mobilenet_runtime_{commit[:7]}"
    if not runtime.exists():
        runtime.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "-C", str(shared), "worktree", "add", "--detach", str(runtime), commit], check=True)
    actual = subprocess.check_output(["git", "-C", str(runtime), "rev-parse", "HEAD"], text=True).strip()
    resnet.require(actual == commit, "MobileNet runtime commit differs")
    resnet.require(not subprocess.check_output(["git", "-C", str(runtime), "diff", "HEAD", "--name-only"], text=True).strip(),
                   "Pinned MobileNet code has tracked modifications")
    spec = importlib.util.spec_from_file_location("mobile_reference_import", runtime / "scripts/prepare_mobilenet_reference.py")
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    destination = output / "mobilenet/reference"
    if destination.exists():
        helper.validate_existing(destination, helper.EXPECTED_ARCHIVE_SHA256)
    else:
        candidates = [shared / p for p in config["mobilenet"]["reference_candidates"]]
        candidates += list((shared / "outputs/runs").glob("mobilenet*/reference"))
        candidates += list((shared / "outputs/runs").glob("mobilenet*/imported_dense_reference_20261002"))
        accepted = None
        for candidate in candidates:
            try:
                helper.validate_existing(candidate, helper.EXPECTED_ARCHIVE_SHA256)
                accepted = candidate
                break
            except ValueError:
                continue
        if accepted is not None:
            destination.mkdir(parents=True)
            for name in (*helper.METADATA_FILES, helper.PROVENANCE_FILE):
                shutil.copyfile(accepted / name, destination / name)
        else:
            archive = next((shared / p for p in config["mobilenet"]["reference_archives"]
                            if (shared / p).is_file()), shared / config["mobilenet"]["reference_archives"][0])
            helper.import_reference(archive, destination)
    # Validate all eight recipes, CUDA, data and reference before ANY ResNet fit.
    subprocess.run(mobile_command(config, shared, output, runtime, inspect=True), cwd=runtime,
                   env=thread_environment(), check=True)
    return runtime


def source_cells(config, shared, output, *, require_cuda=True):
    if require_cuda:
        import torch
        resnet.require(torch.cuda.is_available(), "CUDA required; no CPU/MPS training")
        torch.set_num_threads(8)
    study = resnet.load_study(ROOT / config["resnet"]["study"])
    candidates = [shared / study["reference_output"], shared / "outputs/baseline/one_shot_dense_reference_seed42",
                  shared / "outputs/runs/epoch_split_dense_reference_seed42_fresh"]
    dense = next((p for p in candidates if fresh.matching_reference(p, study)), candidates[0])
    args = argparse.Namespace(dense_source=dense, output=output / "resnet_inputs", device="cuda:0",
                              reference_archive=shared / fresh.REFERENCE_ARCHIVE)
    fresh.prepare_reference(study, args)
    rows = {r["id"]: r for r in study["searches"]}
    cells = {}
    for wanted in config["resnet"]["sources"]:
        row = {**rows[wanted["id"]], "expected_parameters": wanted["parameters"],
               "expected_remaining_channels": wanted["channels"], "expected_fallback": wanted["fallback"],
               "expected_validation_accuracy": wanted["validation_accuracy"]}
        cfg = resnet.configured(study, row, args)
        source = shared / config["resnet"]["source_run"] / row["id"] / "internal/search"
        review = resnet.review_source(source, cfg, study, row, from_old_queue=False)
        cells[row["id"]] = {"config": cfg, "source": source, "review": review}
    return cells


def validate_completed(job, cell):
    path = Path(job["output"])
    resnet.check_completed(path, cell["config"], cell["review"])
    state = resnet.read_json(path / "one_shot_state.json")
    resnet.require(state["branches"]["inherited"]["training_seed"] == job["seed"], "Completed recovery seed differs")
    return state


def receipt(config, shared, output, cells):
    value = {"queue": config, "source_reviews": {k: v["review"] for k,v in cells.items()},
             "code_sha256": {name: resnet.digest(ROOT / name) for name in (
                 "scripts/run_resnet_recovery4_then_mobilenet8.py", config["mobilenet"]["manifest"],
                 "src/net_complexity/training/one_shot_pruning.py")}}
    path = output / "queue_manifest.json"
    if path.exists():
        resnet.require(resnet.read_json(path) == value, "Queue/source identities changed; use a fresh output")
    else:
        resnet.write_json(path, value)


def run_resnet(config, shared, output, cells):
    from net_complexity.training.one_shot_pruning import run_one_shot_pruning
    from stochastic_pruning_test import DeploymentTests
    planned = jobs(config, output)
    # Refuse any partial recovery before executing the first new fit.
    for job in planned:
        if Path(job["output"]).exists():
            validate_completed(job, cells[job["source"]["id"]])
    tester = DeploymentTests(output / "resnet", [j["id"] for j in planned], "cuda:0", branches=("inherited",))
    with progress_style(heartbeat_seconds=120, detailed_epochs=False):
        for job in planned:
            cell = cells[job["source"]["id"]]
            path = Path(job["output"])
            if path.exists():
                tester.existing(path)
            else:
                print(f"[queue] ResNet {job['id']}: inherited recovery90 then official test", flush=True)
                with progress_profile(job["id"]):
                    run_one_shot_pruning(cell["config"], path, reuse_search_from=cell["source"],
                        recovery_training_seed=job["seed"], keep_epoch_checkpoints=False,
                        bounded_checkpoints=True, frozen_deployment_callback=tester.callback(cell["config"]))
            validate_completed(job, cell)
    result = tester.finish()
    resnet.require(result["status"] == "completed", "All four ResNet official tests must complete before MobileNet")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT)
    parser.add_argument("--shared-root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path)
    parser.add_argument("--stage", choices=("run", "inspect", "resnet"), default="run")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    shared = args.shared_root.resolve()
    output = (args.output or shared / config["output"]).resolve()
    if args.dry_run:
        plan = {"cpu_threads": 8, "resnet_new_searches": 0, "resnet_recoveries": 4,
                "resnet_recovery_epochs": 360, "resnet_recovery_seeds": [42,43],
                "resnet_recovery_recipe": "inherited weights; BN200; fresh AdamW lr0.001/wd0.0005/cosine90/LS0",
                "resnet_jobs": jobs(config, output), "mobilenet_models": 8,
                "mobilenet_epochs_per_model": 45, "mobilenet_training_epochs": 360,
                "total_new_training_epochs": 720, "test_after_each_recovery": True,
                "mobilenet": json.loads((ROOT / config["mobilenet"]["manifest"]).read_text())["searches"]}
        print(json.dumps(plan, indent=2))
        return plan
    import torch
    resnet.require(torch.cuda.is_available(), "CUDA required; no local CPU/MPS execution")
    if args.stage == "run":
        with queue_lock(output / "orchestration"):
            return execute_queue(args, config, shared, output)
    return execute_queue(args, config, shared, output)


def execute_queue(args, config, shared, output):
    import torch
    resnet.require(torch.cuda.is_available(), "CUDA required; no local CPU/MPS execution")
    # Keep relative CIFAR paths identical to the existing source configurations.
    if ROOT != shared and not (ROOT / "data").exists():
        (ROOT / "data").symlink_to(shared / "data", target_is_directory=True)
    with queue_lock(output):
        cells = source_cells(config, shared, output)
        for job in jobs(config, output):
            if Path(job["output"]).exists():
                validate_completed(job, cells[job["source"]["id"]])
        receipt(config, shared, output, cells)
        if args.stage == "resnet":
            return run_resnet(config, shared, output, cells)
        mobile_runtime = prepare_mobile(config, shared, output)
        if args.stage == "inspect":
            print("Two source checkpoints and all four recovery/eight MobileNet inputs verified; no training", flush=True)
            return
        status = {"status": "running_resnet", "new_training_epochs_planned": 720}
        resnet.write_json(output / "queue_state.json", status)
        worker = [sys.executable, "-u", str(Path(__file__).resolve()), "--config", str(args.config.resolve()),
                  "--shared-root", str(shared), "--output", str(output), "--stage", "resnet"]
        # A separate worker releases ALL ResNet CUDA allocations before MobileNet.
        # Worker uses its own lock; parent releases the preflight lock first.
    try:
        run_child(worker, cwd=ROOT)
        status["status"] = "running_mobilenet"
        resnet.write_json(output / "queue_state.json", status)
        run_child(mobile_command(config, shared, output, mobile_runtime), cwd=mobile_runtime)
        comparison = resnet.read_json(output / "mobilenet/comparison.json")
        resnet.require(comparison["status"] == "completed", "MobileNet queue incomplete")
        status["status"] = "completed"
        resnet.write_json(output / "queue_state.json", status)
        return status
    except BaseException as exc:
        status.update(status="failed_or_interrupted", error=f"{type(exc).__name__}: {exc}")
        resnet.write_json(output / "queue_state.json", status)
        raise


if __name__ == "__main__":
    main()

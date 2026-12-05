"""One full CUDA MobileNetV2/TinyImageNet train+validation epoch; no test/recovery."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
import torch

from net_complexity.training import engine
from net_complexity.training.interruption import cooperative_signals
from net_complexity.training.one_shot_progress import phase_progress

REFERENCE_SHA256 = "90d4075b19b2cc3349e0f9a2cc5fb3a6c1d8dfab6565c356518be87f4d7590a4"


def configured(data, reference, output):
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base=None):
        return compose(config_name="train", overrides=[
            "experiment=mobilenetv2_server_one_epoch",
            "dataloaders.path_to_data=" + json.dumps(str(data)),
            "training_arguments.adaptive_lambda.baseline_history_dir=" + json.dumps(str(reference)),
            "run_history.root_dir=" + json.dumps(str(output / "training")),
        ])


def runtime_config(config):
    """Automatically derive the original schedule; do not retune it for one epoch."""
    original = deepcopy(config.training_arguments)
    original.num_epochs = int(config.one_epoch_smoke.controller_horizon_epochs)
    adaptive = original.adaptive_lambda
    step = engine._resolve_adaptive_lambda_log_step_init(original, adaptive,
        initial_lambda_coef=float(config.model.lambda_coef),
        warmup_epochs=int(adaptive.warmup_epochs),
        update_every_epochs=int(adaptive.update_every_epochs))
    runtime = deepcopy(config)
    runtime.training_arguments.adaptive_lambda.log_step_init = step
    return runtime, step


def preflight(config, data, reference):
    if str(config.device) != "cuda:0" or not torch.cuda.is_available():
        raise ValueError("CUDA is required for this server-only smoke run; no training started")
    for relative in ("wnids.txt", "train", "val/images", "val/val_annotations.txt"):
        if not (data / relative).exists():
            raise FileNotFoundError(f"TinyImageNet input missing: {data / relative}")
    history = reference / "history.csv"
    if not history.is_file() or hashlib.sha256(history.read_bytes()).hexdigest() != REFERENCE_SHA256:
        raise ValueError(f"Accepted existing validation reference missing/different: {history}")
    return {"cuda": torch.cuda.get_device_name(0), "torch": str(torch.__version__),
            "cpu_threads": torch.get_num_threads(), "data": str(data), "reference": str(reference)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/imagenet/tiny-imagenet-200")
    parser.add_argument("--reference", type=Path, default=ROOT / "outputs/baselines/mobilenet_validation_reference")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cpu-threads", type=int, default=8)
    parser.add_argument("--inspect", action="store_true", help="Check CUDA/data/reference without training")
    parser.add_argument("--dry-run", action="store_true", help="Resolve the recipe without data/GPU/training")
    args = parser.parse_args(argv)
    if args.cpu_threads < 1:
        parser.error("--cpu-threads must be positive")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = (args.output or ROOT / "outputs/runs" /
              f"mobilenet_one_epoch_cuda_cpu{args.cpu_threads}_{stamp}_{os.getpid()}").resolve()
    data, reference = args.data.expanduser().resolve(), args.reference.expanduser().resolve()
    config = configured(data, reference, output)
    runtime, step = runtime_config(config)
    plan = {"device": str(config.device), "training_epochs": 1, "recovery_epochs": 0,
            "official_test": False, "batch_size": int(config.dataloaders.batch_size),
            "cpu_threads": args.cpu_threads, "dataloader_workers": int(config.dataloaders.num_workers),
            "train_gate_mode": str(config.model.backbone.block.train_gate_mode),
            "eval_gate_mode": str(config.model.backbone.block.eval_gate_mode),
            "controller_horizon_epochs": int(config.one_epoch_smoke.controller_horizon_epochs),
            "automatically_resolved_step": step, "output": str(output)}
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return plan
    torch.set_num_threads(args.cpu_threads)
    details = preflight(config, data, reference)
    print(json.dumps({**plan, **details}), flush=True)
    if args.inspect:
        print("CUDA, dataset and accepted reference verified; no training started", flush=True)
        return plan
    output.mkdir(parents=True, exist_ok=False)
    OmegaConf.save(config, output / "source_config.yaml", resolve=True)
    OmegaConf.save(runtime, output / "runtime_config.yaml", resolve=True)
    (output / "plan.json").write_text(json.dumps({**plan, **details}, indent=2) + "\n")
    ledger = {"global_training_epoch": 0, "search_epochs_consumed": 0,
              "optimizer_updates": 0, "consumed_training_examples": 0}
    started = time.perf_counter()
    try:
        with cooperative_signals(), phase_progress("mobilenet_one_epoch", "CUDA train+validation only",
                interval_seconds=60, ledger=ledger, total_epochs=1):
            result = engine.run_training(runtime, training_ledger=ledger)
        if result["num_epochs_executed"] != 1 or result.get("test_metrics"):
            raise AssertionError("Expected exactly one epoch with no official test")
    except BaseException as exc:
        (output / "status.json").write_text(json.dumps({"status": "interrupted_or_failed",
            "error": f"{type(exc).__name__}: {exc}", "ledger": ledger}, indent=2) + "\n")
        raise
    report = {"status": "completed", "elapsed_seconds": time.perf_counter() - started,
              "ledger": ledger, "result": result}
    (output / "result.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(f"One epoch completed; results: {output / 'result.json'}", flush=True)
    return report


if __name__ == "__main__":
    main()

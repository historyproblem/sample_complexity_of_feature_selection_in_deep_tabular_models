"""Measure one recovered ResNet-50 deployment on its frozen CIFAR-10 validation split."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
from omegaconf import OmegaConf
import torch
from torch.utils.data import DataLoader, Subset
import torchvision
from torchvision.datasets import CIFAR10

from evaluate_pruning_test import file_hash, require, validate_config_and_mask
from net_complexity.data.dataloaders import _build_cifar_transforms, _resolve_num_workers
from net_complexity.models.channel_pruning import build_structurally_pruned_model_from_config
from net_complexity.models.pruning_budget import gates
from net_complexity.training.one_shot_pruning import physical_architecture_signature
from net_complexity.training.pruning_measurement import mask_hash, state_hash, write_json


class CIFAR10Train(CIFAR10):
    # torchvision otherwise verifies test_batch's checksum even for train=True.
    test_list = []


def load_deployment(checkpoint):
    branch_dir = checkpoint.parent
    config_path = branch_dir.parent / "resolved_config.yaml"
    config = OmegaConf.load(config_path)
    payload = torch.load(checkpoint, weights_only=True, map_location="cpu")
    state = json.loads((branch_dir / "branch_state.json").read_text())
    for key in ("artifact_type", "protocol", "branch", "status", "ledger", "final_training_epochs_executed",
                "selection_policy", "selected_final_epoch", "provenance", "validation", "architecture_hash",
                "pruning_mask", "mask_hash", "model_state_hash", "final_cost"):
        require(payload[key] == state[key], f"Deployment and branch record disagree on {key}")
    require(state["artifact_type"] == "physical_ungated" and state["status"] in {"completed", "infeasible"}
            and state["protocol"] == config.one_shot.protocol and state["branch"] in config.one_shot.branches
            and state["selection_policy"] == "best_validation_accuracy" and not config.accuracy_guided.smoke,
            "Expected a frozen validation-selected physical recovery deployment")
    ledger = state["ledger"]
    require(ledger["search_epochs_consumed"] == int(config.one_shot.search_epochs)
            and state["final_training_epochs_executed"] == int(config.one_shot.final_epochs) > 0
            and ledger["global_training_epoch"] == config.one_shot.search_epochs + config.one_shot.final_epochs
            and 1 <= state["selected_final_epoch"] <= config.one_shot.final_epochs,
            "Incomplete recovery or invalid selected epoch")
    config_hash = hashlib.sha256(OmegaConf.to_yaml(config, resolve=True).encode()).hexdigest()
    require(config_hash == state["provenance"]["resolved_config_sha256"], "Resolved training config differs")
    mask = state["pruning_mask"]
    validate_config_and_mask(config, mask)
    require(mask_hash(mask) == state["mask_hash"], "Mask identity differs")
    config.model.lambda_coef = 0.0  # Physical wrapper construction as in frozen evaluation.
    pruning = OmegaConf.create({"mode": "explicit", "structural": True, "enabled": True, "mask": mask})
    wrapper = build_structurally_pruned_model_from_config(config, pruning)
    wrapper.load_state_dict(payload.pop("model_state_dict"), strict=True)
    require(not gates(wrapper) and state_hash(wrapper.state_dict()) == state["model_state_hash"],
            "Loaded tensors differ from the physical checkpoint")
    require(mask_hash(physical_architecture_signature(wrapper)) == state["architecture_hash"],
            "Constructed architecture differs from the frozen deployment")
    # The physical wrapper calls backbone(x) for logits and then computes CE with labels.
    model = wrapper.backbone.eval().requires_grad_(False)
    widths = {name: [conv.in_channels, conv.out_channels] for name, conv in model.named_modules()
              if isinstance(conv, torch.nn.Conv2d)}
    info = {"checkpoint": str(checkpoint.resolve()), "checkpoint_sha256": file_hash(checkpoint),
            "config_sha256": file_hash(config_path), "architecture_hash": state["architecture_hash"],
            "mask_hash": state["mask_hash"], "model_state_hash": state["model_state_hash"],
            "protocol": state["protocol"], "branch": state["branch"], "ledger": ledger,
            "selected_final_epoch": state["selected_final_epoch"], "saved_validation": state["validation"],
            "cost": state["final_cost"], "conv_in_out_channels": widths,
            "split_indices_hash": state["provenance"]["split_indices_hash"]}
    return model, config.dataloaders, info


def validation_data(path, config, expected_hash):
    _, transform = _build_cifar_transforms()
    dataset = CIFAR10Train(root=str(path), train=True, transform=transform, download=False)
    require(len(dataset) == 50000, "Expected the full CIFAR-10 training distribution")
    order = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(int(config.seed))).tolist()
    boundary = len(order) - int(len(order) * config.train_val_ratio[1])
    valid = order[boundary:]
    require(mask_hash({"train": order[:boundary], "valid": valid}) == expected_hash,
            "Reconstructed train/validation indices differ from the training checkpoint")
    digest = hashlib.sha256(dataset.data[valid].tobytes())
    digest.update(np.asarray(dataset.targets, dtype="<i8")[valid].tobytes())
    return Subset(dataset, valid), {"source": "CIFAR10/train", "split": "validation", "count": len(valid),
            "split_indices_hash": expected_hash, "ordered_images_labels_sha256": digest.hexdigest(),
            "transform": repr(transform)}


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def transfer(x, device, args):
    layout = torch.channels_last if args.channels_last else torch.contiguous_format
    return x.to(device=device, memory_format=layout, non_blocking=args.non_blocking)


def set_tf32(device, enabled):
    if device.type == "cuda":
        torch.backends.cudnn.allow_tf32 = enabled
        torch.backends.cuda.matmul.allow_tf32 = enabled


def autocast(args):
    if args.precision in ("fp16", "bf16"):
        dtype = torch.float16 if args.precision == "fp16" else torch.bfloat16
        return torch.autocast(device_type="cuda", dtype=dtype)
    return nullcontext()


def candidate_loader(dataset, batch, args):
    return DataLoader(dataset, batch_size=batch, shuffle=False, num_workers=args.effective_workers,
                      pin_memory=args.pin_memory, persistent_workers=args.persistent_workers,
                      prefetch_factor=args.prefetch_factor if args.effective_workers else None)


def validation_logits(model, loader, device, candidate=None):
    batch = loader.batch_size
    logits, labels = [], []
    for x, y in loader:
        # Fixed serving shape also for the remainder; discard padded outputs.
        if len(y) < batch:
            x = torch.cat((x, x[-1:].expand(batch - len(y), -1, -1, -1)))
        x = transfer(x, device, candidate) if candidate is not None else x.to(device)
        logits.append(model(x)[:len(y)].float().cpu())
        labels.append(y)
    result = torch.cat(logits)
    require(result.shape == (len(loader.dataset), 10) and torch.isfinite(result).all(), "Invalid validation logits")
    return result, torch.cat(labels)


def compare_quality(reference, candidate, labels):
    ref_prediction = reference.argmax(1)
    prediction = candidate.argmax(1)
    ref_correct = int((ref_prediction == labels).sum())
    correct = int((prediction == labels).sum())
    residual = (reference - candidate).abs()
    return {"examples": len(labels), "correct": correct, "fp32_correct": ref_correct,
            "accuracy_pct": 100 * correct / len(labels), "fp32_accuracy_pct": 100 * ref_correct / len(labels),
            "delta_accuracy_pp": 100 * (correct - ref_correct) / len(labels),
            "top1_disagreements": int((prediction != ref_prediction).sum()),
            "max_abs_logit_error": float(residual.max()), "mean_abs_logit_error": float(residual.mean()),
            "ce": float(torch.nn.functional.cross_entropy(candidate, labels)),
            "fp32_ce": float(torch.nn.functional.cross_entropy(reference, labels))}


def reset_peak(device):
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def peak_memory(device):
    if device.type != "cuda":
        return None
    return {"peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device)}


def measure_forward(model, inputs, args, device):
    # Single outstanding request for latency, continuously enqueued work for throughput.
    events = device.type == "cuda"
    if events:
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        begin.record()
        end.record()
        end.synchronize()
    latency, rates = [], []
    reset_peak(device)
    for _ in range(args.repeats):
        for x in inputs:
            if events:
                begin.record()
                model(x)
                end.record()
                end.synchronize()
                ms = begin.elapsed_time(end)
            else:
                start = time.perf_counter()
                model(x)
                ms = (time.perf_counter() - start) * 1000
            latency.append(ms)
        sync(device)
        start = time.perf_counter()
        if events:
            begin.record()
        for x in inputs:
            model(x)
        if events:
            end.record()
            end.synchronize()
            elapsed = begin.elapsed_time(end) / 1000
        else:
            elapsed = time.perf_counter() - start
        rates.append(len(inputs) * len(inputs[0]) / elapsed)
    return {"latency_ms": latency, "images_per_s": rates, "memory": peak_memory(device),
            "resident_input_bytes": sum(x.numel() * x.element_size() for x in inputs)}


def measure_pipeline(model, loader, args, device):
    latency, rates, full_rates, first, waits = [], [], [], [], []
    # Exercise the actual pipeline (including worker processes and transfers) before sampling.
    for x, _ in loader:
        model(transfer(x, device, args))
    sync(device)
    reset_peak(device)
    for _ in range(args.repeats):
        # Separate passes keep serial completion measurements out of throughput.
        start = time.perf_counter()
        stream = iter(loader)
        for step in range(len(loader)):
            before = time.perf_counter()
            x, _ = next(stream)
            waits.append((time.perf_counter() - before) * 1000)
            model(transfer(x, device, args))
            sync(device)
            now = time.perf_counter()
            if step == 0:
                first.append((now - start) * 1000)
            else:
                latency.append((now - before) * 1000)
        del stream
        start = time.perf_counter()
        stream = iter(loader)
        x, _ = next(stream)
        model(transfer(x, device, args))
        sync(device)
        steady_start = time.perf_counter()
        for _step in range(1, len(loader)):
            x, _ = next(stream)
            model(transfer(x, device, args))
        sync(device)
        stop = time.perf_counter()
        rates.append((len(loader) - 1) * loader.batch_size / (stop - steady_start))
        del stream
        # A continuous pass includes iterator/worker startup through the final logits,
        # without the first-batch barrier used to delimit the steady-state window.
        start = time.perf_counter()
        stream = iter(loader)
        for _step in range(len(loader)):
            x, _ = next(stream)
            model(transfer(x, device, args))
        sync(device)
        full_rates.append(len(loader.dataset) / (time.perf_counter() - start))
        del stream
    return {"latency_ms": latency, "images_per_s": rates, "including_startup_images_per_s": full_rates,
            "first_batch_ms": first, "first_batch_p50_ms": float(np.median(first)),
            "first_batch_p95_ms": float(np.percentile(first, 95)), "next_batch_wait_ms": waits,
            "memory": peak_memory(device)}


def summarize(measurements):
    return {"latency_p50_ms": float(np.median(measurements["latency_ms"])),
            "latency_p95_ms": float(np.percentile(measurements["latency_ms"], 95)),
            "median_images_per_s": float(np.median(measurements["images_per_s"]))}


@torch.inference_mode()
def measure_batch(model, dataset, batch, args, device):
    require(batch * args.steps <= len(dataset), "Reduce --steps or --batch-sizes to fit the validation split")
    window = Subset(dataset, range(batch * args.steps))
    timed_loader = candidate_loader(window, batch, args)
    n = args.quality_samples or len(dataset)
    quality_set = Subset(dataset, range(n))
    set_tf32(device, False)
    model.to(device, memory_format=torch.contiguous_format)
    reference, labels = validation_logits(model, DataLoader(quality_set, batch_size=batch), device)
    set_tf32(device, args.precision == "tf32")
    model.to(device, memory_format=torch.channels_last if args.channels_last else torch.contiguous_format)
    inputs = [transfer(x, device, args) for x, _ in DataLoader(window, batch_size=batch, num_workers=0)]
    sync(device)
    if device.type == "cuda":
        torch.cuda.empty_cache()  # Release cached blocks from the FP32 reference pass.
    reset_peak(device)
    start = time.perf_counter()
    measured = torch.compile(model, mode=args.compile_mode, dynamic=False) if args.compile else model
    wrap_s = time.perf_counter() - start
    with autocast(args):
        first_start = time.perf_counter()
        measured(inputs[0])
        sync(device)
        first_s = time.perf_counter() - first_start
        warmup_start = time.perf_counter()
        for index in range(args.warmup):
            measured(inputs[index % len(inputs)])
        sync(device)
        warmup_s = time.perf_counter() - warmup_start
        setup_memory = peak_memory(device)
        forward = measure_forward(measured, inputs, args, device)
        del inputs
        if device.type == "cuda":
            torch.cuda.empty_cache()
        pipeline = measure_pipeline(measured, timed_loader, args, device)
        del timed_loader
        if (args.precision == "fp32" and not args.channels_last and not args.compile and not args.pin_memory
                and not args.non_blocking and not args.effective_workers):
            candidate = reference
        else:
            candidate, candidate_labels = validation_logits(measured, candidate_loader(quality_set, batch, args),
                                                            device, candidate=args)
            require(torch.equal(labels, candidate_labels), "Validation label order changed")
    return {"batch_size": batch, "steps_per_repeat": args.steps,
            "compile_wrapper_seconds": wrap_s if args.compile else None,
            "first_candidate_forward_seconds_including_lazy_compile": first_s,
            "warmup_seconds_including_deferred_setup": warmup_s, "warmup_forwards": args.warmup,
            "setup_memory": setup_memory,
            "quality": compare_quality(reference, candidate, labels),
            "forward": {**forward, **summarize(forward)}, "end_to_end": {**pipeline, **summarize(pipeline)}}


def command_output(argv):
    try:
        return subprocess.check_output(argv, stderr=subprocess.DEVNULL, text=True, timeout=5).strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def cpu_model():
    if sys.platform == "darwin":
        return command_output(["sysctl", "-n", "machdep.cpu.brand_string"])
    if sys.platform.startswith("linux"):
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                field, _, value = line.partition(":")
                if field.strip() in ("model name", "Hardware"):
                    return value.strip()
        except OSError:
            pass
    return platform.processor() or None


def baseline_rows(path, report):
    previous = json.loads(path.read_text())
    require(previous["status"] == "completed" and previous["schema_version"] == report["schema_version"],
            "Baseline report must be complete and use the same schema")
    require(previous["deployment"]["checkpoint_sha256"] == report["deployment"]["checkpoint_sha256"]
            and previous["dataset"] == report["dataset"], "Baseline checkpoint or validation data differs")
    for key in ("device", "platform", "arch", "cpu_model", "gpu", "gpu_uuid", "driver_versions", "torch", "torchvision", "cuda_build", "cudnn"):
        require(previous["runtime"].get(key) == report["runtime"].get(key), f"Baseline runtime differs on {key}")
    for key in ("steps", "warmup", "repeats", "quality_samples"):
        require(previous["configuration"][key] == report["configuration"][key], f"Baseline protocol differs on {key}")
    rows = {r["batch_size"]: r for r in previous["results"]}
    require(set(report["configuration"]["batch_sizes"]) <= rows.keys(), "Baseline lacks requested batch size")
    return rows


def table(results, device):
    lines = ["| Batch | Path | Stream p50/p95 ms | Iterator to first logits p50/p95 ms | Images/s | "
             "Peak alloc. MiB | Val. correct | Δ pp | Stream p50 speedup | Rate speedup |",
             "|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in results:
        for key, path in (("forward", device.upper() + " forward"), ("end_to_end", "End to end")):
            m, q = row[key], row["quality"]
            memory = f"{m['memory']['peak_allocated_bytes'] / 2**20:.1f}" if m["memory"] else "—"
            latency = f"{m['latency_speedup']:.3f}×" if "latency_speedup" in m else "—"
            rate = f"{m['rate_speedup']:.3f}×" if "rate_speedup" in m else "—"
            first = (f"{m['first_batch_p50_ms']:.3f}/{m['first_batch_p95_ms']:.3f}"
                     if "first_batch_ms" in m else "—")
            lines.append(f"| {row['batch_size']} | {path} | {m['latency_p50_ms']:.3f}/{m['latency_p95_ms']:.3f} | {first} "
                         f"| {m['median_images_per_s']:.1f} | {memory} | {q['correct']}/{q['examples']} "
                         f"| {q['delta_accuracy_pp']:+.3f} | {latency} | {rate} |")
    return "\n".join(lines) + "\n"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True, help="Recovered <branch>/deployment.pt")
    p.add_argument("--data", type=Path, default=Path("data"), help="Local CIFAR-10 directory; no download")
    p.add_argument("--output", type=Path, required=True, help="Fresh benchmark directory")
    p.add_argument("--baseline", type=Path, help="Compare speed against a completed matching benchmark.json")
    p.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 128])
    p.add_argument("--warmup", type=int, default=8)
    p.add_argument("--steps", type=int, default=24, help="Full validation batches per timing pass")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--quality-samples", type=int, default=0, help="Ordered validation prefix for screening; 0 = full split")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--threads", type=int, help="Intra-op threads in this benchmark process only")
    p.add_argument("--pin-memory", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--non-blocking", action="store_true", help="Request non-blocking host-to-device copies")
    p.add_argument("--persistent-workers", action="store_true")
    p.add_argument("--prefetch-factor", type=int, default=2)
    p.add_argument("--precision", choices=("fp32", "fp16", "bf16", "tf32"), default="fp32")
    p.add_argument("--channels-last", action="store_true")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--compile-mode", choices=("default", "reduce-overhead"), default="default")
    a = p.parse_args(argv)
    if (min(a.batch_sizes) < 1 or len(a.batch_sizes) != len(set(a.batch_sizes)) or a.steps < 2 or a.repeats < 2
            or a.warmup < 1 or a.workers < 0 or a.prefetch_factor < 1 or a.quality_samples < 0
            or (a.threads is not None and a.threads < 1)):
        p.error("Use positive, distinct batches, >=2 steps and repeats, >=1 warmup and valid loader settings")
    if a.device == "cpu" and (a.precision != "fp32" or a.pin_memory or a.non_blocking):
        p.error("CPU comparison uses FP32 and ordinary host memory")
    if a.compile_mode != "default" and not a.compile:
        p.error("--compile-mode requires --compile")
    a.pin_memory = a.device == "cuda" if a.pin_memory is None else a.pin_memory
    return a


def run(args):
    device = torch.device(args.device)
    if args.threads is not None:
        torch.set_num_threads(args.threads)
    args.effective_workers = _resolve_num_workers(args.workers)
    require(not args.persistent_workers or args.effective_workers, "Persistent workers require available workers")
    runtime = {"torch": str(torch.__version__), "cuda_build": torch.version.cuda,
               "cudnn": torch.backends.cudnn.version(), "platform": platform.platform(), "arch": platform.machine(),
               "cpu_model": cpu_model(), "torchvision": str(torchvision.__version__),
               "device": str(device), "intraop": torch.get_num_threads(), "interop": torch.get_num_interop_threads(),
               "cudnn_benchmark": torch.backends.cudnn.benchmark, "cudnn_deterministic": torch.backends.cudnn.deterministic}
    if device.type == "cuda":
        require(torch.cuda.is_available(), "CUDA unavailable; for an explicitly local measurement use --device cpu")
        prop = torch.cuda.get_device_properties(device)
        capability = (prop.major, prop.minor)
        drivers = command_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])
        runtime["driver_versions"] = sorted(set(drivers.splitlines())) if drivers else None
        runtime.update(gpu=prop.name, gpu_uuid=str(getattr(prop, "uuid", "unavailable")), capability=capability,
                       total_memory_bytes=prop.total_memory)
        require(os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE") != "1",
                "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1 overrides the strict FP32 reference")
        require(args.precision != "tf32" or os.environ.get("NVIDIA_TF32_OVERRIDE") != "0",
                "NVIDIA_TF32_OVERRIDE=0 disables the requested TF32 candidate")
        require(args.precision != "tf32" or capability >= (8, 0), "TF32 requires Ampere or later")
        require(args.precision != "bf16" or (capability >= (8, 0) and torch.cuda.is_bf16_supported()),
                "Native BF16 is unavailable on the selected GPU")
        require(args.precision != "fp16" or capability >= (5, 3), "Native FP16 is unavailable on the selected GPU")
    require(not args.output.exists(), f"Choose a fresh benchmark output directory: {args.output}")
    model, config, deployment = load_deployment(args.checkpoint)
    before = state_hash(model.state_dict())
    dataset, split = validation_data(args.data, config, deployment["split_indices_hash"])
    require(len(dataset) == deployment["saved_validation"]["example_count"], "Validation size differs")
    require(args.quality_samples <= len(dataset), "--quality-samples exceeds the validation split")
    report = {"schema_version": 1, "status": "running", "deployment": deployment, "dataset": split,
              "argv": sys.argv[1:], "script_sha256": file_hash(__file__), "runtime": runtime,
              "configuration": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              "results": []}
    baseline = baseline_rows(args.baseline, report) if args.baseline else {}
    if args.baseline:
        report["baseline_report_sha256"] = file_hash(args.baseline)
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        for batch in args.batch_sizes:
            print(f"Measuring batch={batch}, {args.device}/{args.precision}, "
                  f"{args.quality_samples or len(dataset)} validation images for quality", flush=True)
            row = measure_batch(model, dataset, batch, args, device)
            if baseline:
                for key in ("forward", "end_to_end"):
                    base, current = baseline[batch][key], row[key]
                    current["latency_speedup"] = base["latency_p50_ms"] / current["latency_p50_ms"]
                    current["rate_speedup"] = current["median_images_per_s"] / base["median_images_per_s"]
                    if key == "end_to_end":
                        current["first_batch_speedup"] = float(np.median(base["first_batch_ms"])) / current["first_batch_p50_ms"]
            report["results"].append(row)
            write_json(args.output / "benchmark.json", report)
            markdown = table(report["results"], args.device)
            (args.output / "results.md").write_text(markdown, encoding="utf-8")
            print(markdown, flush=True)
        require(state_hash(model.cpu().state_dict()) == before, "Benchmark changed weights or BatchNorm buffers")
        report.update(status="completed", frozen_backbone_state_sha256=before)
    except BaseException as exc:
        report.update(status="failed_or_interrupted", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        write_json(args.output / "benchmark.json", report)
    return report


if __name__ == "__main__":
    run(parse_args())

"""Compare CPU preprocessing thread counts without constructing or training a model."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def worker(args):
    started_at_utc = timestamp()
    import torch
    import torchvision
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    torch.set_num_threads(args.worker_threads)
    cfg = OmegaConf.load(args.config)
    data_root = args.data_root or Path(str(cfg.dataloaders.path_to_data))
    dataset = torchvision.datasets.ImageFolder(str(data_root / "train"))
    if len(dataset) < args.images:
        raise ValueError(f"Need {args.images} training images; found {len(dataset)}")
    indices = random.Random(42).sample(range(len(dataset)), args.images)
    source_paths = [dataset.samples[index][0] for index in indices]
    decode_started = perf_counter()
    images = [dataset.loader(path) for path in source_paths]
    decode_seconds = perf_counter() - decode_started
    results = {}
    with torch.inference_mode():
        for stage, key in (("train", "train_transform"), ("validation", "eval_transform")):
            transform = instantiate(cfg.dataloaders[key])
            for image in images[:8]:
                probe = transform(image)
                if probe.device.type != "cpu" or tuple(probe.shape) != (3, 224, 224):
                    raise ValueError("This probe requires CPU 3x224x224 preprocessing")
            durations = []
            stage_started_at_utc = timestamp()
            for _ in range(args.repeats):
                random.seed(42)
                torch.manual_seed(42)
                started = perf_counter()
                for start in range(0, len(images), args.batch_size):
                    batch = torch.stack([transform(image) for image in images[start:start + args.batch_size]])
                durations.append(perf_counter() - started)
                del batch
            median = statistics.median(durations)
            results[stage] = {
                "started_at_utc": stage_started_at_utc,
                "finished_at_utc": timestamp(),
                "seconds_per_repeat": durations,
                "median_seconds": median,
                "images_per_second": len(images) / median,
                "pipeline": OmegaConf.to_container(cfg.dataloaders[key], resolve=True),
            }
    return {
        "started_at_utc": started_at_utc,
        "finished_at_utc": timestamp(),
        "threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(),
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "images": len(images),
        "batch_size": args.batch_size,
        "decoded_before_timing_seconds": decode_seconds,
        "selected_paths_sha256": hashlib.sha256("\n".join(source_paths).encode()).hexdigest(),
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--threads", nargs="+", type=int, default=[12, 4, 1])
    parser.add_argument("--images", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker-threads", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not 1 <= args.images <= 2048 or not 1 <= args.batch_size <= 256 or not 1 <= args.repeats <= 5:
        parser.error("Require images 1..2048, batch-size 1..256, repeats 1..5")
    if not 1 <= len(args.threads) <= 8 or any(not 1 <= n <= 64 for n in args.threads):
        parser.error("Choose 1..8 thread counts, each 1..64")
    if args.config is None:
        runs = sorted(Path("outputs/runs").glob("mobilenet_gap99_100_*"))
        configs = sorted(runs[-1].glob("cycle_0/*/config_resolved.yaml")) if runs else []
        if not configs:
            parser.error("No current MobileNet config found; pass --config")
        args.config = configs[-1]
    args.config = args.config.resolve()
    if args.worker_threads is not None:
        print(json.dumps(worker(args)))
        return 0

    output = args.output or Path("outputs/diagnostics") / (
        "input_threads_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + f"_{os.getpid()}.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "started_at_utc": timestamp(),
        "source_config": str(args.config),
        "source_config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
        "measurement": "CPU transforms and stacking of fixed decoded training images",
        "scope": "Preparation only; no model, optimizer, CUDA work or epoch estimate",
        "background_load": "Current server load can affect results",
        "variants": [],
    }
    print("CPU threads | train images/s | validation images/s", flush=True)
    for threads in args.threads:
        child_env = os.environ.copy()
        for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            child_env[key] = str(threads)
        command = [sys.executable, str(Path(__file__).resolve()),
                   "--worker-threads", str(threads), "--config", str(args.config),
                   "--images", str(args.images), "--batch-size", str(args.batch_size),
                   "--repeats", str(args.repeats)]
        if args.data_root is not None:
            command += ["--data-root", str(args.data_root)]
        child = subprocess.run(command, env=child_env, capture_output=True, text=True)
        if child.returncode:
            report["error"] = {"threads": threads, "stderr": child.stderr, "returncode": child.returncode}
            output.write_text(json.dumps(report, indent=2) + "\n")
            print(f"Probe failed; details: {output}", file=sys.stderr)
            return child.returncode
        variant = json.loads(child.stdout)
        report["variants"].append(variant)
        results = variant["results"]
        print(f"{threads:11d} | {results['train']['images_per_second']:14.1f} | "
              f"{results['validation']['images_per_second']:19.1f}", flush=True)
        report["finished_at_utc"] = timestamp()
        output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

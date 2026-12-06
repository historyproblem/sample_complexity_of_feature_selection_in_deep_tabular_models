"""Frozen official TinyImageNet test of one completed physical MobileNet recovery."""
import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F
import yaml
from omegaconf import OmegaConf


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def state_hash(model):
    value = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        value.update(name.encode())
        value.update(str(tensor.dtype).encode())
        value.update(str(tuple(tensor.shape)).encode())
        value.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return value.hexdigest()


def completed_checkpoint(shared, spec):
    cohort = shared / spec["cohort"]
    stage = cohort / "recoveries" / spec["run_id"]
    record = json.loads((stage / "cohort_stage.json").read_text())
    manifest = json.loads((cohort / "cohort_manifest.json").read_text())
    require(record["status"] == "completed" and record["fingerprint"] == manifest["fingerprint"],
            "The requested MobileNet recovery is not completed or belongs to another cohort")
    require(record["result"]["physical_parameters"] == spec["expected_parameters"],
            "Completed MobileNet parameter count differs")
    names = [name for name in record["artifacts"] if name.endswith("/checkpoints/best.pt")]
    require(len(names) == 1, "Expected one validation-selected best.pt")
    checkpoint = (stage / names[0]).resolve()
    require(stage.resolve() in checkpoint.parents and checkpoint.is_file(), "Selected checkpoint missing/outside source")
    require(file_hash(checkpoint) == record["artifacts"][names[0]], "Completed checkpoint bytes changed")
    config = checkpoint.parent.parent / "config_resolved.yaml"
    require(config.is_file(), "Recovery resolved config missing")
    return checkpoint, config, record["result"]


@torch.inference_mode()
def evaluate_frozen(model, loader, device, *, expected_examples=10000, classes=200):
    before = state_hash(model)
    model.to(device).eval()
    total, correct, ce = 0, 0, 0.
    labels, predictions = [], []
    started = time.perf_counter()
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x, y).logits
        require(logits.shape == (len(y), classes) and torch.isfinite(logits).all(), "Invalid frozen test logits")
        loss = F.cross_entropy(logits, y, reduction="sum")
        require(torch.isfinite(loss), "Non-finite test CE")
        prediction = logits.argmax(-1)
        correct += int((prediction == y).sum().item())
        ce += float(loss.item())
        total += len(y)
        labels.extend(y.cpu().tolist())
        predictions.extend(prediction.cpu().tolist())
        if total % 2560 == 0 or total == expected_examples:
            print(f"[mobile-test] {total}/{expected_examples}", flush=True)
    require(total == expected_examples, "Incomplete official TinyImageNet test")
    model.cpu()
    require(state_hash(model) == before, "Test changed weights or BatchNorm buffers")
    return {"accuracy": correct/total, "correct_count": correct, "example_count": total,
            "ce_loss": ce/total, "wall_seconds": time.perf_counter()-started,
            "model_state_hash": before, "model_unchanged": True,
            "ordered_labels_sha256": hashlib.sha256(json.dumps(labels).encode()).hexdigest()}, predictions


def evaluate_one(shared, runtime_root, spec, *, check_only=False):
    checkpoint, config_path, result = completed_checkpoint(shared, spec)
    if check_only:
        print(f"Completed MobileNet checkpoint verified: {checkpoint}; no inference", flush=True)
        return
    output = shared / spec["output"]
    data = shared / spec["data"]
    dataset_metadata = (data / "wnids.txt").read_bytes() + (data / "val/val_annotations.txt").read_bytes()
    identity = {"checkpoint_sha256": file_hash(checkpoint), "config_sha256": file_hash(config_path),
                "evaluator_sha256": file_hash(Path(__file__)),
                "dataset_metadata_sha256": hashlib.sha256(dataset_metadata).hexdigest()}
    report_path = output / "test_result.json"
    if report_path.exists():
        report = json.loads(report_path.read_text())
        require(report["status"] == "completed" and all(report["source"].get(key) == identity[key]
                for key in ("checkpoint_sha256", "config_sha256", "dataset_metadata_sha256")),
                "Saved test belongs to another model/dataset")
        if report["source"].get("evaluator_sha256") == identity["evaluator_sha256"]:
            print(f"[mobile-test] {spec['run_id']}: reused frozen test={report['metrics']['accuracy']:.2%}", flush=True)
            return report
        previous = output / ("test_result_" + report["source"].get("evaluator_sha256", "legacy")[:12] + ".json")
        if not previous.exists():
            previous.write_bytes(report_path.read_bytes())
    # Import ONLY the exact MobileNet implementation in a separate process.
    sys.path.insert(0, str(runtime_root.resolve() / "src"))
    from hydra.utils import instantiate
    from torch.utils.data import DataLoader
    from net_complexity.data.dataloaders import ClassicCVDataloaders, TinyImageNetDataset
    from net_complexity.models.channel_pruning import build_structurally_pruned_model_from_config
    from net_complexity.models.feature_selection import get_gumbel_modules
    config = OmegaConf.load(config_path)
    require(config.channel_pruning.enabled and config.channel_pruning.structural, "Expected a physical recovery model")
    architecture = deepcopy(config)
    architecture.model.backbone.pretrained_weights = None  # All tensors load strictly from best.pt.
    model = build_structurally_pruned_model_from_config(architecture, architecture.channel_pruning)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    require(payload["epoch"] == result["selected_recovery_epoch"], "Best checkpoint epoch differs")
    model.load_state_dict(payload["model_state_dict"], strict=True)
    del payload
    require(sum(p.numel() for p in model.parameters()) == spec["expected_parameters"] and not get_gumbel_modules(model),
            "Frozen topology differs or contains live gates")
    data = shared / spec["data"]
    wnids = sorted((data / "wnids.txt").read_text().split())
    require(len(set(wnids)) == len(wnids) == 200 and config.dataloaders.num_classes == 200, "Expected TinyImageNet200")
    mapping = {name: index for index, name in enumerate(wnids)}
    samples = ClassicCVDataloaders._build_tinyimagenet_val_samples(val_images_root=data/"val/images",
        val_annotations_path=data/"val/val_annotations.txt", class_to_idx=mapping)
    dataset = TinyImageNetDataset(samples, transform=instantiate(config.dataloaders.eval_transform), class_to_idx=mapping)
    require(len(dataset) == 10000, "Expected all10000 official labelled TinyImageNet val images")
    loader = DataLoader(dataset, batch_size=128, shuffle=False, drop_last=False, num_workers=0)
    metrics, predictions = evaluate_frozen(model, loader, "cuda:0")
    require(file_hash(checkpoint) == identity["checkpoint_sha256"], "Test modified source checkpoint")
    report = {"status": "completed", "run_id": spec["run_id"], "source": identity,
        "physical_parameters": spec["expected_parameters"], "validation_accuracy": result["validation_accuracy"],
        "previously_saved_test_accuracy": result["test_accuracy"], "metrics": metrics,
        "dataset": "TinyImageNet200_official_labelled_val", "training_performed": False,
        "bn_recalibration": False, "test_based_selection": False, "accuracy_aggregation": "total_correct/total_examples"}
    output.mkdir(parents=True, exist_ok=True)
    temporary = report_path.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(report, indent=2)+"\n")
    temporary.replace(report_path)
    print(f"[mobile-test] {spec['run_id']}: test={metrics['accuracy']:.2%}; "
          f"validation={result['validation_accuracy']:.2%}; parameters={spec['expected_parameters']:,}; "
          f"previously saved test={result['test_accuracy']:.2%}; results={report_path}", flush=True)
    return report



def discover_completed(shared, spec):
    if spec["protocol"] == "completed_mobilenet_test_v1":
        completed_checkpoint(shared, spec)
        return [spec], []
    require(spec["protocol"] == "completed_mobilenet_tests_v2" and spec["selection"] == "all_completed",
            "Invalid completed MobileNet selection")
    cohort = shared / spec["cohort"]
    manifest = json.loads((cohort / "cohort_manifest.json").read_text())
    selected, skipped = [], []
    for run in manifest["manifest"]["runs"]:
        identifier = run["id"]
        path = cohort / "recoveries" / identifier / "cohort_stage.json"
        record = json.loads(path.read_text()) if path.exists() else {}
        if record.get("status") != "completed":
            skipped.append({"run_id": identifier, "status": record.get("status", "not_started")})
            continue
        job = {**spec, "protocol": "completed_mobilenet_test_v1", "run_id": identifier,
               "expected_parameters": record["result"]["physical_parameters"],
               "output": str(Path(spec["output"]) / identifier)}
        completed_checkpoint(shared, job)  # Verify ALL selected sources before any inference.
        selected.append(job)
    require(bool(selected), "No completed MobileNet recoveries found; no test or ResNet training started")
    return selected, skipped


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared-root", type=Path, required=True)
    parser.add_argument("--runtime-root", type=Path, required=True)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args(argv)
    shared = args.shared_root.resolve()
    spec = yaml.safe_load(args.spec.read_text())
    if not args.check_only:
        require(torch.cuda.is_available(), "CUDA required; no local CPU/MPS test")
    selected, skipped = discover_completed(shared, spec)
    print("[mobile-test] completed models: " + ", ".join(job["run_id"] for job in selected), flush=True)
    for row in skipped:
        print(f"[mobile-test] skip {row['run_id']}: {row['status']}", flush=True)
    reports = [evaluate_one(shared, args.runtime_root, job, check_only=args.check_only) for job in selected]
    if args.check_only:
        return {"status": "checkpoint_checked", "models": len(selected), "skipped": skipped}
    summary = {"status": "completed", "selection": "all_completed_at_start", "models": len(selected),
               "training_performed": False, "bn_recalibration": False, "skipped": skipped, "runs": reports}
    output = shared / spec["output"]
    output.mkdir(parents=True, exist_ok=True)
    path = output / "mobile_test_summary.json"
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(summary, indent=2) + "\n")
    temporary.replace(path)
    print(f"[mobile-test] completed {len(selected)} model tests; summary={path}", flush=True)
    return summary


if __name__ == "__main__":
    main()

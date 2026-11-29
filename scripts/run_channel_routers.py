"""Compare input-conditioned ResNet-50 masks on CIFAR-10 (60 search + 90 recovery)."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from omegaconf import OmegaConf

from net_complexity.training.one_shot_pruning_config import compose_config, validate_config


CONFIG = "experiment/pruning_v3/resnet50_channel_routers"
SCOPES = ("mask", "block", "model", "free")
DEFAULT_OUTPUT = ROOT / "outputs/runs/resnet50_channel_routers"


def configure(scope, batches, reference):
    overrides = [("model.backbone.channel_router=null" if scope == "free"
                  else f"model.backbone.channel_router.scope={scope}")]
    if scope != "free" and batches is not None:
        overrides.append(f"model.backbone.channel_router.calibration_batches={batches}")
    config = compose_config(CONFIG, overrides, dense_source=reference)
    validate_config(config)
    return config


def evaluate_three(run_dir, config):
    import torch
    from hydra.utils import instantiate
    from evaluate_one_shot_pruning_test import prepare_branches
    from evaluate_pruning_test import build_test_loader, evaluate_fixed
    from net_complexity.models.channel_routers import RoutedResNet, RouterUsage
    from net_complexity.models.pruning_budget import gates
    from net_complexity.training.pruning_audit import build_structural
    from net_complexity.training.pruning_measurement import state_hash, write_json
    from net_complexity.training.pruning_resume import validate_epoch_eval_checkpoint

    # Resolve all three predictors and their common selection before opening test.
    [(recovered, final)] = prepare_branches(run_dir)
    selection = json.loads((run_dir / "selection.json").read_text())
    payload = torch.load(run_dir / "selected_checkpoint.pt", map_location="cpu", weights_only=True)
    full = instantiate(config.model)
    full.load_state_dict(payload["model_state_dict"], strict=True)
    validate_epoch_eval_checkpoint(payload, full)
    del payload
    compact = build_structural(config, full, selection["pruning_mask"])
    diagnostics = json.loads((run_dir / "export_only/diagnostics.json").read_text())
    if state_hash(compact.state_dict()) != diagnostics["physical_state_hash_before_bn_calibration"]:
        raise ValueError("Rebuilt pre-recovery model differs from the original export before BN calibration")

    loader, info = build_test_loader(config.dataloaders.path_to_data, config.dataloaders.batch_size,
                                     config.dataloaders.num_workers, config.device)
    rows = []
    for stage, model in (("full_gated", full), ("compact_before_bn", compact), ("compact_recovered", recovered)):
        model.to(config.device).eval()
        usage = RouterUsage(model.backbone) if isinstance(model.backbone, RoutedResNet) else None
        metrics, _ = evaluate_fixed(model, loader, config.device, job=stage,
                                    batch_observer=usage.observe if usage is not None else None)
        active = None
        if usage is not None:
            active = usage.active_fraction()
        elif stage == "full_gated":
            decisions = torch.cat([g.get_hard_gate_decisions() for g in gates(model).values()])
            active = float(decisions.float().mean())
        rows.append({"stage": stage, "selected_search_epoch": selection["selected_epoch"],
                     "recovery_epoch": final["selected_final_epoch"] if stage == "compact_recovered" else 0,
                     "stored_parameters": sum(p.numel() for p in model.parameters()),
                     "active_channel_fraction": active, "test_accuracy": metrics["accuracy"],
                     "correct": metrics["correct_count"], "examples": metrics["example_count"]})
    report = {"dataset": info, "selected_checkpoint_hash": final["selected_checkpoint_hash"],
              "recovery_state_hash": final["model_state_hash"], "mask_hash": final["mask_hash"], "rows": rows}
    write_json(run_dir / "router_test_results.json", report)
    return rows


def write_summary(output):
    rows = []
    for scope in SCOPES:
        report = output / scope / "router_test_results.json"
        if report.exists():
            rows.extend({"scope": scope, **row} for row in json.loads(report.read_text())["rows"])
    tmp = output / "comparison.csv.tmp"
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(output / "comparison.csv")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scopes", choices=SCOPES, nargs="+", default=list(SCOPES[:3]))
    parser.add_argument("--calibration-batches", type=int, help="First N fixed validation batches (default: all)")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--dense-source", type=Path, help="Existing matching zero-epoch initializer and reference")
    parser.add_argument("--reference-archive", type=Path,
                        default=ROOT / "epoch_split_dense_reference_seed42_fresh_upload.tar.gz")
    parser.add_argument("--test-only", action="store_true", help="Evaluate finalized runs without training")
    parser.add_argument("--dry-run", action="store_true", help="Resolve recipes without data or training")
    args = parser.parse_args(argv)
    if len(set(args.scopes)) != len(args.scopes) or (args.calibration_batches is not None and args.calibration_batches < 1):
        parser.error("Choose unique scopes and a positive validation batch limit")
    output = args.output.resolve()
    if args.dry_run:
        for scope in args.scopes:
            cfg = configure(scope, args.calibration_batches, args.dense_source)
            print(f"{scope}: {cfg.one_shot.search_epochs}+{cfg.one_shot.final_epochs}, "
                  f"router={cfg.model.backbone.channel_router}, output={output / scope}")
        return

    from run_stochastic_st_followup import queue_lock
    from run_stochastic_st_full4 import DEFAULT_CONFIG as REFERENCE_STUDY, prepare_reference
    from net_complexity.training.one_shot_pruning import run_one_shot_pruning

    output.mkdir(parents=True, exist_ok=True)
    with queue_lock(output):
        reference = args.dense_source
        if not args.test_only:
            study = OmegaConf.load(REFERENCE_STUDY)
            reference = prepare_reference(study, args)
        for scope in args.scopes:
            run_dir = output / scope
            if not run_dir.exists():
                if args.test_only:
                    raise FileNotFoundError(f"No completed run at {run_dir}")
                config = configure(scope, args.calibration_batches, reference)
                run_one_shot_pruning(config, run_dir, bounded_checkpoints=True, keep_epoch_checkpoints=False)
            else:
                state_file = run_dir / "one_shot_state.json"
                if not state_file.is_file() or json.loads(state_file.read_text())["status"] != "completed":
                    raise ValueError(f"Incomplete run at {run_dir}. Preserve it and choose a new --output for a fresh run.")
                config = OmegaConf.load(run_dir / "resolved_config.yaml")
                saved = OmegaConf.select(config, "model.backbone.channel_router.scope", default="free")
                if (saved or "free") != scope:
                    raise ValueError(f"Stored router scope differs at {run_dir}")
                if not args.test_only and config != configure(scope, args.calibration_batches, reference):
                    raise ValueError(f"Existing run has a different recipe at {run_dir}")
            previous = run_dir / "router_test_results.json"
            if previous.is_file() and not args.test_only:
                report = json.loads(previous.read_text())
                selection = json.loads((run_dir / "selection.json").read_text())
                recovered = json.loads((run_dir / "inherited/branch_state.json").read_text())
                if (report["selected_checkpoint_hash"] != selection["selected_checkpoint_hash"]
                        or report["mask_hash"] != selection["mask_hash"]
                        or report["recovery_state_hash"] != recovered["model_state_hash"]):
                    raise ValueError(f"Saved test results belong to another checkpoint at {run_dir}")
                rows = report["rows"]
            else:
                rows = evaluate_three(run_dir, config)
            write_summary(output)
            for row in rows:
                print(f"{scope} {row['stage']}: {row['test_accuracy']:.2%}, {row['stored_parameters']:,} parameters")


if __name__ == "__main__":
    main()

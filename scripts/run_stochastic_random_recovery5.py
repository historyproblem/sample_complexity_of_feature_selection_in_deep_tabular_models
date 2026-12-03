"""E5: five random-channel recoveries from frozen searches; never train search."""
from __future__ import annotations

import argparse
from copy import deepcopy
import csv
import json
import math
from pathlib import Path
import re
import sys
import traceback

import torch
import yaml
from hydra.utils import instantiate
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import run_stochastic_st_followup as queue
from run_stochastic_st_full4 import prepare_reference, REFERENCE_ARCHIVE
from pruning_recovery_matrix import SOURCE_FILES, canonical, digest, object_hash, read_json, require, write_json
from stochastic_pruning_test import DeploymentTests
from net_complexity.training.one_shot_pruning_config import compose_config, validate_config, validate_inputs
from net_complexity.training.one_shot_progress import progress_profile, progress_style
from net_complexity.training.pruning_measurement import deployment_cost, isolated_diagnostic_rng, mask_hash, state_hash

PROTOCOL = "pruning_v3_stochastic_st_random_recovery5_v1"
DEFAULT_CONFIG = ROOT / "configs/experiment/pruning_v3/stochastic_st_random_recovery5.yaml"


def load_study(path):
    study = yaml.safe_load(Path(path).read_text())
    fields = {"protocol", "config", "reference_output", "output", "seed", "random_mask_seed", "architectures",
              "reference_sha256", "initializer_model_state_hash", "split_indices_hash"}
    require(set(study) == fields and study["protocol"] == PROTOCOL, "Invalid random-only study")
    require(study["config"] == "experiment/pruning_v3/stochastic_st_random"
            and study["seed"] == study["random_mask_seed"] == 42, "Preserve the random-only recipe and seed42")
    require(len(study["architectures"]) == 5, "Exactly five existing search sources required")
    ids, sizes = set(), set()
    for row in study["architectures"]:
        require(set(row) == {"id", "source", "soft_drop", "hard_drop", "expected_parameters", "selected_epoch",
                             "selected_checkpoint_sha256_prefix", "control_test_accuracy"}, "Unexpected source settings")
        require(re.fullmatch(r"[A-Za-z0-9_-]+", row["id"]) and row["id"] not in ids, "Duplicate/invalid source ID")
        source = Path(row["source"])
        require(not source.is_absolute() and ".." not in source.parts and source.parts[:2] == ("outputs", "runs")
                and source.parts[-2:] == ("internal", "search"), "Sources must name original internal/search folders")
        require(type(row["expected_parameters"]) is int and row["expected_parameters"] > 0
                and row["expected_parameters"] not in sizes, "Expected five distinct measured sizes")
        require(type(row["selected_epoch"]) is int and 31 <= row["selected_epoch"] <= 60
                and re.fullmatch(r"[a-f0-9]{16}", row["selected_checkpoint_sha256_prefix"]), "Invalid source epoch/hash pin")
        require(0 <= row["soft_drop"] < row["hard_drop"] <= 1
                and 0 <= row["control_test_accuracy"] <= 1, "Invalid source thresholds/metric pin")
        ids.add(row["id"]); sizes.add(row["expected_parameters"])
    require(set(study["reference_sha256"]) == {"history_path", "state_path", "config_path", "initializer_path"},
            "All reference files must be pinned")
    require(all(re.fullmatch(r"[a-f0-9]{64}", value) for value in (
        *study["reference_sha256"].values(), study["initializer_model_state_hash"], study["split_indices_hash"])),
        "Invalid reference/initializer/split hash")
    return study


def configured(study, row, args):
    cfg = compose_config(study["config"], [
        f"training_arguments.adaptive_lambda.soft_drop={row['soft_drop']}",
        f"training_arguments.adaptive_lambda.hard_drop={row['hard_drop']}",
    ], dense_source=Path(args.dense_source or ROOT / study["reference_output"]).resolve())
    if args.device:
        cfg.device = args.device
    validate_config(cfg)
    require(list(cfg.one_shot.branches) == ["random"] and cfg.one_shot.random_mask_seed == 42,
            "Only random-channel inherited recovery is allowed")
    return cfg


def check_source_presence(study, args):
    output = Path(args.output or ROOT / study["output"]).resolve()
    missing = []
    for row in study["architectures"]:
        source = (ROOT / row["source"]).resolve()
        require(output != source and output not in source.parents and source not in output.parents,
                "Output overlaps an immutable source")
        control = source.parent / "recovery"
        required = [source / name for name in SOURCE_FILES]
        required += [control / "resolved_config.yaml", control / "one_shot_state.json",
                     control / "inherited/branch_state.json", control / "inherited/deployment.pt",
                     source.parents[2] / "test_evaluation/test_summary.json"]
        missing.extend(str(path) for path in required if not path.is_file())
    if missing:
        raise FileNotFoundError("All five original searches and learned controls are required before training:\n"
            + "\n".join(missing) + "\nNo search or recovery has started. Restore original folders; no substitute search will run.")


def review_control(source, cfg, review, row):
    root = source.parent / "recovery"
    expected = deepcopy(cfg); expected.one_shot.branches = ["inherited", "scratch"]
    require(canonical(OmegaConf.load(root / "resolved_config.yaml")) == canonical(expected), "Learned-control recipe differs")
    state = read_json(root / "one_shot_state.json")
    require(state["status"] == "completed", "Learned control's original pair is incomplete")
    branch = state["branches"]["inherited"]
    require(branch == read_json(root / "inherited/branch_state.json")
            and branch["initialization"] == "selected_surviving_state"
            and branch["ledger"]["global_training_epoch"] == 150
            and branch["ledger"]["search_epochs_consumed"] == 60
            and branch["final_training_epochs_executed"] == 90, "Invalid learned-control identity or budget")
    require(branch["selected_checkpoint_hash"] == review["files"]["selected_checkpoint.pt"]
            and branch["mask_hash"] == review["mask_hash"]
            and branch["final_cost"]["physical_total_parameters"] == review["physical_parameters"],
            "Learned control belongs to another selected search or architecture")
    summary_path = source.parents[2] / "test_evaluation/test_summary.json"
    summary = read_json(summary_path)
    matches = [r for r in summary["runs"] if r["job"] == source.parents[1].name + "__inherited"]
    require(len(matches) == 1, "Missing/duplicate learned-control official test")
    record = matches[0]; metrics = record["test"]
    require(metrics["example_count"] == 10000 and 0 <= metrics["correct_count"] <= 10000
            and math.isclose(metrics["accuracy"], metrics["correct_count"] / 10000, abs_tol=1e-12)
            and math.isclose(metrics["accuracy"], row["control_test_accuracy"], rel_tol=0, abs_tol=1e-12),
            "Learned-control official-test metric differs from the frozen source")
    checkpoint = root / "inherited/deployment.pt"
    require(digest(checkpoint) == record["checkpoint_sha256"], "Learned-control deployment changed")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    require(payload["selected_checkpoint_hash"] == review["files"]["selected_checkpoint.pt"]
            and payload["mask_hash"] == record["mask_hash"] == review["mask_hash"]
            and state_hash(payload["model_state_dict"]) == record["model_state_hash"] == branch["model_state_hash"],
            "Learned-control tensor/source identity differs")
    prediction_name = Path(record["predictions"])
    require(prediction_name.name == str(prediction_name) and prediction_name.suffix == ".npz", "Invalid prediction artifact name")
    predictions = summary_path.parent / prediction_name
    require(predictions.is_file() and digest(predictions) == record["predictions_sha256"], "Learned-control predictions changed")
    return {"record": record, "summary_sha256": digest(summary_path), "checkpoint_sha256": digest(checkpoint)}


def prepare_random(source, cfg, review, *, image_shape=(3, 32, 32)):
    """Verify actual random tensor slicing/geometry on CPU before any training."""
    from net_complexity.training.pruning_ablations import build_ablation_branches
    checkpoint = torch.load(source / "selected_checkpoint.pt", map_location="cpu", weights_only=True)
    selection = read_json(source / "selection.json")
    with isolated_diagnostic_rng():
        carrier = instantiate(cfg.model).cpu()
        carrier.load_state_dict(checkpoint["model_state_dict"], strict=True)
        models, initial = build_ablation_branches(cfg, carrier, selection["pruning_mask"], {
            "selected_model_state_hash": review["selected_model_state_hash"], "mask_hash": review["mask_hash"]})
        costs = {name: deployment_cost(model, image_shape=image_shape) for name, model in models.items()}
    require(set(models) == {"inherited", "random"}, "Unexpected recovery initialization models")
    require(costs["inherited"] == costs["random"]
            and costs["random"]["physical_total_parameters"] == review["physical_parameters"]
            and costs["random"]["conv_linear_macs_per_image"] == review["macs_per_image"], "Matched widths/Params/MACs differ")
    result = initial["random"]
    result["mask_hash"] = mask_hash(result["pruning_mask"])
    require(result["mask_hash"] != review["mask_hash"], "Random identities unexpectedly equal the learned mask")
    return result


def check_completed(path, cfg, review, expected):
    state = read_json(path / "one_shot_state.json")
    require(state["status"] == "completed" and set(state["branches"]) == {"random"},
            "Partial/foreign recovery retained; refusing another 90 epochs")
    require(canonical(OmegaConf.load(path / "resolved_config.yaml")) == canonical(cfg), "Completed random recipe differs")
    require(digest(path / "selected_checkpoint.pt") == review["files"]["selected_checkpoint.pt"], "Recovery source changed")
    branch = state["branches"]["random"]
    require(branch["status"] in {"completed", "infeasible"}
            and branch["ledger"]["global_training_epoch"] == 150 and branch["ledger"]["search_epochs_consumed"] == 60
            and branch["final_training_epochs_executed"] == 90, "Incomplete random recovery budget")
    require(branch["source_learned_mask_hash"] == review["mask_hash"]
            and branch["mask_hash"] == expected["mask_hash"] == mask_hash(branch["pruning_mask"])
            and branch["pre_bn_calibration_state_hash"] == expected["initialization_state_hash"]
            and branch["architecture_hash"] == expected["architecture_hash"], "Random mask/tensor initialization changed")
    require(branch["initialization"] == "selected_surviving_state"
            and branch["random_mask_seed"] == 42 and branch["training_initializer_verified"] is True
            and branch["optimizer_state_initialization"] == "fresh"
            and branch["scheduler_state_initialization"] == "fresh_final_stage_cosine"
            and branch["bn_calibration"]["batches"] == 200
            and state["stages"]["random"]["stage_metadata"]["held_controller_state"] is not None,
            "Random recovery initialization or held controller differs")
    require(branch["final_cost"]["physical_total_parameters"] == review["physical_parameters"]
            and branch["final_cost"]["conv_linear_macs_per_image"] == review["macs_per_image"], "Random physical cost changed")
    require(branch == read_json(path / "random/branch_state.json")
            and (path / "random/initial_state.pt").is_file() and (path / "random/deployment.pt").is_file(), "Incomplete random deployment")
    return branch


def preflight(study, args):
    check_source_presence(study, args)
    output = Path(args.output or ROOT / study["output"]).resolve()
    cells = []
    for row in study["architectures"]:
        cfg = configured(study, row, args)
        source = (ROOT / row["source"]).resolve()
        source_cfg = deepcopy(cfg); source_cfg.one_shot.branches = ["inherited", "scratch"]
        review = queue.review_source(source, source_cfg, study, row, from_old_queue=False)
        control = review_control(source, cfg, review, row)
        random = prepare_random(source, cfg, review)
        target = output / row["id"] / "internal/recovery"
        completed = check_completed(target, cfg, review, random) if target.exists() else None
        cells.append(dict(row=row, config=cfg, source=source, output=target, review=review,
                          control=control, random=random, completed=completed))
    inputs = validate_inputs(cells[0]["config"])
    require(inputs["sha256"] == study["reference_sha256"]
            and inputs["initializer_model_state_hash"] == study["initializer_model_state_hash"], "Reference changed")
    return output, cells


def write_comparison(output, receipt, report):
    rows = []
    measured = {r["architecture"]: r for r in report["runs"]}
    for profile in sorted(receipt, key=lambda key: receipt[key]["review"]["physical_parameters"]):
        source = receipt[profile]
        result = measured.get(profile)
        learned = source["control"]["record"]["test"]["accuracy"]
        random = result["test"]["accuracy"] if result else None
        rows.append({"id": profile, "parameters": source["review"]["physical_parameters"],
                     "conv_linear_macs_per_image": source["review"]["macs_per_image"],
                     "learned_test_accuracy": learned, "random_test_accuracy": random,
                     "learned_minus_random_pp": round(100 * (learned - random), 10) if random is not None else None,
                     "status": "completed" if result else "pending", "comparison_scope": "exploratory"})
    with (output / "random_channel_comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    write_json(output / "random_channel_comparison.json", rows)


def execute(study, args):
    output = Path(args.output or ROOT / study["output"]).resolve()
    plan = {"new_searches": 0, "new_recoveries": 5, "new_training_epochs": 450,
            "recovery_branches": ["random"], "per_model_attributed_epochs": 150,
            "official_test_after_each_recovery": True, "source_profiles": [r["id"] for r in study["architectures"]]}
    if args.dry_run:
        print(json.dumps(plan, indent=2)); return plan
    if args.stage == "test":
        receipt = read_json(output / "source_receipt.json")
        tester = DeploymentTests(output, list(receipt), args.device, branches=("random",))
        for profile in receipt:
            require(read_json(output / profile / "internal/recovery/one_shot_state.json")["status"] == "completed", "Incomplete recovery")
        for profile in receipt:
            tester.existing(output / profile / "internal/recovery")
            write_comparison(output, receipt, tester.report)
        return tester.finish()
    output, cells = preflight(study, args)
    if args.stage == "inspect":
        for cell in cells:
            print(f"[source] {cell['row']['id']}: parameters={cell['review']['physical_parameters']:,}; "
                  f"epoch={cell['review']['selected_epoch']}; random mask/tensors/Params/MACs verified")
        return plan
    output.mkdir(parents=True, exist_ok=True)
    with queue.queue_lock(output):
        manifest = output / "random_recovery_study.json"
        receipt = {c["row"]["id"]: {k: c[k] for k in ("review", "control", "random")} for c in cells}
        require(not manifest.exists() or read_json(manifest) == study, "Study changed after training")
        receipt_path = output / "source_receipt.json"
        require(not receipt_path.exists() or read_json(receipt_path) == receipt, "Frozen sources changed")
        write_json(manifest, study); write_json(receipt_path, receipt)
        tester = DeploymentTests(output, list(receipt), args.device, branches=("random",))
        write_comparison(output, receipt, tester.report)
        from net_complexity.training.one_shot_pruning import run_one_shot_pruning
        for cell in cells:
            profile, cfg = cell["row"]["id"], cell["config"]
            if cell["completed"] is not None:
                tester.existing(cell["output"])
            else:
                # Check source bytes again after earlier profiles may have run for hours.
                require(all(digest(cell["source"] / name) == value for name, value in cell["review"]["files"].items()),
                        "Original search changed after all-source preflight")
                observer = tester.callback(cfg)

                def completed(model, branch, path):
                    observer(model, branch, path)
                    write_comparison(output, receipt, tester.report)

                print(f"[recovery-only] {profile}: random channels, trained source weights, 90 epochs; search=0", flush=True)
                with progress_profile(profile):
                    run_one_shot_pruning(cfg, cell["output"], reuse_search_from=cell["source"],
                        bounded_checkpoints=True, keep_epoch_checkpoints=False, frozen_deployment_callback=completed)
                check_completed(cell["output"], cfg, cell["review"], cell["random"])
            write_comparison(output, receipt, tester.report)
        return tester.finish()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--stage", choices=("run", "inspect", "test"), default="run")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device")
    parser.add_argument("--dense-source", type=Path)
    parser.add_argument("--reference-archive", type=Path, default=ROOT / REFERENCE_ARCHIVE)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--verbose-progress", action="store_true")
    args = parser.parse_args(argv)
    try:
        study = load_study(args.config)
        with progress_style(heartbeat_seconds=15 if args.verbose_progress else 120, detailed_epochs=args.verbose_progress):
            if not args.dry_run and args.stage != "test":
                check_source_presence(study, args)
                prepare_reference(study, args)
            if not args.dry_run:
                print(f"[runtime] torch_cpu_threads={torch.get_num_threads()}; interop={torch.get_num_interop_threads()}; "
                      f"console_progress={'verbose' if args.verbose_progress else 'compact'}; timestamps=off", flush=True)
            return execute(study, args)
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        traceback.print_exc()
        parser.exit(2, f"Random-only recovery blocked: {exc}\n")


if __name__ == "__main__":
    main()

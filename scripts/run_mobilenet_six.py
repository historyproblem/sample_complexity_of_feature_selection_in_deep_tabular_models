"""MobileNet search/recovery cohorts with reusable stages and no size gates."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from prepare_mobilenet_reference import import_reference, sha256_file, validate_existing

DEFAULT_CONFIG = ROOT / "configs/mobilenet_six_handoff.json"
CODE_FILES = (
    "scripts/run_mobilenet_six.py", "scripts/prepare_mobilenet_reference.py",
    "src/net_complexity/training/cyclic_channel_pruning.py",
    "src/net_complexity/training/engine.py", "src/net_complexity/training/adaptive_lambda.py",
    "src/net_complexity/training/run_history.py", "src/net_complexity/training/pruning_measurement.py",
    "src/net_complexity/models/channel_pruning.py", "src/net_complexity/models/mobilenet_v2.py",
    "src/net_complexity/models/pruned_mobilenet_v2.py", "src/net_complexity/models/feature_selection.py",
    "src/net_complexity/data/dataloaders.py", "src/net_complexity/metrics/_channel_prob.py",
)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_manifest(path=DEFAULT_CONFIG):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data["version"] == 3:
        from mobilenet_lambda_pairs import expand_pairs
        return expand_pairs(data)
    require(set(data) == {"version", "experiment", "output", "data", "reference_archive",
                          "common", "searches", "runs"}, "Unknown or missing cohort fields")
    if data["version"] == 2:
        return validate_eight_manifest(data)
    require(data["version"] == 1 and data["experiment"] == "mobilenetv2_single_pass_weight_handoff",
            "Unsupported cohort version or base experiment")
    common = data["common"]
    require(set(common) == {"seed", "soft_drop", "hard_drop", "gate_threshold", "mask_threshold", "bn_batches"},
            "Unknown common settings")
    require(common["gate_threshold"] == common["mask_threshold"] == 0.9, "Both thresholds must be0.9")
    require(0 <= common["soft_drop"] < common["hard_drop"] < 1, "Invalid accuracy band")
    require(type(common["bn_batches"]) is int and common["bn_batches"] > 0, "Invalid BN batch count")
    searches = data["searches"]
    require(len(searches) == 4 and len({item["id"] for item in searches}) == 4, "Expected four distinct searches")
    for item in searches:
        require(set(item) == {"id", "lambda_init", "search_epochs", "recovery_epochs", "warmup_epochs"},
                "Unknown search settings")
        require(item["id"] and Path(item["id"]).name == item["id"], "Search id must be a plain name")
        require(math.isfinite(item["lambda_init"]) and 0 < item["lambda_init"] < 10, "Invalid initial lambda")
        require((item["search_epochs"], item["recovery_epochs"]) in {(30, 15), (20, 25)}, "Unsupported phase split")
        require(item["warmup_epochs"] == round(item["search_epochs"] / 3), "Warmup must follow the search horizon")
    require(len({(s["lambda_init"], s["search_epochs"]) for s in searches}) == 4, "Duplicate search configuration")
    runs = data["runs"]
    require(len(runs) == 6 and len({item["id"] for item in runs}) == 6, "Expected six distinct recoveries")
    ids = {item["id"] for item in searches}
    for item in runs:
        require(set(item) == {"id", "search", "bn"}, "Unknown recovery settings")
        require(item["id"] and Path(item["id"]).name == item["id"], "Recovery id must be a plain name")
        require(item["search"] in ids and type(item["bn"]) is bool, "Invalid recovery source or BN flag")
    require(len({(r["search"], r["bn"]) for r in runs}) == 6, "Duplicate recovery branch")
    require({r["search"] for r in runs} == ids, "Each search needs a recovery")
    return data


def validate_eight_manifest(data):
    require(data["experiment"] == "mobilenetv2_single_pass_weight_handoff_aggressive",
            "Eight-run cohort requires the ResNet-style aggressive profile")
    common = data["common"]
    require(set(common) == {"seed", "gate_threshold", "mask_threshold", "bn_batches", "lambda_max"},
            "Unknown eight-run common settings")
    require(common["gate_threshold"] == common["mask_threshold"] == 0.5,
            "Eight-run thresholds must be0.5")
    require(type(common["bn_batches"]) is int and common["bn_batches"] > 0, "Invalid BN batch count")
    require(common["lambda_max"] == 80, "Eight-run lambda cutoff must be80")
    searches, runs = data["searches"], data["runs"]
    require(len(searches) == len(runs) == 8, "Expected eight independent search/recovery pairs")
    for spec in searches:
        require(set(spec) == {"id", "lambda_init", "search_epochs", "recovery_epochs", "warmup_epochs",
                              "soft_drop", "hard_drop", "auto_log_step_epoch_fraction"}, "Unknown search settings")
        require(spec["id"] not in {"", ".", ".."} and Path(spec["id"]).name == spec["id"], "Invalid search id")
        require(math.isfinite(spec["lambda_init"]) and 0 < spec["lambda_init"] < 10, "Invalid initial lambda")
        require((spec["search_epochs"], spec["recovery_epochs"]) == (30, 15), "Expected30+15epochs")
        require(type(spec["warmup_epochs"]) is int and 0 <= spec["warmup_epochs"] < 30, "Invalid warmup")
        require(0 <= spec["soft_drop"] < spec["hard_drop"] <= 1, "Invalid accuracy band")
        fraction = spec["auto_log_step_epoch_fraction"]
        require(math.isfinite(fraction) and 0 < fraction <= 1
                and math.floor(30 * fraction - spec["warmup_epochs"]) > 0, "Invalid auto-step horizon")
    ids = {spec["id"] for spec in searches}
    require(len(ids) == 8, "Duplicate search id")
    signatures = {tuple(spec[key] for key in ("lambda_init", "soft_drop", "hard_drop", "warmup_epochs",
                                              "auto_log_step_epoch_fraction")) for spec in searches}
    require(len(signatures) == 8, "Duplicate search configuration")
    for run in runs:
        require(set(run) == {"id", "search", "bn"}, "Unknown recovery settings")
        require(run["id"] not in {"", ".", ".."} and Path(run["id"]).name == run["id"], "Invalid recovery id")
        require(run["search"] in ids and type(run["bn"]) is bool, "Invalid recovery source or BN flag")
    require(len({run["id"] for run in runs}) == 8 and {run["search"] for run in runs} == ids,
            "Each of the eight independent searches needs one recovery")
    return data


def build_plan(manifest, *, output=None, data_root=None, reference=None, device="cuda:0", repo_root=ROOT):
    manifest = deepcopy(manifest)
    output = Path(output or repo_root / manifest["output"]).resolve()
    data_root = Path(data_root or repo_root / manifest["data"]).resolve()
    files = CODE_FILES + (("scripts/run_mobilenet_eight.py",) if manifest["version"] == 2 else ())
    if manifest["version"] == 3:
        files += ("scripts/mobilenet_lambda_pairs.py", "scripts/prepare_uploaded_tinyimagenet.py")
    code = {name: sha256_file(repo_root / name) for name in files}
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_root, text=True).strip()
    identity = {"manifest": manifest, "code": code, "reference": reference,
                "output": str(output), "data": str(data_root), "device": device, "commit": commit}
    return {**identity, "fingerprint": digest(identity)}


def compose_configs(plan):
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    manifest, common = plan["manifest"], plan["manifest"]["common"]
    specs = {item["id"]: item for item in manifest["searches"]}
    configs = {"search": {}, "recovery": {}}
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base=None):
        for kind, items in (("search", manifest["searches"]), ("recovery", manifest["runs"])):
            for item in items:
                spec = item if kind == "search" else specs[item["search"]]
                overrides = [
                    "experiment=" + manifest["experiment"],
                    f"seed={common['seed']}", f"device={plan['device']}",
                    f"model.lambda_coef={spec['lambda_init']}",
                    "model.gumbel_init_mode=" + ("paper_resnet50" if manifest["version"] == 2 else "paper"),
                    f"model.backbone.block.gate_threshold={common['gate_threshold']}",
                    f"cyclic_channel_pruning.g_prob_threshold={common['mask_threshold']}",
                    "cyclic_channel_pruning.weight_handoff.checkpoint_name=last.pt",
                    f"cyclic_channel_pruning.gumbel_epochs={spec['search_epochs']}",
                    f"cyclic_channel_pruning.recovery_epochs={spec['recovery_epochs']}",
                    f"cyclic_channel_pruning.final_epochs={spec['recovery_epochs']}",
                    f"training_arguments.num_epochs={spec['search_epochs']}",
                    f"scheduler.T_max={spec['search_epochs']}",
                    f"training_arguments.adaptive_lambda.warmup_epochs={spec['warmup_epochs']}",
                    f"training_arguments.adaptive_lambda.soft_drop={spec.get('soft_drop', common.get('soft_drop'))}",
                    f"training_arguments.adaptive_lambda.hard_drop={spec.get('hard_drop', common.get('hard_drop'))}",
                    "training_arguments.adaptive_lambda.baseline_history_dir=" + json.dumps(str(Path(plan["output"]) / "reference")),
                    "dataloaders.path_to_data=" + json.dumps(plan["data"]),
                    f"dataloaders.seed={common['seed']}", f"dataloaders.loader_seed={common['seed']}",
                    "mlflow.enabled=false", "run_history.use_hydra_output_dir=false",
                    "cyclic_channel_pruning.recovery_batchnorm_recalibration.enabled=" + str(item.get("bn", False)).lower(),
                    f"cyclic_channel_pruning.recovery_batchnorm_recalibration.num_batches={common['bn_batches']}",
                ]
                if manifest["version"] == 2:
                    overrides += [
                        f"training_arguments.adaptive_lambda.lambda_max={common['lambda_max']}",
                        f"training_arguments.adaptive_lambda.auto_log_step_epoch_fraction={spec['auto_log_step_epoch_fraction']}",
                    ]
                if manifest["version"] == 3:
                    accelerated = spec["mode"] == "accelerated"
                    overrides += [
                        f"training_arguments.adaptive_lambda.log_step_init={common['log_step_init']}",
                        f"training_arguments.adaptive_lambda.adaptive_log_step_enabled={str(accelerated).lower()}",
                    ]
                cfg = compose(config_name="cyclic_channel_train", overrides=overrides)
                cfg.run_history.run_name = cfg.mlflow.run_name = item["id"]
                configs[kind][item["id"]] = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    if manifest["version"] == 3:
        from mobilenet_lambda_pairs import verify_pair_configs
        verify_pair_configs(plan, configs)
    return configs


def bind_configurations(plan, configs):
    from omegaconf import OmegaConf

    result = {key: value for key, value in plan.items()
              if key not in {"fingerprint", "configurations_sha256"}}
    data = {kind: {name: OmegaConf.to_container(cfg, resolve=True) for name, cfg in mapping.items()}
            for kind, mapping in configs.items()}
    result["configurations_sha256"] = digest(data)
    return {**result, "fingerprint": digest(result)}


def environment_preflight(plan):
    import torch
    import torchvision

    data = Path(plan["data"])
    for relative in ("wnids.txt", "train", "val/images", "val/val_annotations.txt"):
        require((data / relative).exists(), f"TinyImageNet is missing: {data / relative}")
    classes = (data / "wnids.txt").read_text(encoding="utf-8").split()
    require(len(classes) == len(set(classes)) == 200, "TinyImageNet must contain200 distinct classes")
    for name in classes:
        directory = data / "train" / name / "images"
        require(directory.is_dir() and any(directory.iterdir()), f"Missing training images: {directory}")
    if plan["device"].startswith("cuda"):
        require(torch.cuda.is_available(), "CUDA unavailable; refusing silent CPU training")
        capability = torch.cuda.get_device_capability(torch.device(plan["device"]))
        architecture = f"sm_{capability[0]}{capability[1]}"
        if capability == (7, 0):
            require(architecture in torch.cuda.get_arch_list(), f"PyTorch wheel does not support V100/{architecture}")
    return {"torch": str(torch.__version__), "torchvision": str(torchvision.__version__),
            "device": plan["device"], "data": str(data)}


@contextmanager
def exclusive_output(output):
    import fcntl

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".launcher.lock").open("a+") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another cohort runner owns this output directory") from exc
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def initialize_plan(plan):
    root = Path(plan["output"])
    root.mkdir(parents=True, exist_ok=True)
    path = root / "cohort_manifest.json"
    if path.exists():
        require(json.loads(path.read_text())["fingerprint"] == plan["fingerprint"],
                "Cohort code/config/reference changed; use a new output directory")
    else:
        require(not (root / "searches").exists() and not (root / "recoveries").exists(),
                "Unidentified existing training outputs; refusing to overwrite")
        write_json(path, plan)


def stage_directory(plan, kind, identifier):
    return Path(plan["output"]) / ("searches" if kind == "search" else "recoveries") / identifier


def existing_stage(plan, kind, identifier):
    directory = stage_directory(plan, kind, identifier)
    if not directory.exists():
        return None
    receipt = directory / "cohort_stage.json"
    require(receipt.is_file(), f"Partial/foreign stage: {directory}; no automatic refit")
    data = json.loads(receipt.read_text())
    require(data.get("status") == "completed" and data.get("fingerprint") == plan["fingerprint"],
            f"Partial or changed stage: {directory}; no automatic refit")
    for name, expected in data["artifacts"].items():
        path = (directory / name).resolve()
        require(directory.resolve() in path.parents and path.is_file(), f"Stage artifact missing: {path}")
        require(sha256_file(path) == expected, f"Stage artifact changed: {path}")
    return data["result"]


def validate_reference(plan):
    reference = Path(plan["output"]) / "reference"
    validate_existing(reference, plan["reference"]["archive_sha256"])
    current = json.loads((reference / "reference_provenance.json").read_text())
    require(current == plan["reference"], "Frozen validation reference changed")


def execute_plan(plan, configs, *, stage="all", trainer=None):
    """Execute sequentially; only verified completed stages are reusable."""
    from net_complexity.training.cyclic_channel_pruning import load_single_pass_search, run_cyclic_channel_pruning_training

    trainer = trainer or run_cyclic_channel_pruning_training
    plan = bind_configurations(plan, configs)
    initialize_plan(plan)
    validate_reference(plan)
    manifest = plan["manifest"]
    specs = {item["id"]: item for item in manifest["searches"]}
    cached = {}
    # Inspect every planned directory before starting any new training.
    for kind, items in (("search", manifest["searches"]), ("recovery", manifest["runs"])):
        for item in items:
            cached[(kind, item["id"])] = existing_stage(plan, kind, item["id"])
    if stage == "recover":
        require(all(cached[("search", item["id"])] is not None for item in manifest["searches"]),
                "Recovery requires all planned completed searches")
    state = {"status": "running", "searches": {}, "recoveries": {}}
    for (kind, identifier), result in cached.items():
        if result is not None:
            state["searches" if kind == "search" else "recoveries"][identifier] = result

    def report():
        rows = []
        for index, item in enumerate(manifest["runs"], 1):
            spec = specs[item["search"]]
            source = state["searches"].get(item["search"], {})
            result = state["recoveries"].get(item["id"], {})
            rows.append({"run": index, "id": item["id"], "status": result.get("status", "pending"),
                "lambda_init": spec["lambda_init"], "search_epochs": spec["search_epochs"],
                "recovery_epochs": spec["recovery_epochs"], "warmup_epochs": spec["warmup_epochs"],
                "soft_drop": spec.get("soft_drop", manifest["common"].get("soft_drop")),
                "hard_drop": spec.get("hard_drop", manifest["common"].get("hard_drop")),
                "lambda_cutoff": manifest["common"].get("lambda_max"),
                "source_lambda_final": source.get("lambda_final"),
                "source_lambda_at_cutoff": source.get("lambda_at_cutoff"),
                "bn_enabled": item["bn"], "bn_batches_requested": manifest["common"]["bn_batches"] if item["bn"] else 0,
                "bn_batches_processed": result.get("bn_batches_processed"),
                "bn_examples_processed": result.get("bn_examples_processed"),
                "physical_parameters": result.get("physical_parameters", source.get("physical_parameters")),
                "source_epoch": source.get("source_epoch"), "source_checkpoint_sha256": source.get("source_checkpoint_sha256"),
                "mask_sha256": source.get("mask_sha256"), "validation_accuracy": result.get("validation_accuracy"),
                "test_accuracy": result.get("test_accuracy"), "selected_recovery_epoch": result.get("selected_recovery_epoch"),
                "recovery_dir": result.get("run_dir"), "error": result.get("error")})
            if manifest["version"] == 3:
                if "test_baseline" in manifest:
                    from mobilenet_lambda_pairs import add_baseline_comparison
                    add_baseline_comparison(rows[-1], manifest["test_baseline"])
                rows[-1].update(mode=spec["mode"], boosted_epochs=source.get("boosted_epochs"),
                                max_boost_level=source.get("max_boost_level"))
        if manifest["version"] == 3:
            from mobilenet_lambda_pairs import write_pairs
            write_pairs(plan["output"], rows)
        completed_epochs = sum(specs[name]["search_epochs"] for name in state["searches"])
        completed_epochs += sum(specs[item["search"]]["recovery_epochs"] for item in manifest["runs"]
                                if state["recoveries"].get(item["id"], {}).get("status") == "completed")
        write_json(Path(plan["output"]) / "cohort_state.json", state)
        write_json(Path(plan["output"]) / "comparison.json",
                   {"status": state["status"], "completed_stage_epochs": completed_epochs, "models": rows})
        destination = Path(plan["output"]) / "comparison.csv"
        temporary = destination.with_suffix(".csv.tmp")
        with temporary.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(destination)

    def run_stage(kind, item):
        identifier = item["id"]
        if cached[(kind, identifier)] is not None:
            print(f"Reuse completed {kind}: {identifier}", flush=True)
            return
        validate_reference(plan)
        directory = stage_directory(plan, kind, identifier)
        directory.mkdir(parents=True, exist_ok=False)
        receipt = directory / "cohort_stage.json"
        write_json(receipt, {"status": "running", "fingerprint": plan["fingerprint"]})
        print(f"Start {kind}: {identifier}", flush=True)
        try:
            cfg = configs[kind][identifier]
            if kind == "search":
                raw = trainer(cfg, directory, search_only=True)
                checked = load_single_pass_search(directory)
                require(checked["selection"]["epoch"] == item["search_epochs"], "Search did not finish its planned epoch")
                run_dir = directory / checked["run_dir_relative"]
                result = {"status": "completed", "physical_parameters": checked["physical_parameters"],
                          "source_epoch": checked["selection"]["epoch"],
                          "source_checkpoint_sha256": checked["selection"]["checkpoint_sha256"],
                          "mask_sha256": checked["mask_sha256"]}
                held = checked["selection"].get("held_adaptive_lambda_state") or {}
                log_lambda = held.get("runtime", {}).get("log_lambda")
                if log_lambda is not None:
                    result["lambda_final"] = math.exp(float(log_lambda))
                    cutoff = manifest["common"].get("lambda_max")
                    if cutoff is not None:
                        result["lambda_at_cutoff"] = math.isclose(result["lambda_final"], cutoff)
                artifacts = [directory / "single_pass_search.json"]
                if manifest["version"] == 3:
                    from mobilenet_lambda_pairs import step_summary
                    artifacts.append(run_dir / "history.csv")
                    result.update(step_summary(artifacts[-1], item))
            else:
                source_root = stage_directory(plan, "search", item["search"])
                raw = trainer(cfg, directory, reuse_search_from=source_root)
                final = raw["final_result"]
                source = state["searches"][item["search"]]
                require(raw["training_cost"]["actual_epochs_executed_this_call"] == specs[item["search"]]["recovery_epochs"],
                        "Recovery unexpectedly trained a search or changed its epoch budget")
                require(final["model_parameters"]["total"] == source["physical_parameters"], "Shared source topology changed")
                require(final["search_handoff"]["checkpoint_sha256"] == source["source_checkpoint_sha256"],
                        "Recovery used another search checkpoint")
                accuracy = final["test_metrics"]["test_accuracy"]
                require(math.isfinite(accuracy) and 0 <= accuracy <= 1, "Missing/invalid frozen official test accuracy")
                require(final["best_metric_name"] == "valid_accuracy", "Recovery checkpoint must be selected on validation")
                calibration = final.get("pre_training_batchnorm_recalibration")
                require(not item["bn"] or calibration is not None, "BN-enabled recovery lacks its calibration receipt")
                calibration = calibration or {}
                run_dir = Path(final["run_dir"])
                result = {"status": "completed", "physical_parameters": source["physical_parameters"],
                          "validation_accuracy": final["best_metric_value"], "test_accuracy": accuracy,
                          "selected_recovery_epoch": final["best_epoch"], "run_dir": str(run_dir),
                          "bn_batches_processed": calibration.get("num_batches_processed", 0),
                          "bn_examples_processed": calibration.get("num_examples_processed", 0)}
                artifacts = [directory / "cyclic_summary.json"]
            artifacts += [run_dir / "checkpoints" / name for name in ("best.pt", "last.pt")]
            hashes = {}
            for path in artifacts:
                require(path.is_file(), f"Required completed-stage artifact missing: {path}")
                hashes[str(path.resolve().relative_to(directory.resolve()))] = sha256_file(path)
            write_json(receipt, {"status": "completed", "fingerprint": plan["fingerprint"],
                                 "result": result, "artifacts": hashes})
            cached[(kind, identifier)] = result
            state["searches" if kind == "search" else "recoveries"][identifier] = result
            report()
        except BaseException as exc:
            state["status"] = "failed"
            state["error"] = f"{kind}/{identifier}: {exc}"
            if kind == "recovery":
                state["recoveries"][identifier] = {"status": "failed", "error": str(exc)}
            write_json(receipt, {"status": "partial", "fingerprint": plan["fingerprint"], "error": str(exc)})
            report()
            raise

    report()
    if stage == "all" and manifest["version"] in (2, 3):
        # Complete each independent model before moving to the next pressure
        # level, so intermediate comparison rows arrive after every recovery.
        for item in manifest["searches"]:
            run_stage("search", item)
            for recovery in manifest["runs"]:
                if recovery["search"] == item["id"]:
                    run_stage("recovery", recovery)
    elif stage != "recover":
        for item in manifest["searches"]:
            run_stage("search", item)
    if stage == "recover" or (stage == "all" and manifest["version"] == 1):
        for item in manifest["runs"]:
            run_stage("recovery", item)
    state["status"] = "searches_completed" if stage == "search" else "completed"
    report()
    return json.loads((Path(plan["output"]) / "comparison.json").read_text())


def main(argv=None, *, default_config=DEFAULT_CONFIG):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=default_config)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--data-root", type=Path)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--baseline-archive", type=Path)
    inputs.add_argument("--baseline-dir", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--stage", choices=("all", "search", "recover"), default="all")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--inspect", action="store_true")
    args = parser.parse_args(argv)
    try:
        require(Path.cwd().resolve() == ROOT, "Run from the repository root with .venv/bin/python")
        manifest = load_manifest(args.config)
        plan = build_plan(manifest, output=args.output, data_root=args.data_root, device=args.device)
        if args.dry_run:
            specs = {item["id"]: item for item in manifest["searches"]}
            epochs = sum(item["search_epochs"] for item in manifest["searches"]) + sum(
                specs[item["search"]]["recovery_epochs"] for item in manifest["runs"])
            print(json.dumps({"searches": manifest["searches"], "recoveries": manifest["runs"],
                              "unique_training_epochs": epochs, "per_model_epochs": 45,
                              "parameter_count_policy": "report only; no gates or forced target",
                              "output": plan["output"]}, indent=2))
            return 0
        with exclusive_output(plan["output"]):
            reference_dir = Path(plan["output"]) / "reference"
            if manifest["version"] == 3:
                from prepare_uploaded_tinyimagenet import prepare
                root = Path(plan["data"])
                require(root.parts[-2:] == ("imagenet", "tiny-imagenet-200"), "Invalid TinyImageNet path")
                from mobilenet_lambda_pairs import import_pair_inputs
                require(not args.baseline_archive, "Use --baseline-dir for the paired experiment")
                source = (args.baseline_dir or ROOT / manifest["reference_dir"]).resolve()
                manifest["test_baseline"] = import_pair_inputs(source, reference_dir)
                prepare(root.parent.parent)
            else:
                require(not args.baseline_dir, "Use --baseline-archive for this experiment")
                archive = args.baseline_archive or ROOT / manifest["reference_archive"]
                import_reference(archive.resolve(), reference_dir)
            reference = json.loads((reference_dir / "reference_provenance.json").read_text())
            plan = build_plan(manifest, output=args.output, data_root=args.data_root,
                              reference=reference, device=args.device)
            configs = compose_configs(plan)
            plan = bind_configurations(plan, configs)
            environment = environment_preflight(plan)
            initialize_plan(plan)
            from omegaconf import OmegaConf
            for kind, mapping in configs.items():
                for name, cfg in mapping.items():
                    path = Path(plan["output"]) / "resolved_configs" / f"{kind}_{name}.yaml"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    OmegaConf.save(cfg, path, resolve=True)
            print(json.dumps(environment), flush=True)
            if args.inspect:
                for kind, items in (("search", manifest["searches"]), ("recovery", manifest["runs"])):
                    for item in items:
                        existing_stage(plan, kind, item["id"])
                print(f"Ready:{len(manifest['searches'])} searches,{len(manifest['runs'])} recoveries,"
                      "45 epochs/model; all sizes will run", flush=True)
                return 0
            result = execute_plan(plan, configs, stage=args.stage)
            print(f"Finished: {result['status']}; results={Path(plan['output']) / 'comparison.csv'}", flush=True)
        return 0
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

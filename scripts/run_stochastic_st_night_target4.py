"""Run a validated ResNet search, recovery and frozen-test queue."""
import argparse
import csv
import json
from itertools import product
import os
from pathlib import Path
import sys
import time

from omegaconf import OmegaConf
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import run_stochastic_st_followup as queue
import run_stochastic_st_full4 as fresh
from net_complexity.training.one_shot_pruning_config import (
    A5_ABLATION, A5_THRESHOLDS, STEP_ABLATION, STEP_INITS, STEP_THRESHOLDS, STEP_VALUES,
    TWO_MODES, TWO_MODES_ABLATION, compose_config, validate_config,
)
from net_complexity.training.one_shot_progress import progress_style,progress_profile

DEFAULT=ROOT/"configs/experiment/pruning_v3/night_target4_candidates12.yaml"


QUALITY8_PROTOCOL="pruning_v3_large_quality_target4_candidates8_v1"
QUALITY8_CONFIG=ROOT/"configs/experiment/pruning_v3/large_quality8_candidates.yaml"


GRID_PROTOCOL = "pruning_v3_lambda_grid12_v1"
GRID_CONFIG = ROOT / "configs/experiment/pruning_v3/lambda_grid12.yaml"


A5_PROTOCOL = "pruning_v3_lambda_a5_extension_v1"
A5_CONFIG = ROOT / "configs/experiment/pruning_v3/lambda_a5.yaml"
TWO_MODES_PROTOCOL = "pruning_v3_two_modes_12h_v1"
TWO_MODES_CONFIG = ROOT / "configs/experiment/pruning_v3/lambda_two_modes.yaml"
EXPLICIT_GRIDS = {GRID_PROTOCOL: STEP_ABLATION, A5_PROTOCOL: A5_ABLATION,
                  TWO_MODES_PROTOCOL: TWO_MODES_ABLATION}
WINDOW_SECONDS = 12 * 3600


def validate_grid(m):
    queue.require(m["protocol"] in EXPLICIT_GRIDS, "Unknown lambda grid")
    extension = m["protocol"] == A5_PROTOCOL
    two_modes = m["protocol"] == TWO_MODES_PROTOCOL
    count = len(TWO_MODES) if two_modes else (3 if extension else 12)
    queue.require(m["config"] == "experiment/pruning_v3/stochastic_st_inherited"
                  and m["target_completed_models"] == m["max_searches"] == count
                  and m["parameter_window"] is None
                  and (m["seed"], m["search_epochs"], m["recovery_epochs"], m["warmup"], m["cpu_threads"])
                  == (42, 60, 90, 10, 8), "Invalid lambda grid schedule")
    if two_modes:
        expected = [dict(id=name, gate_init="paper_resnet50", lambda_init=initial,
                         log_step=STEP_VALUES[0], soft_drop=soft, hard_drop=hard)
                    for name, (initial, soft, hard) in TWO_MODES.items()]
        queue.require(m["candidates"] == expected, "Two-mode queue order or settings changed")
        return m
    if extension:
        expected = [dict(id=f"A_{label}", gate_init="paper_resnet50", lambda_init=0.01,
                         log_step=STEP_VALUES[0], soft_drop=soft, hard_drop=hard)
                    for label, (soft, hard) in A5_THRESHOLDS.items()]
        queue.require(m["candidates"] == expected, "Expected only the three new A points")
        return m
    expected = []
    for label, (step, initial) in zip("AEBCFD", product(STEP_VALUES, STEP_INITS)):
        for size, (soft, hard) in STEP_THRESHOLDS.items():
            expected.append(dict(id=f"{label}_{size}", gate_init="paper_resnet50",
                                 lambda_init=initial, log_step=step, soft_drop=soft, hard_drop=hard))
    queue.require(m["candidates"] == expected, "Expected ordered 3 x 2 lambda grid at both thresholds")
    return m


def load_manifest(path=DEFAULT):
    m=yaml.safe_load(Path(path).read_text())
    if m["protocol"] in EXPLICIT_GRIDS:
        return validate_grid(m)
    quality=m["protocol"]==QUALITY8_PROTOCOL
    expected_protocol=QUALITY8_PROTOCOL if quality else "pruning_v3_night_target4_wide_v2"
    expected_config="experiment/pruning_v3/stochastic_st_large_quality8" if quality else "experiment/pruning_v3/stochastic_st_night_target4"
    count=8 if quality else 12
    queue.require(m["protocol"]==expected_protocol and m["config"]==expected_config
                  and m["seed"]==42 and m["target_completed_models"]==4
                  and m["max_searches"]==len(m["candidates"])==count,"Unexpected candidate count or study identity")
    queue.require(m["parameter_window"]=={"minimum":17500000,"maximum":23000000},"Expected17.5-23.0M inclusive window")
    queue.require((m["search_epochs"],m["recovery_epochs"],m["warmup"],m["cpu_threads"])
                  ==(60,90,10,8),"Common training/search recipe changed")
    queue.require(m["candidate_order_seed"] == 20261207, "Candidate order seed changed")
    if quality:
        signatures={(r["lambda_init"],r["gate_init"],r["soft_drop"],r["hard_drop"]) for r in m["candidates"]}
        expected={(a,"paper_resnet50",s,h) for a in (.0003,.001) for s in (.000125,.00025) for h in (.0031,.0036)}
    else:
        queue.require(m["soft_drop"]==.00025,"Common soft threshold changed")
        signatures={(r["lambda_init"],r["gate_init"],r["hard_drop"]) for r in m["candidates"]}
        expected={(a,g,h) for a in (.001,.01) for g in ("paper_resnet50","paper_resnet50_p88","paper_resnet50_p73") for h in (.0032,.0036)}
    queue.require(signatures==expected and len({r["id"] for r in m["candidates"]})==count,"Expected the full distinct candidate grid")
    fields={"id","lambda_init","gate_init","hard_drop"}|({"soft_drop"} if quality else set())
    for row in m["candidates"]:
        queue.require(set(row)==fields and row["id"].replace("_", "").isalnum(),"Invalid candidate fields/id")
    return m


def soft_drop(manifest,row):
    return row["soft_drop"] if "soft_drop" in row else manifest["soft_drop"]


def in_window(parameters,manifest):
    if manifest["protocol"] in EXPLICIT_GRIDS:
        return True
    w=manifest["parameter_window"]
    return w["minimum"]<=parameters<=w["maximum"]


def configured(manifest,row,dense,device="cuda:0"):
    overrides = [f"model.lambda_coef={row['lambda_init']}",
        f"training_arguments.adaptive_lambda.alpha_init={row['lambda_init']}",
        f"training_arguments.adaptive_lambda.soft_drop={soft_drop(manifest,row)}",
        f"training_arguments.adaptive_lambda.hard_drop={row['hard_drop']}",
        f"model.gumbel_init_mode={row['gate_init']}"]
    if manifest["protocol"] in EXPLICIT_GRIDS:
        protocol = EXPLICIT_GRIDS[manifest["protocol"]]
        overrides.extend([f"+one_shot.lambda_step_ablation={protocol}",
                          f"training_arguments.adaptive_lambda.log_step={row['log_step']}"])
    cfg = compose_config(manifest["config"], overrides, dense_source=dense)
    cfg.device=device
    validate_config(cfg)
    return cfg


def persist(output,state):
    queue.write_json(output/"night_state.json",state)
    rows=[]
    extra = ("log_step",) if "log_step" in state["candidates"][0] else ()
    for record in state["candidates"]:
        rows.append({k:record.get(k) for k in ("id","lambda_init","gate_init","soft_drop","hard_drop","status",
            "physical_parameters","search_validation_accuracy","selected_search_epoch","fallback_used",
            "recovery_validation_accuracy","test_accuracy")+extra})
    path=output/"night_comparison.csv";temporary=path.with_suffix(".csv.tmp")
    with temporary.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    temporary.replace(path)



def review_existing_search(source,config,manifest,row,reviewer):
    """A directory is not evidence that a selected search is complete."""
    missing=[name for name in queue.SOURCE_FILES if not (source/name).is_file()]
    if missing:
        details="saved state unavailable"
        state_path=source/"one_shot_state.json"
        if state_path.is_file():
            try:
                saved=queue.read_json(state_path)
                ledger=saved.get("shared_search_ledger",{})
                details=(f"saved status={saved.get('status','unknown')}; "
                         f"completed_search_epochs={ledger.get('search_epochs_consumed','unknown')}/60; "
                         f"optimizer_updates={ledger.get('optimizer_updates','unknown')}")
            except (OSError,ValueError,TypeError,AttributeError):
                details="saved state unreadable"
        raise ValueError(f"Incomplete search retained: {source}\n"
                         f"Missing: {', '.join(missing)}\n{details}\n"
                         "Queue stopped; no further training will be started. Existing files will not be overwritten. "
                         "To start a separate fresh queue, pass --output FRESH_DIRECTORY. "
                         "This starts a new search; it does not resume incomplete training.")
    return reviewer(source,config,manifest,row,from_old_queue=False)


def midpoint_reserve(search_seconds, recovery_seconds, *, search_done=False):
    """Reserve through epoch 75 (60 + 15), and at least half the run by time.

    Start from the slow end of recent timings (82 min search, 102 min recovery).
    Increase each estimate if this queue is slower. Allow 6 min for overhead.
    """
    search = max(82 * 60, search_seconds)
    recovery = max(102 * 60, recovery_seconds)
    if search_done:
        # Recheck after the actual search. Keep the checkpoint if the GPU slowed.
        return recovery * 15 / 90 + 3 * 60
    return max(search + recovery * 15 / 90, (search + recovery) / 2) + 6 * 60


def execute(manifest,output,dense,*,trainer=None,reviewer=None,tester_class=None,check_recovery=None,
            deadline_unix=None,search_reserve_seconds=5760,recovery_reserve_seconds=6840,clock=None):
    from net_complexity.training.one_shot_pruning import run_one_shot_pruning
    from stochastic_pruning_test import DeploymentTests
    trainer=trainer or run_one_shot_pruning
    reviewer=reviewer or queue.review_source
    tester_class=tester_class or DeploymentTests
    check_recovery=check_recovery or queue.check_completed
    clock=clock or time.time
    two_modes = manifest["protocol"] == TWO_MODES_PROTOCOL
    if two_modes:
        validate_grid(manifest)
        if deadline_unix is None:
            deadline_unix = clock() + WINDOW_SECONDS
    queue.require(deadline_unix is None or float("-inf") < deadline_unix < float("inf"), "Deadline must be finite")
    queue.require(search_reserve_seconds>0 and recovery_reserve_seconds>0,"Stage reserves must be positive")
    output.mkdir(parents=True,exist_ok=True)
    configs={row["id"]:configured(manifest,row,dense) for row in manifest["candidates"]}
    identity={"manifest":manifest,"code_sha256":{name:queue.digest(ROOT/name) for name in (
        "scripts/run_stochastic_st_night_target4.py","src/net_complexity/models/feature_selection.py",
        "src/net_complexity/training/one_shot_pruning.py","src/net_complexity/training/one_shot_pruning_config.py")},
        "configuration_sha256":{identifier:queue.object_hash(OmegaConf.to_container(cfg,resolve=True))
                                for identifier,cfg in configs.items()}}
    receipt=output/"night_manifest.json"
    if receipt.exists():queue.require(queue.read_json(receipt)==identity,"Night grid/code changed; use a fresh output")
    else:queue.write_json(receipt,identity)
    # Keep the original deadline and observed speeds if the command is retried.
    slow_search = slow_recovery = 0.0
    if two_modes:
        deadline_unix = min(deadline_unix, clock() + WINDOW_SECONDS)
        if (output / "night_state.json").exists():
            saved = queue.read_json(output / "night_state.json")["operational_time_budget"]
            deadline_unix = min(deadline_unix, saved["deadline_unix"])
            slow_search = saved["max_search_seconds"]
            slow_recovery = saved["max_recovery_seconds"]
    # Refuse partial/mismatched prior artifacts BEFORE any new fit on resume.
    for row in manifest["candidates"]:
        source=output/row["id"]/"internal/search";recovery=output/row["id"]/"internal/recovery"
        review=None
        if source.exists():review=review_existing_search(source,configs[row["id"]],manifest,row,reviewer)
        if recovery.exists():
            queue.require(review is not None,"Recovery has no matching search")
            check_recovery(recovery,configs[row["id"]],review)
    target = manifest["target_completed_models"]
    state={"status":"running","target_completed_models":target,"completed_models":[],"searches_completed":0,
           "parameter_window":manifest["parameter_window"],"test_based_acceptance":False,
           "candidates":[{**row,"soft_drop":soft_drop(manifest,row),"status":"not_attempted"} for row in manifest["candidates"]]}
    state["operational_time_budget"]={"deadline_unix":deadline_unix,
        "search_reserve_seconds":search_reserve_seconds,"recovery_and_test_reserve_seconds":recovery_reserve_seconds,
        "hard_kill_enabled":False}
    if two_modes:
        state["operational_time_budget"] = {
            "deadline_unix": deadline_unix, "hard_kill_enabled": False,
            "midpoint_epoch": 75, "max_search_seconds": slow_search,
            "max_recovery_seconds": slow_recovery,
        }
    persist(output,state)
    deferred=False

    def may_start(phase,record):
        nonlocal deferred
        reserve=search_reserve_seconds if phase=="search" else recovery_reserve_seconds
        remaining=deadline_unix-clock() if deadline_unix is not None else float("inf")
        if two_modes:
            reserve = midpoint_reserve(slow_search, slow_recovery, search_done=phase == "recovery")
            record[phase + "_admission"] = dict(remaining_seconds=remaining, reserve_seconds=reserve)
            print(f"[night] {record['id']} before {phase}: remaining={remaining/60:.1f}min, "
                  f"required through epoch 75={reserve/60:.1f}min", flush=True)
        if remaining>=reserve:return True
        deferred=True
        record["status"]="deferred_"+phase+"_time_budget"
        state["deferred_stage"]={"id":record["id"],"phase":phase,"remaining_seconds":remaining,"reserved_seconds":reserve}
        persist(output,state)
        print(f"[night] time budget: retain {record['id']} before {phase}; "
              f"remaining={remaining/3600:.2f}h, reserve={reserve/3600:.2f}h; no stage interrupted",flush=True)
        return False

    try:
        for row,record in zip(manifest["candidates"],state["candidates"]):
            if len(state["completed_models"])>=manifest["target_completed_models"]:break
            identifier=row["id"];cfg=configs[identifier]
            source=output/identifier/"internal/search";recovery=output/identifier/"internal/recovery"
            if not source.exists() and not may_start("search",record):break
            start_search = clock() if two_modes and not source.exists() else None
            record["status"]="searching";persist(output,state)
            print(f"[night] {identifier}: lambda_init={row['lambda_init']}, gate_init={row['gate_init']}, "
                  f"soft={soft_drop(manifest,row)}, hard={row['hard_drop']}; {'reuse completed search' if source.exists() else 'search60'}",flush=True)
            if "log_step" in row:
                print(f"[night] {identifier}: log_step={row['log_step']}", flush=True)
            with progress_profile(identifier):
                if not source.exists():
                    trainer(cfg,source,search_only=True,bounded_checkpoints=True,keep_epoch_checkpoints=False)
                review=review_existing_search(source,cfg,manifest,row,reviewer)
                state["searches_completed"]+=1
                record.update(physical_parameters=review["physical_parameters"],
                    search_validation_accuracy=review["validation_accuracy"],selected_search_epoch=review["selected_epoch"],
                    fallback_used=review["fallback_used"])
                if not in_window(review["physical_parameters"],manifest):
                    record["status"]="skipped_parameter_window";persist(output,state)
                    print(f"[night] {identifier}: SKIP {review['physical_parameters']:,}parameters; "
                          "search checkpoint retained, no recovery/test",flush=True)
                    continue
                if start_search is not None:
                    slow_search = max(slow_search, clock() - start_search)
                    state["operational_time_budget"]["max_search_seconds"] = slow_search
                if not recovery.exists() and not may_start("recovery",record):break
                start_recovery = clock() if two_modes and not recovery.exists() else None
                record["status"]="recovering";persist(output,state)
                tester=tester_class(output/"evaluations"/identifier,[identifier],"cuda:0",branches=("inherited",))
                if recovery.exists():
                    check_recovery(recovery,cfg,review);tester.existing(recovery)
                else:
                    trainer(cfg,recovery,reuse_search_from=source,bounded_checkpoints=True,
                        keep_epoch_checkpoints=False,frozen_deployment_callback=tester.callback(cfg))
                branch=check_recovery(recovery,cfg,review)
                test=tester.finish()
                if start_recovery is not None:
                    slow_recovery = max(slow_recovery, clock() - start_recovery)
                    state["operational_time_budget"]["max_recovery_seconds"] = slow_recovery
                queue.require(test["status"]=="completed" and len(test["runs"])==1,
                              "Recovery test incomplete; retry inference without retraining")
                record.update(status="completed",recovery_validation_accuracy=branch["validation"]["accuracy"],
                              test_accuracy=test["runs"][0]["test"]["accuracy"])
                state["completed_models"].append(identifier);persist(output,state)
                print(f"[night] complete{len(state['completed_models'])}/{target}: {identifier}, "
                      f"P={review['physical_parameters']:,},test={record['test_accuracy']:.2%}",flush=True)
        state["status"]=("target_completed" if len(state["completed_models"])==target else
                         "time_budget_reached" if deferred else "exhausted_candidates")
        state["training_epochs_attributed"]=60*state["searches_completed"]+90*len(state["completed_models"])
        persist(output,state)
        print(f"[night] {state['status']}: {len(state['completed_models'])}/{target} full models, "
              f"{state['searches_completed']}/{manifest['max_searches']}searches; results={output/'night_comparison.csv'}",flush=True)
        return state
    except BaseException as exc:
        state.update(status="failed_or_interrupted",error=f"{type(exc).__name__}: {exc}")
        persist(output,state)
        raise


def combine_a5(shared, output):
    """Use only the two completed A rows from grid12. Never write into that run."""
    original = shared / "outputs/runs/resnet_lambda12_0e1538e5e809/night_comparison.csv"
    if not original.is_file():
        print(f"Prior CSV absent: {original}. Three new results remain in night_comparison.csv.")
        return
    rows = []
    for path, thresholds in ((original, STEP_THRESHOLDS), (output / "night_comparison.csv", A5_THRESHOLDS)):
        with path.open(newline="") as stream:
            records = list(csv.DictReader(stream))
        for label, pair in thresholds.items():
            name = f"A_{label}"
            matches = [r for r in records if r["id"] == name]
            queue.require(len(matches) == 1, f"Missing or duplicate {name} in {path}")
            r = matches[0]
            queue.require(r["status"] == "completed" and r["gate_init"] == "paper_resnet50"
                          and float(r["lambda_init"]) == 0.01 and float(r["log_step"]) == STEP_VALUES[0]
                          and (float(r["soft_drop"]), float(r["hard_drop"])) == pair
                          and 0 < int(r["physical_parameters"]) <= 23547338
                          and 0 <= float(r["test_accuracy"]) <= 1
                          and 0 <= float(r["recovery_validation_accuracy"]) <= 1,
                          f"Inconsistent A result in {path}: {name}")
            rows.append(dict(r, source_run=path.parent.name))
    path = output / "series_a5.csv"
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda row: int(row["physical_parameters"])))
    tmp.replace(path)
    print(f"Five A points: {path}", flush=True)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=DEFAULT)
    parser.add_argument("--shared-root",type=Path,default=Path.cwd())
    parser.add_argument("--output",type=Path)
    parser.add_argument("--reference-archive",type=Path,help="Existing immutable ResNet reference archive")
    parser.add_argument("--deadline-unix",type=float,
                        help="Soft wall-clock deadline: admit whole stages only; never kill active training")
    parser.add_argument("--dry-run",action="store_true")
    parser.add_argument("--inspect",action="store_true")
    args=parser.parse_args(argv);m=load_manifest(args.config)
    shared=args.shared_root.resolve();output=(args.output or shared/m["output"]).resolve()
    if args.dry_run and m["protocol"] in EXPLICIT_GRIDS:
        for row in m["candidates"]:
            configured(m, row, shared / m["reference_output"])
        count = m["target_completed_models"]
        plan = {"target_full_models": count, "maximum_training_epochs": count * 150,
                "parameter_window": None, "candidates": m["candidates"]}
        if m["protocol"] == TWO_MODES_PROTOCOL:
            plan.update(window_seconds=WINDOW_SECONDS, midpoint_epoch=75,
                        initial_midpoint_reserve_seconds=midpoint_reserve(0, 0))
        print(json.dumps(plan, indent=2))
        return plan
    if args.dry_run:
        plan={"target_full_models":4,"max_searches":m["max_searches"],"parameter_window":m["parameter_window"],
            "minimum_training_epochs_if_first_four_qualify":600,
            "maximum_training_epochs":m["max_searches"]*m["search_epochs"]+m["target_completed_models"]*m["recovery_epochs"],
            "selection":"normal validation-selected search checkpoint, then physical parameter window only",
            "stop_after_four_recovery_and_tests":True,"candidates":m["candidates"]}
        print(json.dumps(plan,indent=2));return plan
    import torch
    queue.require(args.inspect or torch.cuda.is_available(),"CUDA required; no local CPU/MPS training")
    torch.set_num_threads(8);os.chdir(shared)
    study={**m,"reference_output":m["reference_output"]}
    candidates=[shared/m["reference_output"],shared/"outputs/baseline/one_shot_dense_reference_seed42",
                shared/"outputs/runs/epoch_split_dense_reference_seed42_fresh"]
    dense=next((p for p in candidates if fresh.matching_reference(p,m)),candidates[0])
    reference_args=argparse.Namespace(output=output/"reference_cache",dense_source=dense,
                                     reference_archive=(args.reference_archive or shared/fresh.REFERENCE_ARCHIVE).resolve())
    fresh.prepare_reference(study,reference_args)
    configs=[configured(m,row,reference_args.dense_source) for row in m["candidates"]]
    for cfg in configs:
        inputs=queue.validate_inputs(cfg)
        queue.require(inputs["sha256"]==m["reference_sha256"] and inputs["initializer_model_state_hash"]==m["initializer_model_state_hash"],
                      "Immutable reference/initializer differs")
    if args.inspect:
        print(f"All{len(configs)}recipes and immutable inputs verified; no training",flush=True);return
    output.mkdir(parents=True,exist_ok=True)
    with queue.queue_lock(output),progress_style(heartbeat_seconds=120,detailed_epochs=False):
        state = execute(m,output,reference_args.dense_source,deadline_unix=args.deadline_unix)
        if m["protocol"] == A5_PROTOCOL and state["status"] == "target_completed":
            combine_a5(shared, output)
        return state


if __name__=="__main__":
    result=main()
    if isinstance(result,dict) and result.get("status")=="exhausted_candidates":
        raise SystemExit(2)

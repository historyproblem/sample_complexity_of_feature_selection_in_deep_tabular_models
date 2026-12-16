"""Run a validated ResNet search, recovery and frozen-test queue."""
import argparse
import hashlib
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
    LARGE_A_THRESHOLDS, SUB5_THRESHOLDS, resolved_branch_plan,
    STEP_ABLATION, STEP_INITS, STEP_THRESHOLDS, STEP_VALUES, compose_config, validate_config,
)
from net_complexity.training.one_shot_progress import progress_style,progress_profile

DEFAULT=ROOT/"configs/experiment/pruning_v3/night_target4_candidates12.yaml"


QUALITY8_PROTOCOL="pruning_v3_large_quality_target4_candidates8_v1"
QUALITY8_CONFIG=ROOT/"configs/experiment/pruning_v3/large_quality8_candidates.yaml"


GRID_PROTOCOL = "pruning_v3_lambda_grid12_v1"
GRID_CONFIG = ROOT / "configs/experiment/pruning_v3/lambda_grid12.yaml"


LARGE_A_PROTOCOL = "pruning_v3_lambda_a_large6_v1"
LARGE_A_CONFIG = ROOT / "configs/experiment/pruning_v3/lambda_a_large6.yaml"
SUB5_PROTOCOL = "pruning_v3_a_under5m_v1"
SUB5_CONFIG = ROOT / "configs/experiment/pruning_v3/lambda_a_under5m.yaml"
SUB5_WINDOW = {"minimum": 1, "maximum": 4_999_999}
SUB5_SECONDS = 12 * 3600 + 50 * 60
EXPLICIT_GRIDS = (GRID_PROTOCOL, LARGE_A_PROTOCOL, SUB5_PROTOCOL)


def verify_prior_a(cfg):
    """Fingerprint shared by all four archived search/recovery configs in grid12.
    Input directories are machine-specific. Their file hashes are checked separately.
    """
    plain = OmegaConf.to_container(cfg, resolve=True)
    adaptive = plain["training_arguments"]["adaptive_lambda"]
    for key in ("soft_drop", "hard_drop"):
        del adaptive[key]
    guided = plain["accuracy_guided"]
    for key, path in guided["reference"].items():
        guided["reference"][key] = Path(path).name
    guided["initializer"]["path"] = Path(guided["initializer"]["path"]).name
    raw = json.dumps(plain, sort_keys=True, separators=(",", ":")).encode()
    queue.require(hashlib.sha256(raw).hexdigest() ==
                  "cc65b341b76e962e771fa4e3f643708f454ee3a0a1ab2b5290a6d827d18f5a00",
                  "Non-tolerance settings differ from archived A_5m and A_10m")
    plan = resolved_branch_plan(cfg)
    queue.require([(b["id"], b["training_seed"]) for b in plan] == [("inherited", 42)],
                  "Expected one inherited recovery with seed 42")


def validate_grid(m):
    queue.require(m["protocol"] in EXPLICIT_GRIDS, "Unknown lambda grid")
    large = m["protocol"] == LARGE_A_PROTOCOL
    compact = m["protocol"] == SUB5_PROTOCOL
    count = len(SUB5_THRESHOLDS) if compact else (6 if large else 12)
    target = 5 if compact else count
    queue.require(m["config"] == "experiment/pruning_v3/stochastic_st_inherited"
                  and m["target_completed_models"] == target and m["max_searches"] == count
                  and m["parameter_window"] == (SUB5_WINDOW if compact else None)
                  and (m["seed"], m["search_epochs"], m["recovery_epochs"], m["warmup"], m["cpu_threads"])
                  == (42, 60, 90, 10, 8), "Invalid lambda grid schedule")
    if large or compact:
        pairs = SUB5_THRESHOLDS if compact else LARGE_A_THRESHOLDS
        base = yaml.safe_load(GRID_CONFIG.read_text())
        for field in ("reference_sha256", "initializer_model_state_hash", "split_indices_hash"):
            queue.require(m[field] == base[field], f"Grid12 reference mismatch: {field}")
        expected = [dict(id=name, gate_init="paper_resnet50", lambda_init=0.01,
                         log_step=STEP_VALUES[0], soft_drop=soft, hard_drop=hard)
                    for name, (soft, hard) in pairs.items()]
        queue.require(m["candidates"] == expected, "Expected the registered A tolerance pairs in order")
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
    if manifest["protocol"] == SUB5_PROTOCOL:
        return 0 < parameters < 5_000_000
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
        overrides.extend([f"+one_shot.lambda_step_ablation={STEP_ABLATION}",
                          f"training_arguments.adaptive_lambda.log_step={row['log_step']}"])
    cfg = compose_config(manifest["config"], overrides, dense_source=dense)
    cfg.device=device
    validate_config(cfg)
    if manifest["protocol"] in (LARGE_A_PROTOCOL, SUB5_PROTOCOL):
        verify_prior_a(cfg)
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


def execute(manifest,output,dense,*,trainer=None,reviewer=None,tester_class=None,check_recovery=None,
            deadline_unix=None,search_reserve_seconds=5760,recovery_reserve_seconds=6840,clock=None):
    from net_complexity.training.one_shot_pruning import run_one_shot_pruning
    from stochastic_pruning_test import DeploymentTests
    trainer=trainer or run_one_shot_pruning
    reviewer=reviewer or queue.review_source
    tester_class=tester_class or DeploymentTests
    check_recovery=check_recovery or queue.check_completed
    clock=clock or time.time
    compact = manifest["protocol"] == SUB5_PROTOCOL
    if compact:
        validate_grid(manifest)
        limit = clock() + SUB5_SECONDS
        deadline_unix = min(limit, deadline_unix) if deadline_unix is not None else limit
        search_reserve_seconds, recovery_reserve_seconds = 86 * 60, 82 * 60
        if (output / "night_state.json").exists():
            saved = queue.read_json(output / "night_state.json")["operational_time_budget"]
            deadline_unix = min(deadline_unix, saved["deadline_unix"])
            search_reserve_seconds = max(search_reserve_seconds, saved["search_reserve_seconds"])
            recovery_reserve_seconds = max(recovery_reserve_seconds, saved["recovery_and_test_reserve_seconds"])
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
    if compact:
        state["operational_time_budget"].update(
            launcher_term_unix=deadline_unix + 300, launcher_kill_unix=deadline_unix + 600,
            hard_kill_enabled=os.environ.get("SUB5_TIMEOUT_ACTIVE") == "1")
    persist(output,state)
    deferred=False

    def update_reserve(phase, record, started):
        nonlocal search_reserve_seconds, recovery_reserve_seconds
        if not compact:
            return
        elapsed = clock() - started
        record[phase + "_seconds"] = elapsed
        if phase == "search":
            search_reserve_seconds = max(search_reserve_seconds, elapsed + 240)
        else:
            recovery_reserve_seconds = max(recovery_reserve_seconds, elapsed + 240)
        state["operational_time_budget"].update(search_reserve_seconds=search_reserve_seconds,
            recovery_and_test_reserve_seconds=recovery_reserve_seconds)

    def may_start(phase,record):
        nonlocal deferred
        reserve=search_reserve_seconds if phase=="search" else recovery_reserve_seconds
        remaining=deadline_unix-clock() if deadline_unix is not None else float("inf")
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
            new_search = not source.exists()
            search_started = clock() if compact else None
            record["status"]="searching";persist(output,state)
            print(f"[night] {identifier}: lambda_init={row['lambda_init']}, gate_init={row['gate_init']}, "
                  f"soft={soft_drop(manifest,row)}, hard={row['hard_drop']}; {'reuse completed search' if source.exists() else 'search60'}",flush=True)
            if "log_step" in row:
                print(f"[night] {identifier}: log_step={row['log_step']}", flush=True)
            with progress_profile(identifier):
                if not source.exists():
                    trainer(cfg,source,search_only=True,bounded_checkpoints=True,keep_epoch_checkpoints=False)
                review=review_existing_search(source,cfg,manifest,row,reviewer)
                if new_search:
                    update_reserve("search", record, search_started)
                state["searches_completed"]+=1
                record.update(physical_parameters=review["physical_parameters"],
                    search_validation_accuracy=review["validation_accuracy"],selected_search_epoch=review["selected_epoch"],
                    fallback_used=review["fallback_used"])
                if not in_window(review["physical_parameters"],manifest):
                    record["status"]="skipped_parameter_window";persist(output,state)
                    print(f"[night] {identifier}: SKIP {review['physical_parameters']:,}parameters; "
                          "search checkpoint retained, no recovery/test",flush=True)
                    continue
                if not recovery.exists() and not may_start("recovery",record):break
                new_recovery = not recovery.exists()
                recovery_started = clock() if compact else None
                record["status"]="recovering";persist(output,state)
                tester=tester_class(output/"evaluations"/identifier,[identifier],"cuda:0",branches=("inherited",))
                if recovery.exists():
                    check_recovery(recovery,cfg,review);tester.existing(recovery)
                else:
                    trainer(cfg,recovery,reuse_search_from=source,bounded_checkpoints=True,
                        keep_epoch_checkpoints=False,frozen_deployment_callback=tester.callback(cfg))
                branch=check_recovery(recovery,cfg,review)
                test=tester.finish()
                queue.require(test["status"]=="completed" and len(test["runs"])==1,
                              "Recovery test incomplete; retry inference without retraining")
                if new_recovery:
                    update_reserve("recovery", record, recovery_started)
                if compact:
                    final_size = test["runs"][0]["physical_parameters"]
                    queue.require(final_size == review["physical_parameters"] and in_window(final_size, manifest),
                                  "Tested network does not match the selected sub-5M model")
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
        plan = {"target_full_models": count, "maximum_training_epochs": 60*m["max_searches"] + 90*count,
                "parameter_window": m["parameter_window"], "candidates": m["candidates"]}
        if m["protocol"] == SUB5_PROTOCOL:
            plan.update(max_searches=m["max_searches"], stage_deadline_seconds=SUB5_SECONDS)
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
        return execute(m,output,reference_args.dense_source,deadline_unix=args.deadline_unix)


if __name__=="__main__":
    result=main()
    if isinstance(result,dict) and result.get("status")=="exhausted_candidates":
        raise SystemExit(2)

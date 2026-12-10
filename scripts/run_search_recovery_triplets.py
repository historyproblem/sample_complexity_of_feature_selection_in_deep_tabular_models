"""Fresh search -> size check -> three recoveries/tests -> next search."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time

import yaml
from omegaconf import OmegaConf
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"scripts"),str(ROOT/"src")]
import run_stochastic_st_night_target4 as night
import run_quality04_recovery3 as repeat
from net_complexity.training.one_shot_progress import progress_style,progress_profile
queue=night.queue
DEFAULT=ROOT/"configs/experiment/pruning_v3/search_recovery_triplets8.yaml"


def load_config(path=DEFAULT):
    m=yaml.safe_load(Path(path).read_text())
    queue.require(m["protocol"]=="pruning_v3_search_recovery_triplets8_v1"
        and m["config"]=="experiment/pruning_v3/stochastic_st_triplets8", "Wrong triplet protocol/config")
    queue.require((m["max_searches"],len(m["candidates"]),m["search_epochs"],m["recovery_epochs"],
                   m["warmup"],m["cpu_threads"],m["seed"])==(8,8,60,90,10,8,42)
        and m["recovery_seeds"]==[42,43,44] and m["candidate_order_seed"]==20261210,"Expected8searches,3recoveries per accepted source,60+90 and fixed split42")
    queue.require(m["parameter_window"]=={"minimum":17500000,"maximum":23000000},"Size window changed")
    expected={(a,"paper_resnet50",s,h) for a in (.0006,.001) for s in (.000125,.00025) for h in (.0031,.0032)}
    actual={(r["lambda_init"],r["gate_init"],r["soft_drop"],r["hard_drop"]) for r in m["candidates"]}
    queue.require(actual==expected and len({r["id"] for r in m["candidates"]})==8,"Expected the full distinct8candidate grid")
    for row in m["candidates"]:
        queue.require(set(row)=={"id","lambda_init","gate_init","soft_drop","hard_drop"}
                      and row["id"].replace("_", "").isalnum(),"Invalid candidate fields/id")
    return m


def recovery_jobs(row,m,output):
    return [{"id":f"{row['id']}_seed{seed}","seed":seed,
             "output":output/"recoveries"/f"{row['id']}_seed{seed}"/"internal/recovery"} for seed in m["recovery_seeds"]]


def persist(output,state):
    queue.write_json(output/"triplet_state.json",state)
    columns=("id","lambda_init","soft_drop","hard_drop","status","parameters","search_validation_accuracy",
             "selected_search_epoch","fallback_used","mean_test_accuracy","sample_std_test_accuracy")
    with (output/"search_comparison.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader()
        for row in state["candidates"]:writer.writerow({key:row.get(key) for key in columns})
    columns=("search_id","id","seed","status","parameters","validation_accuracy","test_accuracy")
    with (output/"recovery_comparison.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader()
        for row in state["candidates"]:
            for run in row["recoveries"]:writer.writerow({key:run.get(key) for key in columns})


def execute(m,output,dense,*,hours=10,started=None,clock=None,search_reserve=5760,recovery_reserve=6480,
            trainer=None,reviewer=None,tester_class=None,checker=None):
    from net_complexity.training.one_shot_pruning import run_one_shot_pruning
    from stochastic_pruning_test import DeploymentTests
    queue.require(math.isfinite(hours) and hours>=0,"Hours must be finite and nonnegative;0 means no limit")
    queue.require(search_reserve>0 and recovery_reserve>0,"Stage reserves must be positive")
    clock=clock or time.monotonic;started=clock() if started is None else started
    deadline=started+hours*3600 if hours else None
    trainer=trainer or run_one_shot_pruning;reviewer=reviewer or queue.review_source
    tester_class=tester_class or DeploymentTests;checker=checker or repeat.validate_completed
    configs={r["id"]:night.configured(m,r,dense) for r in m["candidates"]}
    output.mkdir(parents=True,exist_ok=True)
    identity={"queue":m,"config_sha256":{k:queue.object_hash(OmegaConf.to_container(v,resolve=True)) for k,v in configs.items()},
              "code_sha256":{name:queue.digest(ROOT/name) for name in (
                "scripts/run_search_recovery_triplets.py","src/net_complexity/training/one_shot_pruning.py",
                "src/net_complexity/training/one_shot_pruning_config.py","scripts/stochastic_pruning_test.py")}}
    receipt=output/"triplet_manifest.json"
    if receipt.exists():queue.require(queue.read_json(receipt)==identity,"Queue/config/code changed; retain original pinned worktree")
    else:queue.write_json(receipt,identity)
    # Audit every existing artifact BEFORE any new fit, including later candidates.
    for row in m["candidates"]:
        source=output/row["id"]/"internal/search";review=None
        if source.exists():review=night.review_existing_search(source,configs[row["id"]],m,row,reviewer)
        for job in recovery_jobs(row,m,output):
            if job["output"].exists():
                queue.require(review is not None,"Recovery exists without its source search")
                checker(job,{"config":configs[row["id"]],"review":review})
    state={"status":"running","searches_completed":0,"completed_triplets":[],"recovery_seeds":m["recovery_seeds"],
           "parameter_window":m["parameter_window"],"hours_from_this_process_start":hours,"hard_timeout":False,
           "candidates":[{**r,"status":"not_attempted","recoveries":[{"search_id":r["id"],"id":j["id"],
              "seed":j["seed"],"status":"not_attempted"} for j in recovery_jobs(r,m,output)]} for r in m["candidates"]]}
    persist(output,state);deferred=False

    def admit(record,phase,reserve):
        nonlocal deferred
        remaining=deadline-clock() if deadline is not None else float("inf")
        if remaining>=reserve:return True
        deferred=True;record["status"]="deferred_"+phase+"_time_budget"
        state["deferred_stage"]={"search_id":record["id"],"phase":phase,"remaining_seconds":remaining,"reserved_seconds":reserve}
        persist(output,state)
        print(f"[triplets] time_budget_reached before {record['id']} {phase}; "
              f"remaining={remaining/3600:.2f}h reserve={reserve/3600:.2f}h; completed artifacts retained",flush=True)
        return False

    try:
        for row,record in zip(m["candidates"],state["candidates"]):
            cfg=configs[row["id"]];source=output/row["id"]/"internal/search"
            if not source.exists() and not admit(record,"search",search_reserve):break
            record["status"]="searching";persist(output,state)
            if not source.exists():
                print(f"[triplets] {row['id']}: search60 lambda0={row['lambda_init']} "
                      f"soft={row['soft_drop']} hard={row['hard_drop']}",flush=True)
                with progress_profile(row["id"]):
                    trainer(cfg,source,search_only=True,bounded_checkpoints=True,keep_epoch_checkpoints=False)
            review=night.review_existing_search(source,cfg,m,row,reviewer)
            state["searches_completed"]+=1
            record.update(parameters=review["physical_parameters"],search_validation_accuracy=review["validation_accuracy"],
                          selected_search_epoch=review["selected_epoch"],fallback_used=review["fallback_used"])
            if not night.in_window(review["physical_parameters"],m):
                record["status"]="skipped_parameter_window";persist(output,state)
                print(f"[triplets] {row['id']}: SKIP P={review['physical_parameters']:,}; source checkpoint retained",flush=True)
                continue
            planned=recovery_jobs(row,m,output)
            remaining_fits=sum(not j["output"].exists() for j in planned)
            if remaining_fits and not admit(record,"recovery_triplet",remaining_fits*recovery_reserve):break
            # A started triplet always finishes: no deadline check between its seeds.
            record["status"]="recovering_triplet";persist(output,state)
            cell={"config":cfg,"review":review}
            for job,run in zip(planned,record["recoveries"]):
                queue.require(night.review_existing_search(source,cfg,m,row,reviewer)==review,"Search changed after selection")
                tester=tester_class(output/"evaluations"/job["id"],[job["id"]],"cuda:0",branches=("inherited",))
                run["status"]="recovering";persist(output,state)
                if job["output"].exists():
                    checker(job,cell);tester.existing(job["output"])
                else:
                    print(f"[triplets] {job['id']}: inherited90 then official test",flush=True)
                    with progress_profile(job["id"]):
                        trainer(cfg,job["output"],reuse_search_from=source,recovery_training_seed=job["seed"],
                            bounded_checkpoints=True,keep_epoch_checkpoints=False,frozen_deployment_callback=tester.callback(cfg))
                branch=checker(job,cell);test=tester.finish()
                queue.require(test["status"]=="completed" and len(test["runs"])==1,"Official test incomplete; queue stopped")
                run.update(status="completed",parameters=review["physical_parameters"],
                           validation_accuracy=branch["validation"]["accuracy"],test_accuracy=test["runs"][0]["test"]["accuracy"])
                persist(output,state)
                print(f"[triplets] {job['id']}: test={run['test_accuracy']:.2%}; P={run['parameters']:,}",flush=True)
            scores=[run["test_accuracy"] for run in record["recoveries"]]
            record.update(status="completed",mean_test_accuracy=statistics.mean(scores),sample_std_test_accuracy=statistics.stdev(scores))
            state["completed_triplets"].append(row["id"]);persist(output,state)
            print(f"[triplets] {row['id']}: COMPLETE3/3 mean_test={statistics.mean(scores):.2%} "
                  f"sample_std={100*statistics.stdev(scores):.3f}pp; next search",flush=True)
        state["status"]="time_budget_reached" if deferred else "grid_completed"
        state["attributed_training_epochs"]=60*state["searches_completed"]+90*sum(
            run["status"]=="completed" for row in state["candidates"] for run in row["recoveries"])
        persist(output,state)
        print(f"[triplets] {state['status']}: searches={state['searches_completed']}/8, "
              f"complete_triplets={len(state['completed_triplets'])}; results={output/'recovery_comparison.csv'}",flush=True)
        return state
    except BaseException as exc:
        state.update(status="failed_or_interrupted",error=f"{type(exc).__name__}: {exc}")
        persist(output,state);raise


def main(argv=None):
    started=time.monotonic()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=DEFAULT)
    parser.add_argument("--shared-root",type=Path,default=Path.cwd())
    parser.add_argument("--output",type=Path)
    parser.add_argument("--reference-archive",type=Path)
    parser.add_argument("--hours",type=float,default=10,help="Hours from THIS invocation;0 disables time admission")
    parser.add_argument("--dry-run",action="store_true")
    parser.add_argument("--inspect",action="store_true")
    args=parser.parse_args(argv);m=load_config(args.config);shared=args.shared_root.resolve()
    queue.require(math.isfinite(args.hours) and args.hours>=0,"Hours must be finite and nonnegative")
    output=(args.output or shared/m["output"]).resolve()
    if args.dry_run:
        plan={"max_searches":8,"recoveries_per_accepted_search":3,"recovery_seeds":m["recovery_seeds"],
              "search_epochs":60,"recovery_epochs":90,"epochs_per_model":150,"hours":args.hours,
              "parameter_window":m["parameter_window"],"order":"search -> size -> recovery/test x3 -> next search",
              "candidates":m["candidates"]}
        print(json.dumps(plan,indent=2));return plan
    import torch
    queue.require(torch.cuda.is_available(),"CUDA required; no CPU/MPS training")
    torch.set_num_threads(8);os.chdir(shared)
    paths=[shared/m["reference_output"],shared/"outputs/baseline/one_shot_dense_reference_seed42",
           shared/"outputs/runs/epoch_split_dense_reference_seed42_fresh"]
    dense=next((p for p in paths if night.fresh.matching_reference(p,m)),paths[0])
    reference_args=argparse.Namespace(output=output/"reference_cache",dense_source=dense,
        reference_archive=(args.reference_archive or shared/"data"/night.fresh.REFERENCE_ARCHIVE).resolve())
    night.fresh.prepare_reference(m,reference_args)
    for row in m["candidates"]:
        cfg=night.configured(m,row,reference_args.dense_source);inputs=queue.validate_inputs(cfg)
        queue.require(inputs["sha256"]==m["reference_sha256"] and inputs["initializer_model_state_hash"]==m["initializer_model_state_hash"],
                      "Immutable reference/initializer changed")
    if args.inspect:
        print("[triplets] All8recipes and immutable inputs verified; no training",flush=True);return
    output.mkdir(parents=True,exist_ok=True)
    with queue.queue_lock(output),progress_style(heartbeat_seconds=120,detailed_epochs=False):
        return execute(m,output,reference_args.dense_source,hours=args.hours,started=started)


if __name__=="__main__":
    main()

"""Three independent90epoch recoveries from one fixed quality_04 search."""
import argparse
import csv
import json
import os
from pathlib import Path
import statistics
import sys

import yaml
from omegaconf import OmegaConf
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"scripts"),str(ROOT/"src")]
import run_stochastic_st_night_target4 as night
from net_complexity.training.one_shot_pruning_config import validate_config
from net_complexity.training.one_shot_progress import progress_style,progress_profile
queue=night.queue
DEFAULT=ROOT/"configs/experiment/pruning_v3/quality04_recovery_seeds3.yaml"


def load_config(path=DEFAULT):
    m=yaml.safe_load(Path(path).read_text())
    queue.require(m["protocol"]=="pruning_v3_quality04_recovery_seeds3_v1"
        and m["source_id"]=="quality_04" and m["recovery_seeds"]==[43,44,45]
        and (m["recovery_epochs"],m["search_epochs_reused"],m["cpu_threads"])==(90,60,8),
        "Expected only quality_04, three new recovery seeds43/44/45,90epochs each")
    queue.require(m["source"]=="outputs/runs/pruning_stochastic_large_quality8_20261208_164929/quality_04/internal/search"
        and m["source_study"]=="configs/experiment/pruning_v3/large_quality8_candidates.yaml", "Source study/path changed")
    queue.require(m["source_pins"]=={"expected_parameters":21847263,"expected_remaining_channels":7275,
        "selected_epoch":37,"selected_checkpoint_sha256_prefix":"46e1bd4252b7ff08",
        "expected_validation_accuracy":.9166,"expected_fallback":False}, "Source identity pins changed")
    return m


def jobs(m,output):
    return [{"id":f"quality_04_seed{seed}","seed":seed,
             "output":output/f"quality_04_seed{seed}"/"internal/recovery"} for seed in m["recovery_seeds"]]


def prepare_source(m,shared):
    source=shared/m["source"]
    missing=[name for name in queue.SOURCE_FILES if not (source/name).is_file()]
    queue.require(not missing,f"Missing immutable quality_04 search files: {source}; {', '.join(missing)}. "
                  "No search is restarted and no recovery has started.")
    saved=OmegaConf.load(source/"resolved_config.yaml");validate_config(saved)
    study=night.load_manifest(ROOT/m["source_study"])
    row=next(r for r in study["candidates"] if r["id"]==m["source_id"])
    row={**row,**m["source_pins"]}
    cfg=night.configured(study,row,Path(saved.accuracy_guided.initializer.path).parent)
    queue.require(queue.canonical(cfg)==queue.canonical(saved),"Saved quality_04 training recipe differs")
    inputs=queue.validate_inputs(cfg)
    queue.require(inputs["sha256"]==study["reference_sha256"]
        and inputs["initializer_model_state_hash"]==study["initializer_model_state_hash"], "Reference/initializer changed")
    review=queue.review_source(source,cfg,study,row,from_old_queue=False)
    print(f"[recovery-only] verified quality_04: P={review['physical_parameters']:,}, "
          f"search_epoch={review['selected_epoch']}; seeds43/44/45; no new search",flush=True)
    return {"source":source,"config":cfg,"study":study,"row":row,"review":review}


def validate_completed(job,cell):
    branch=queue.check_completed(job["output"],cell["config"],cell["review"])
    queue.require(branch["training_seed"]==job["seed"],"Completed recovery training seed differs")
    queue.require(branch["initialization"]=="selected_surviving_state","Expected inherited search weights")
    return branch


def persist(output,state):
    queue.write_json(output/"recovery_state.json",state)
    fields=("id","seed","status","parameters","validation_accuracy","test_accuracy")
    with (output/"recovery_comparison.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for row in state["runs"]:writer.writerow({key:row.get(key) for key in fields})


def execute(m,shared,output,cell,*,stage="run",trainer=None,tester_class=None,checker=None):
    from net_complexity.training.one_shot_pruning import run_one_shot_pruning
    from stochastic_pruning_test import DeploymentTests
    trainer=trainer or run_one_shot_pruning;tester_class=tester_class or DeploymentTests
    checker=checker or validate_completed
    planned=jobs(m,output);output.mkdir(parents=True,exist_ok=True)
    identity={"queue":m,"source_review":cell["review"],
        "config_sha256":queue.object_hash(OmegaConf.to_container(cell["config"],resolve=True)),
        "code_sha256":{name:queue.digest(ROOT/name) for name in (
            "scripts/run_quality04_recovery3.py","src/net_complexity/training/one_shot_pruning.py",
            "src/net_complexity/training/one_shot_pruning_config.py","scripts/stochastic_pruning_test.py")}}
    path=output/"recovery_manifest.json"
    if path.exists():queue.require(queue.read_json(path)==identity,"Queue/source/code changed; use a fresh output")
    else:queue.write_json(path,identity)
    for job in planned:
        if job["output"].exists():checker(job,cell)
    state={"status":"running","search_training_epochs":0,"new_recovery_epochs_allocated":270,
           "source":str(cell["source"]),"runs":[{"id":j["id"],"seed":j["seed"],"status":"not_started"} for j in planned]}
    persist(output,state)
    try:
        for job,record in zip(planned,state["runs"]):
            target=job["output"]
            if stage=="test" and not target.exists():continue
            queue.require(queue.review_source(cell["source"],cell["config"],cell["study"],cell["row"],
                          from_old_queue=False)==cell["review"],"Search artifacts changed after preflight")
            tester=tester_class(output/"evaluations"/job["id"],[job["id"]],"cuda:0",branches=("inherited",))
            record["status"]="recovering";persist(output,state)
            if target.exists():
                checker(job,cell);tester.existing(target)
            else:
                print(f"[recovery-only] {job['id']}: inherited90 then official test",flush=True)
                with progress_profile(job["id"]):
                    trainer(cell["config"],target,reuse_search_from=cell["source"],
                        recovery_training_seed=job["seed"],bounded_checkpoints=True,keep_epoch_checkpoints=False,
                        frozen_deployment_callback=tester.callback(cell["config"]))
            branch=checker(job,cell);test=tester.finish()
            queue.require(test["status"]=="completed" and len(test["runs"])==1,"Official test incomplete; no next training")
            record.update(status="completed",parameters=cell["review"]["physical_parameters"],
                validation_accuracy=branch["validation"]["accuracy"],test_accuracy=test["runs"][0]["test"]["accuracy"])
            persist(output,state)
            print(f"[recovery-only] {job['id']}: test={record['test_accuracy']:.2%}; P={record['parameters']:,}",flush=True)
        scores=[r["test_accuracy"] for r in state["runs"] if r["status"]=="completed"]
        state["status"]="completed" if len(scores)==3 else "test_only_incomplete"
        state["new_seeds_summary"]={"count":len(scores),"mean_test_accuracy":statistics.mean(scores) if scores else None,
            "sample_std_test_accuracy":statistics.stdev(scores) if len(scores)>1 else None,
            "includes_original_seed42":False}
        persist(output,state)
        print(f"[recovery-only] {state['status']}: {len(scores)}/3 new recoveries; "
              f"results={output/'recovery_comparison.csv'}",flush=True)
        if len(scores)==3:
            print(f"[recovery-only] new seeds43/44/45 mean_test={statistics.mean(scores):.2%}; "
                  f"sample_std={100*statistics.stdev(scores):.3f}pp; original seed42 not included",flush=True)
        return state
    except BaseException as exc:
        state.update(status="failed_or_interrupted",error=f"{type(exc).__name__}: {exc}")
        persist(output,state);raise


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=DEFAULT)
    parser.add_argument("--shared-root",type=Path,default=Path.cwd())
    parser.add_argument("--output",type=Path)
    parser.add_argument("--stage",choices=("run","inspect","test"),default="run")
    parser.add_argument("--dry-run",action="store_true")
    args=parser.parse_args(argv);m=load_config(args.config);shared=args.shared_root.resolve()
    output=(args.output or shared/m["output"]).resolve()
    if args.dry_run:
        plan={"source":m["source"],"new_search_epochs":0,"recoveries":3,"recovery_seeds":m["recovery_seeds"],
              "new_training_epochs":270,"epochs_per_model_including_reused_search":150,"test_after_each_recovery":True}
        print(json.dumps(plan,indent=2));return plan
    import torch
    queue.require(torch.cuda.is_available(),"CUDA required; no local CPU/MPS training")
    torch.set_num_threads(8);os.chdir(shared)
    cell=prepare_source(m,shared)
    if args.stage=="inspect":return {"status":"verified","source_review":cell["review"]}
    output.mkdir(parents=True,exist_ok=True)
    with queue.queue_lock(output),progress_style(heartbeat_seconds=120,detailed_epochs=False):
        return execute(m,shared,output,cell,stage=args.stage)


if __name__=="__main__":
    main()

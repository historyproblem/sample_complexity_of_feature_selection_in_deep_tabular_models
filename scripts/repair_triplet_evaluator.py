"""Resume with a fixed artifact reader and byte-identical pinned training code."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

BRANCH="origin/feature/resnet50-night-target4"
READER="scripts/evaluate_one_shot_pruning_test.py"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_training_code(tree,output):
    """Never migrate or weaken an old queue's identity receipt."""
    identity=json.loads((output/"triplet_manifest.json").read_text())
    hashes=identity["code_sha256"]
    if not hashes:raise ValueError("Missing pinned training code hashes")
    for name,wanted in hashes.items():
        if digest(tree/name)!=wanted:raise ValueError(f"Pinned training code differs: {name}; receipt NOT modified")
    reader=(tree/READER).read_bytes()
    compile(reader.decode("utf-8"),str(tree/READER),"exec")
    if b"def artifact_branch_plan(" not in reader:raise ValueError("Reader lacks the audited recovery seed fix")
    return {"critical_training_code_hashes_unchanged":True,"triplet_receipt_modified":False,
            "checkpoint_or_prediction_files_modified":False,"reader_sha256":digest(tree/READER)}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tree",type=Path,help="New source worktree location; defaults to a unique path")
    parser.add_argument("--output",type=Path,default=Path("outputs/runs/pruning_search_triplets_20261210_171445"))
    parser.add_argument("--hours",type=float,default=10)
    parser.add_argument("--commit",default=BRANCH)
    parser.add_argument("--check-only",action="store_true",help="Create/verify the fixed worktree without launching training")
    args=parser.parse_args(argv);shared=Path.cwd().resolve();output=args.output.resolve()
    if sys.platform!="linux" and not args.check_only:
        raise RuntimeError("Run this command on the CUDA server, not the local Mac")
    if sys.platform=="linux":
        running=subprocess.run(["pgrep","-u",str(os.getuid()),"-f","[r]un_search_recovery_triplets[.]py"],capture_output=True,text=True)
        if running.returncode==0:raise RuntimeError("Training queue already running; no second queue started")
        if running.returncode!=1:raise RuntimeError("Could not check running training queues")
    tree=(args.tree or shared/"outputs/pro_model_review"/f"triplet_seed_fix_{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}").resolve()
    commit=subprocess.check_output(["git","rev-parse",args.commit],text=True).strip()
    subprocess.run(["git","worktree","add","--detach",str(tree),commit],check=True)
    report=verify_training_code(tree,output)
    report.update(fix_commit=commit,source_worktree=str(tree),old_worktree_modified=False)
    (output/"evaluator_seed_fix.json").write_text(json.dumps(report,indent=2)+"\n")
    print("Fixed reader verified; ALL pinned training code hashes match the existing queue.",flush=True)
    if args.check_only:return report
    fd,path=tempfile.mkstemp(prefix="pruning_search_triplets_continue_fixed_",suffix=".log",dir=shared)
    env=dict(os.environ);env.update(OMP_NUM_THREADS="8",MKL_NUM_THREADS="8",OPENBLAS_NUM_THREADS="8")
    command=["nohup",str(shared/".venv/bin/python"),"-u",str(tree/"scripts/run_search_recovery_triplets.py"),
             "--shared-root",str(shared),"--output",str(output),"--hours",str(args.hours),
             "--reference-archive",str(shared/"data/epoch_split_dense_reference_seed42_fresh_upload.tar.gz")]
    with os.fdopen(fd,"wb") as log:
        process=subprocess.Popen(command,cwd=shared,env=env,stdin=subprocess.DEVNULL,stdout=log,
                                 stderr=subprocess.STDOUT,start_new_session=True)
    print(f"Training continuation PID={process.pid}; log={path}",flush=True)
    os.execvp("tail",["tail","-F",path])


if __name__=="__main__":
    main()

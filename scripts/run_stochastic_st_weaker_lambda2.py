"""Two weaker INITIAL adaptive lambdas; full60+90/test cycles by default."""
import argparse
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
import subprocess

import yaml

import run_stochastic_st_full4 as launcher
from run_stochastic_st_followup import ROOT, load_study

DEFAULT_CONFIG = ROOT / "configs/experiment/pruning_v3/stochastic_st_weaker_lambda2.yaml"
MOBILE_TEST_CONFIG = ROOT / "configs/evaluation/completed_mobilenet_first.yaml"


def mobile_test_step(shared, *, check_only=False):
    import torch
    from run_resnet_recovery4_then_mobilenet8 import run_child
    if not check_only and not torch.cuda.is_available():
        raise ValueError("CUDA required; no local CPU/MPS test")
    spec = yaml.safe_load(MOBILE_TEST_CONFIG.read_text())
    commit = spec["runtime_commit"]
    runtime = shared / "outputs/pro_model_review" / f"mobilenet_runtime_{commit[:7]}"
    if not runtime.exists():
        runtime.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "-C", str(shared), "worktree", "add", "--detach", str(runtime), commit], check=True)
    actual = subprocess.check_output(["git", "-C", str(runtime), "rev-parse", "HEAD"], text=True).strip()
    if actual != commit or subprocess.check_output(["git", "-C", str(runtime), "diff", "HEAD", "--name-only"], text=True).strip():
        raise ValueError("Pinned MobileNet code differs")
    command = [sys.executable, "-u", str(ROOT / "scripts/evaluate_completed_mobilenet.py"),
               "--shared-root", str(shared), "--runtime-root", str(runtime), "--spec", str(MOBILE_TEST_CONFIG)]
    if check_only:
        command.append("--check-only")
    run_child(command, cwd=shared)
    return {"status": "checkpoint_checked" if check_only else "completed",
            "result": str(shared / spec["output"] / "test_result.json")}


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--shared-root", type=Path)
    parser.add_argument("--stage", choices=("run", "search", "inspect", "test"), default="run")
    parser.add_argument("--mobile-test-only", action="store_true")
    parser.add_argument("--skip-mobile-test", action="store_true")
    args, remaining = parser.parse_known_args(sys.argv[1:] if argv is None else argv)
    shared = (args.shared_root or Path.cwd()).resolve()
    has = lambda flag: any(value.split("=", 1)[0] == flag for value in remaining)
    if has("--help") or has("-h"):
        return launcher.main(remaining, default_config=DEFAULT_CONFIG, default_stage="run")
    mobile = yaml.safe_load(MOBILE_TEST_CONFIG.read_text())
    mobile_plan = {"run_id": mobile["run_id"], "physical_parameters": mobile["expected_parameters"],
                   "training_epochs": 0, "bn_recalibration": False, "dataset": "TinyImageNet200_official_val_10000"}
    if args.mobile_test_only:
        if has("--dry-run"):
            print(json.dumps({"completed_mobile_test": mobile_plan, "new_training_epochs": 0}, indent=2))
            return {"completed_mobile_test": mobile_plan, "new_training_epochs": 0}
        return mobile_test_step(shared)
    remaining += ["--stage", args.stage]
    if args.shared_root is not None:
        study = load_study(DEFAULT_CONFIG)
        if not has("--output"):
            remaining += ["--output", str(shared / study["output"])]
        if not has("--dense-source"):
            candidates = [shared / study["reference_output"],
                          shared / "outputs/baseline/one_shot_dense_reference_seed42",
                          shared / "outputs/runs/epoch_split_dense_reference_seed42_fresh"]
            dense = (next((p for p in candidates if launcher.matching_reference(p, study)), candidates[0])
                     if not has("--dry-run") else candidates[0])
            remaining += ["--dense-source", str(dense)]
        if not has("--reference-archive"):
            remaining += ["--reference-archive", str(shared / launcher.REFERENCE_ARCHIVE)]
        if not has("--dry-run"):
            os.chdir(shared)
    if has("--dry-run"):
        with redirect_stdout(io.StringIO()):
            plan = launcher.main(remaining, default_config=DEFAULT_CONFIG, default_stage="run")
        plan["completed_mobile_test"] = mobile_plan if not args.skip_mobile_test and args.stage == "run" else None
        print(json.dumps(plan, indent=2))
        return plan
    if not args.skip_mobile_test and args.stage in {"run", "inspect"}:
        mobile_test_step(shared, check_only=args.stage == "inspect")
    return launcher.main(remaining, default_config=DEFAULT_CONFIG, default_stage="run")


if __name__ == "__main__":
    main()

"""Two weaker INITIAL adaptive lambdas; full60+90/test cycles by default."""
import argparse
import os
from pathlib import Path
import sys

import run_stochastic_st_full4 as launcher
from run_stochastic_st_followup import ROOT, load_study

DEFAULT_CONFIG = ROOT / "configs/experiment/pruning_v3/stochastic_st_weaker_lambda2.yaml"


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--shared-root", type=Path)
    args, remaining = parser.parse_known_args(sys.argv[1:] if argv is None else argv)
    if args.shared_root is not None:
        shared = args.shared_root.resolve()
        study = load_study(DEFAULT_CONFIG)
        has = lambda flag: any(value.split("=", 1)[0] == flag for value in remaining)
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
    return launcher.main(remaining, default_config=DEFAULT_CONFIG, default_stage="run")


if __name__ == "__main__":
    main()

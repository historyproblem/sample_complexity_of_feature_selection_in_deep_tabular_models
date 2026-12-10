# Three additional quality_04 recovery seeds

Config: `configs/experiment/pruning_v3/quality04_recovery_seeds3.yaml`.
Driver: `scripts/run_quality04_recovery3.py`.

Only quality_04 (21,847,263parameters), three NEW recoveries with seeds43/44/45.
Existing seed42/test93.83% and all original artifacts are retained. The source is
`outputs/runs/pruning_stochastic_large_quality8_20261208_164929/quality_04/internal/search`,
selectedepoch37/checkpointSHA-prefix46e1bd4252b7ff08/preBNvalidation91.66%/fallbackfalse,
7275/7552channels retained. All source files, raw finiteFP32weights, mask/export/
split/reference/initializer identities and exact scientific recipe are checked
before any new training. Missing/changed inputs BLOCK without starting search.

Each repeat inherits the SAME learned search weights and mask, then performs
BN200/train-only calibration and90epoch recovery with freshAdamW/cosine90.
Recovery seed changes augmentation/shuffle and BNcalibration randomness; split
seed42 is retained. The implementation uses the existing recovery_training_seed
API. No weight reinitialization and no extension of the completed150epoch model.
Each path is60reusedsearch+90recovery=150; total NEWtraining270epochs/~4.5-5hours
on the previous GPU. Seed42is not trained again. The original search used internal
Gumbel-hard/ST(beta1/T1); compact recovery has no gates/penalty, controllerprovenance
held. Model optimizer/schedule/LS0/other parameters are unchanged.

The selected frozen deployment is official-tested IMMEDIATELY after each recovery,
without training/BN updates. Errors stop before next fit; compatible completed
recoveries/tests are reused, partial training refused. Inference-only --stage test
never starts a fit. Default --stage run executes the three new recoveries.
--stage inspect checks source inputs without fitting; --dry-run previews budget
without GPU/data. Test-informed exploration: report all seeds, use validation for
checkpoint choice, do not report the besttestseed as the method mean.

## Server command

Run from the existing repository root with its installed .venv and preparedCIFAR.
No dependencies/data installation or expensive synthetic preflight is repeated.
The script performs its own source/recipe preflight before fitting. New source
worktree/output isolates the repeats from the original completed jobs. The queue
ends after its three recoveries/tests; no old wall-clock deadline is reused.

```sh
(
  set -e
  if pgrep -u "$(id -u)" -f '[r]un_stochastic_st_night_target4[.]py|[r]un_quality04_recovery3[.]py' >/dev/null; then
    echo "A training queue is already running; no second queue started."
    exit 1
  fi
  rec_stamp=$(date +%Y%m%d_%H%M%S)
  rec_tree="outputs/pro_model_review/quality04_recovery3_${rec_stamp}"
  rec_output="outputs/runs/pruning_quality04_recovery3_${rec_stamp}"
  rec_log=$(mktemp --suffix=.log "$PWD/pruning_quality04_recovery3_XXXXXXXX")

  git fetch origin
  git worktree add --detach "$rec_tree" origin/feature/resnet50-night-target4

  nohup env OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 \
    .venv/bin/python -u "$rec_tree/scripts/run_quality04_recovery3.py" \
      --shared-root "$PWD" --output "$rec_output" \
    > "$rec_log" 2>&1 < /dev/null &

  echo "PID=$!; log=$rec_log; output=$rec_output"
  tail -F "$rec_log"
)
```

The log file is created BEFORE nohup; tail-F avoids the earlier file-creationrace.
Keep the source worktree and output path for reuse. Source validation happens at
startup AND before each repeat, completed seed/source/architecture/ledger/BNpolicy
are verified before any new fit. Fullinput/test failures are retained and reported.

Outputs: recovery_state.json, recovery_comparison.csv, recovery_manifest.json;
`quality_04_seed<seed>/internal/recovery/inherited/deployment.pt`;
`evaluations/quality_04_seed<seed>/test_evaluation/` with frozen test reports/NPZ.
Summary mean/sampleSTD covers the THREE new seeds only (explicit flag), original
seed42remains in its existing report. Combine allfour only when reporting allseeds.

# Night grid: search followed by three recovery repetitions

Manifest: `configs/experiment/pruning_v3/search_recovery_triplets8.yaml`.
Driver: `scripts/run_search_recovery_triplets.py`.

| Order | Initial lambda | Soft, pp | Hard, pp |
| --- | ---: | ---: | ---: |
| 1 | 0.0006 | 0.0125 | 0.31 |
| 2 | 0.0006 | 0.025 | 0.31 |
| 3 | 0.001 | 0.0125 | 0.32 |
| 4 | 0.001 | 0.025 | 0.32 |
| 5 | 0.0006 | 0.0125 | 0.32 |
| 6 | 0.001 | 0.025 | 0.31 |
| 7 | 0.0006 | 0.025 | 0.32 |
| 8 | 0.001 | 0.0125 | 0.31 |

This is the full 2x2x2 grid, shuffled once with order seed 20261210. Initial lambda
0.0006 is intermediate between the previously tested 0.0003 and 0.001. Its auto
step is recalculated by the existing rule. Hard thresholds probe the region of
previous 21-22M results. Row 8 repeats the quality_04 recipe as a fresh search
control. Sizes and quality are not guaranteed; comparisons are exploratory.

Only initial lambda, soft and hard vary. Keep P(open) approximately 0.9801597,
logit jitter 0.02, internal Gumbel-hard/ST with beta=1 and T=1, deterministic
inference at threshold 0.5, warmup 10, auto step, lambda bounds 1e-8..80,
min_keep_ratio=0.08, LS0, entropy coefficient 0, and the original optimizer,
learning rate, weight decay, seed 42, reference and zero-epoch initializer.

## Execution order

1. Train a fresh 60-epoch search from the shared zero-epoch initializer.
2. Select by validation from epochs 31-60, before BN calibration; the same window
   applies to feasible and fallback selection. Check the physical parameter count.
3. Outside 17,500,000..23,000,000 inclusive: retain the selected weights and export,
   skip recovery/test and proceed to the next search.
4. Inside the window: inherited recovery 90 epochs with seed 42, then frozen
   official test; repeat from the SAME search weights/mask with seed 43/test and
   seed 44/test. Each recovery has fresh AdamW/cosine90 and train-only BN200.
5. Proceed to the next search only after all three tests succeed.

All three scores and their mean/sample standard deviation are reported. Test
scores never determine acceptance or continuation. Each predictor has a budget
of 60 search + 90 recovery = 150 epochs. A full triplet costs 330 actual epochs
because its search is shared. On the previous GPU that is about 5.8-6 hours.
The entire grid could cost 2640 epochs if all eight searches qualify; these are
candidates for a bounded night queue, not eight promised overnight completions.
No accepted candidates would cost 480 search epochs.

## Time and continuation

`--hours 10` gives a SOFT limit relative to this process start, including startup
checks. It never uses old file timestamps. Use 12 for a longer window or 0 for
no admission limit. Before a new search require 1.6 hours remaining. Before a
new triplet require 5.4 hours (3 x 1.8); completed seeds reduce that reserve.
Once started, a triplet finishes all three recoveries even if slower hardware
causes an overrun. No hard kill or mid-epoch interruption is used.

With ten hours, roughly one full triplet plus additional searches is realistic.
The next accepted search may wait for recovery if another triplet cannot fit.
On `time_budget_reached`, weights and deployments stay on disk. Continue with the
SAME pinned source worktree/output and a new hours window. Completed fits/tests
are reused; partial or incompatible fits are refused before any new training.
Errors and failed tests stop the queue. Changing hours does not change scientific
identity pins or restart completed searches.

## Server command

Run from the existing repository root, using the installed .venv and prepared
CIFAR10. All eight recipes and immutable reference inputs are checked before
training. The uploaded archive restores the original reference/initializer only
if needed; no dense baseline is trained. Old results are untouched. The log is
created before nohup and tail uses -F to avoid the previous creation race.

```sh
(
  set -e
  if pgrep -u "$(id -u)" -f '[r]un_stochastic_st_night_target4[.]py|[r]un_quality04_recovery3[.]py|[r]un_search_recovery_triplets[.]py' >/dev/null; then
    echo "A training queue is already running; no second queue started."
    exit 1
  fi
  trip_stamp=$(date +%Y%m%d_%H%M%S)
  trip_tree="outputs/pro_model_review/search_triplets_${trip_stamp}"
  trip_output="outputs/runs/pruning_search_triplets_${trip_stamp}"
  trip_log=$(mktemp --suffix=.log "$PWD/pruning_search_triplets_XXXXXXXX")

  git fetch origin
  git worktree add --detach "$trip_tree" origin/feature/resnet50-night-target4

  nohup env OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 \
    .venv/bin/python -u "$trip_tree/scripts/run_search_recovery_triplets.py" \
      --shared-root "$PWD" --output "$trip_output" --hours 10 \
      --reference-archive "$PWD/data/epoch_split_dense_reference_seed42_fresh_upload.tar.gz" \
    > "$trip_log" 2>&1 < /dev/null &

  echo "PID=$!; log=$trip_log; output=$trip_output"
  tail -F "$trip_log"
)
```

Source weights: `<trial>/internal/search/selected_checkpoint.pt`.
Deployments: `recoveries/<trial>_seed<seed>/internal/recovery/inherited/deployment.pt`.
Frozen tests: `evaluations/<trial>_seed<seed>/test_evaluation/`.
Progress: `triplet_state.json`, `search_comparison.csv`, `recovery_comparison.csv`.
Identity pins: `triplet_manifest.json`.

`--dry-run` previews without GPU/data. `--inspect` validates inputs on the CUDA
server without fitting. No real model training or inference is run locally.

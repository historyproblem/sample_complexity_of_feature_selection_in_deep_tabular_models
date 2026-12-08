# Eight large ResNet quality candidates, stop after four full models

Manifest: `configs/experiment/pruning_v3/large_quality8_candidates.yaml`.
Base: `configs/experiment/pruning_v3/stochastic_st_large_quality8.yaml`.
Use the existing bounded night queue with an explicit `--config`.

| Order / ID | Initial lambda | Soft, percentage points | Hard, percentage points |
| --- | ---: | ---: | ---: |
| 1 / quality_01 | 0.001 | 0.0125 | 0.36 |
| 2 / quality_02 | 0.0003 | 0.025 | 0.36 |
| 3 / quality_03 | 0.001 | 0.025 | 0.36 |
| 4 / quality_04 | 0.001 | 0.0125 | 0.31 |
| 5 / quality_05 | 0.0003 | 0.0125 | 0.36 |
| 6 / quality_06 | 0.0003 | 0.0125 | 0.31 |
| 7 / quality_07 | 0.001 | 0.025 | 0.31 |
| 8 / quality_08 | 0.0003 | 0.025 | 0.31 |

This is the full2x2x2grid, stored in the user's approved shuffled order. The
separate order seed is20261207; training seed remains42. YAML stores tolerances
as fractions: soft0.000125/0.00025 and hard0.0031/0.0036.

Unchanged: original P(open)~0.9801597 with Gaussian logit jitter0.02; internal
Gumbel-hard/ST with beta1 and T1 during search; deterministic evaluation0.5;
adaptive lambda enabled, auto step, warmup10, bounds1e-8..80; floor0.08;
LS0/entropy0, AdamW/LR0.001/wd0.0005/gatedecay0, seed42 and shared zero-epoch
initializer/reference. Smaller initial lambda still derives a larger auto step:
0.0003 -> factor2.833269, 0.001 ->2.511886. No size/quality guarantee.

Each candidate completes search60. Both feasible/fallback selection remain
validation-only over epochs31-60/preBN. THEN the physical selected parameter
count is checked against17,500,000..23,000,000 inclusive (18..22.5M with0.5M
tolerance), preserving the existing operational window for the18-22M target.
Outside: retain selected weights/export, skip BOTH recovery and test. Inside:
inherited90epoch recovery, train-only BN200/fresh optimizer/cosine90, immediately
frozen official test without training/BN updates. Stop after4full models, or8
searches with exhausted_candidates/exit2 if fewer qualify. No ninth search, no
test-quality-based acceptance. All attempts remain visible. Exploratory tests.

Per-model path max150epochs; queue min600if first4qualify, max840=8x60+4x90.
All misses cost480search epochs. Incomplete searches/recoveries are retained
and block before new fits; compatible completed jobs/tests are reused.
This is a NEW queue, not a continuation of already consumed training budgets.
Old12candidate manifests and existing server worktrees remain unchanged.

## Server command

Run from the existing repository root with its `.venv`; no dependency bootstrap.
Use a new detached worktree and a unique output, leaving old artifacts intact.
Run this after the current GPU training has stopped/finished; this command does
not terminate another queue. No new dense baseline is trained: existing pinned
reference/zero-epoch initializer or the existing uploaded archive is required.

```sh
quality_stamp=$(date +%Y%m%d_%H%M%S)
quality_tree="outputs/pro_model_review/large_quality8_${quality_stamp}"
quality_log="pruning_large_quality8_${quality_stamp}.log"
quality_output="outputs/runs/pruning_stochastic_large_quality8_${quality_stamp}"

if git fetch origin &&
   git worktree add --detach "$quality_tree" origin/feature/resnet50-night-target4; then
  nohup env OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 \
    .venv/bin/python -u "$quality_tree/scripts/run_stochastic_st_night_target4.py" \
      --config "$quality_tree/configs/experiment/pruning_v3/large_quality8_candidates.yaml" \
      --shared-root "$PWD" --output "$quality_output" \
    > "$quality_log" 2>&1 < /dev/null &
  tail -f "$quality_log"
fi
```

Progress: `night_state.json`; all rows including skips: `night_comparison.csv`
(now includes per-candidate soft_drop); identity pins: `night_manifest.json`.
Search weights: `<id>/internal/search/selected_checkpoint.pt`.
Deployment: `<id>/internal/recovery/inherited/deployment.pt`.
Tests: `evaluations/<id>/test_evaluation/`.

For preview add `--dry-run`; it requires no GPU/data and creates no output.
For source/input preflight only add `--inspect` (CUDA server). To reuse completed
results, use the same output and the same pinned source worktree instead of
creating another timestamp. Do not edit code/configs of an active queue.

## Fresh server, archives under data/, about ten hours available

Use this after uploading the eight TinyImageNet parts (`part-a.sub-a` through
`part-d.sub-b`; the dot before `sub` is significant) and both baseline
archives to `data/`. The command installs the standard requirements BEFORE the
launcher, joins/extracts TinyImageNet, and imports the existing MobileNet metadata
without training. The ResNet launcher restores its original reference/zero-epoch
initializer directly from `data/epoch_split_dense_reference_seed42_fresh_upload.tar.gz`.
CIFAR10 downloads automatically on the first loader construction. This launch
trains only the last approved ResNet8 grid; MobileNet data/reference are prepared
for later use. No old lost ResNet recovery checkpoint is assumed to exist.

```sh
(
  set -e
  export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
  restore_stamp=$(date +%Y%m%d_%H%M%S)
  restore_tree="outputs/pro_model_review/restored_quality8_${restore_stamp}"
  restore_log="pruning_restored_quality8_${restore_stamp}.log"
  restore_output="outputs/runs/pruning_stochastic_large_quality8_${restore_stamp}"
  restore_deadline=$(( $(date +%s) + 34200 ))

  git fetch origin
  git worktree add --detach "$restore_tree" origin/feature/resnet50-night-target4
  if [ ! -x .venv/bin/python ]; then python3 -m venv .venv; fi
  .venv/bin/python -m pip install -r "$restore_tree/requirements.txt"
  .venv/bin/python "$restore_tree/scripts/prepare_uploaded_tinyimagenet.py" --data-dir "$PWD/data"
  .venv/bin/python "$restore_tree/scripts/prepare_mobilenet_reference.py" \
    --archive "$PWD/data/mobilenet_baseline_partial.tar.gz" \
    --output-dir "$PWD/outputs/baselines/mobilenet_validation_reference"

  .venv/bin/python -u "$restore_tree/scripts/preflight_restored_server.py" \
    --shared-root "$PWD" --output "$restore_output" \
    --reference-archive "$PWD/data/epoch_split_dense_reference_seed42_fresh_upload.tar.gz"

  nohup .venv/bin/python -u "$restore_tree/scripts/run_stochastic_st_night_target4.py" \
    --config "$restore_tree/configs/experiment/pruning_v3/large_quality8_candidates.yaml" \
    --reference-archive "$PWD/data/epoch_split_dense_reference_seed42_fresh_upload.tar.gz" \
    --shared-root "$PWD" --output "$restore_output" --deadline-unix "$restore_deadline" \
    > "$restore_log" 2>&1 < /dev/null &
  tail -f "$restore_log"
)
```

The 9.5hour SOFT deadline starts before installation/preparation. Before a NEW
search the queue requires at least1.6hours remaining; before a NEW recovery+test,
at least1.9hours. These are conservative admission estimates from previous logs,
not a hard runtime guarantee on a new server. Active stages always finish: there
is NO timeout/kill/mid-epoch interruption. Slow hardware may overrun the deadline.
At a stage boundary the queue reports `time_budget_reached`, retaining completed
selected search weights and deployments. An accepted search may wait for recovery
on the next launch; do not restart that search. Use the same source worktree and
output with a new deadline to continue, or omit --deadline-unix. Scientific
identity pins do not depend on the operational deadline. A completed search is
still charged60epochs toward its150epoch path when its90epoch recovery runs later.
All thresholds, lambda init/auto, model settings and the8candidate grid are unchanged.


## Before leaving the server unattended

The fresh-server command now runs a foreground preflight BEFORE nohup, under
set-e. Only `PREFLIGHT_OK` allows the overnight queue to start. Any failed pip
check/import, incompatible CUDA wheel, missing/corrupt baseline/data or failed
probe stops the shell before training. Details are saved in the queue root's
preflight_report.json, including dependency versions, CUDA model and check status.

Checks: pip metadata consistency and runtime imports (including deferred recovery
and test modules); pinned torch2.6.0+cu126/torchvision0.21.0+cu126/torch-pruning1.6.1;
CUDA torchvision NMS; complete TinyImageNet and MobileNet reference metadata;
all8ResNet resolved configs/immutable reference/init; actual CIFAR45000/5000split
hash/transforms and official10000test files; loading the zero-epoch initializer;
full configured-batch synthetic CUDA forward/backward plus optimizer/scheduler
construction WITHOUT optimizer.step; nontrivial32-boundary structural surgery
and predictor equivalence; checkpoint roundtrip; synthetic2-example evaluation,
NPZ serialization and comparison writer. All probe models/weights/metrics are
disposable. No actual test images are scored and no experiment weights are changed.

These checks must run on the user's CUDA server. Locally only control/fixture
checks are executed; they cannot certify a server that has not run the preflight.
Future server failure, resource exhaustion or shape-specific issues are not
eliminated by a startup probe. Existing soft deadline and scientific grid remain.

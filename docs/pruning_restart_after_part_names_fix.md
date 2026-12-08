# Restart after TinyImageNet part-name failure

The user's files are named `tiny-imagenet-200.zip.part-a.sub-a` through
`tiny-imagenet-200.zip.part-d.sub-b`. The original helper incorrectly expected
`part-a-sub-a`. Pip completed successfully; preparation failed before any model
training. Corrected helper accepts the actual dot layout and the legacy hyphen
layout, requires a complete8file set, preserves byte order and verifies the
original zip SHA256. Missing-file errors now list actual files in the directory.

This restart reuses the already installed .venv and all existing uploaded/prepared
data, creates a new source worktree/output, reruns the foreground preflight, then
starts training only after PREFLIGHT_OK. It does NOT reinstall dependencies.
The approximate original9.5hour deadline is preserved from the first source
worktree's .git-file creation timestamp (known path from the failure log), rather
than resetting another9.5hours after setup. No completed search is being discarded:
the failure occurred before TinyImageNet preparation, before any ResNet search.

Run from the same server repository root:

```sh
(
  set -e
  export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
  restore_deadline=$(.venv/bin/python -c 'from pathlib import Path; print(int(Path("outputs/pro_model_review/restored_quality8_20261207_223531/.git").stat().st_mtime) + 34200)')
  restore_stamp=$(date +%Y%m%d_%H%M%S)
  restore_tree="outputs/pro_model_review/restart_quality8_${restore_stamp}"
  restore_log="pruning_restored_quality8_${restore_stamp}.log"
  restore_output="outputs/runs/pruning_stochastic_large_quality8_${restore_stamp}"

  git fetch origin
  git worktree add --detach "$restore_tree" origin/feature/resnet50-night-target4

  .venv/bin/python "$restore_tree/scripts/prepare_uploaded_tinyimagenet.py" \
    --data-dir "$PWD/data"
  .venv/bin/python "$restore_tree/scripts/prepare_mobilenet_reference.py" \
    --archive "$PWD/data/mobilenet_baseline_partial.tar.gz" \
    --output-dir "$PWD/outputs/baselines/mobilenet_validation_reference"

  .venv/bin/python -u "$restore_tree/scripts/preflight_restored_server.py" \
    --shared-root "$PWD" --output "$restore_output" \
    --reference-archive "$PWD/data/epoch_split_dense_reference_seed42_fresh_upload.tar.gz"

  nohup .venv/bin/python -u "$restore_tree/scripts/run_stochastic_st_night_target4.py" \
    --config "$restore_tree/configs/experiment/pruning_v3/large_quality8_candidates.yaml" \
    --reference-archive "$PWD/data/epoch_split_dense_reference_seed42_fresh_upload.tar.gz" \
    --shared-root "$PWD" --output "$restore_output" \
    --deadline-unix "$restore_deadline" \
    > "$restore_log" 2>&1 < /dev/null &

  tail -f "$restore_log"
)
```

#!/usr/bin/env bash
set -euo pipefail

if pgrep -f '^[^ ]*python[^ ]* .*net_complexity/cli/cyclic_train.py' >/dev/null; then
  printf 'A cyclic training process is still present, possibly paused. Finish it before starting this new comparison.\n' >&2
  exit 1
fi

git fetch origin
git switch feature/mobilenet-weight-handoff
git pull --ff-only origin feature/mobilenet-weight-handoff

export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
.venv/bin/python - <<'PY'
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import torch
assert torch.get_num_threads() == 8
assert torch.cuda.is_available(), 'CUDA is unavailable; refusing CPU training'
data = Path('data/imagenet/tiny-imagenet-200')
assert all((data / part).exists() for part in ('wnids.txt', 'train', 'val/images', 'val/val_annotations.txt'))
reference = Path('outputs/baselines/mobilenet_validation_reference/history.csv')
assert hashlib.sha256(reference.read_bytes()).hexdigest() == '90d4075b19b2cc3349e0f9a2cc5fb3a6c1d8dfab6565c356518be87f4d7590a4'
print(datetime.now(timezone.utc).isoformat(), 'CPU_THREADS=', torch.get_num_threads(), 'CUDA=', torch.cuda.get_device_name(0), flush=True)
PY

mkdir -p outputs/logs
cpu8_stamp=$(date +%Y%m%d_%H%M%S)
.venv/bin/python -u src/net_complexity/cli/cyclic_train.py \
  --config-name cyclic_channel_train \
  experiment=mobilenetv2_single_pass_weight_handoff_aggressive \
  device=cuda:0 \
  dataloaders.path_to_data="$PWD/data/imagenet/tiny-imagenet-200" \
  dataloaders.batch_size=128 \
  dataloaders.num_workers=0 \
  model.lambda_coef=1 \
  model.criterion.label_smoothing=0 \
  training_arguments.adaptive_lambda.enabled=true \
  training_arguments.adaptive_lambda.soft_drop=0.99 \
  training_arguments.adaptive_lambda.hard_drop=1.0 \
  training_arguments.adaptive_lambda.warmup_epochs=10 \
  training_arguments.adaptive_lambda.auto_log_step_epoch_fraction=0.36666666666666664 \
  training_arguments.adaptive_lambda.baseline_history_dir="$PWD/outputs/baselines/mobilenet_validation_reference" \
  training_arguments.adaptive_lambda.allow_baseline_generation=false \
  mlflow.run_name=mobilenet_gap99_100_cpu8 \
  run_history.run_name=mobilenet_gap99_100_cpu8 \
  hydra.run.dir="outputs/runs/mobilenet_gap99_100_cpu8_${cpu8_stamp}" \
  2>&1 | tee "outputs/logs/mobilenet_gap99_100_cpu8_${cpu8_stamp}.log"

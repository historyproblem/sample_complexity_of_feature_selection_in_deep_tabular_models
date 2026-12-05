# One full MobileNetV2/TinyImageNet epoch on the CUDA server

Use `scripts/run_mobilenet_one_epoch.py`, with
`experiment/mobilenetv2_server_one_epoch`. It requires CUDA and refuses CPU/MPS
before loading data or a model. `--dry-run` only resolves configuration.

Exactly one full train epoch and validation, with ImageNetV2 initialization,
224x224 inputs, batch128, workers0, CPU8 and the current CPU8server search profile:
internal Gumbel-hard/ST/noise1/T1, deterministic-hard eval0.5, lambda1,
soft0.99/hard1, warmup10, bounds1e-8..80, LS0/entropy0, AdamW/LR0.001 and
cosineTmax30. The classifier has200fresh classes. No cyclic recovery or official
test is executed; the accepted existing baseline is reused, never retrained.

Automatic lambda step is derived from the original30epoch horizon, giving ln10,
before executing one epoch. Warmup remains10 and holds the initial coefficient
throughout this smoke epoch. The declared config retains `log_step_init:auto`;
the automatically resolved runtime value is saved separately. Do not send this
one-epoch config directly to the generic trainer, which would otherwise try to
derive a schedule from one epoch and reject warmup10.

## Server command

Run from the existing repository root. This checks out a separate feature branch;
develop is not changed. Requirements install through pip before the launcher.
Inspect checks CUDA, actual dataset paths and the accepted reference hash without
training. Actual execution is performed only by the user's server command.

```sh
if git fetch origin &&
   git switch feature/mobilenet-server-one-epoch &&
   git pull --ff-only &&
   (test -x .venv/bin/python || python3 -m venv .venv) &&
   .venv/bin/python -m pip install --no-cache-dir -r requirements.txt &&
   env OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 \
     .venv/bin/python scripts/run_mobilenet_one_epoch.py --inspect; then
  nohup env OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 \
    .venv/bin/python -u scripts/run_mobilenet_one_epoch.py \
    > mobilenet_one_epoch_cuda.log 2>&1 < /dev/null &
  tail -f mobilenet_one_epoch_cuda.log
fi
```

Default data: `data/imagenet/tiny-imagenet-200`.
Default accepted reference: `outputs/baselines/mobilenet_validation_reference`.
For other existing locations, pass `--data PATH --reference PATH` to inspect and
run. Reference history SHA256 must be
`90d4075b19b2cc3349e0f9a2cc5fb3a6c1d8dfab6565c356518be87f4d7590a4`.

Each training launch creates a new `outputs/runs/mobilenet_one_epoch_cuda_*`
directory. It saves `source_config.yaml`, `runtime_config.yaml`, `plan.json` and
`result.json`; the normal timestamped `training/` run contains history and
best/last checkpoints. Existing output directories are never overwritten.
Status failure/interruption is saved explicitly. A one-epoch warmup smoke test
checks the training pipeline and timing, not final pruning quality.

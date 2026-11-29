# ResNet-50 channel routers on CIFAR-10

Run from the repository root on the training server with the existing CIFAR-10 data and reference archive.

```bash
git fetch origin feature/resnet50-channel-routers
git switch feature/resnet50-channel-routers
git pull --ff-only
mkdir -p outputs/logs
nohup .venv/bin/python -u scripts/run_channel_routers.py > outputs/logs/resnet50_channel_routers.log 2>&1 &
```

The default run trains three models sequentially. Each uses the same stochastic-ST reference recipe, initialization and accuracy tolerances (0.025/0.05 percentage points), with adaptive lambda, a 60-epoch search and a 90-epoch compact recovery. The reference archive is `epoch_split_dense_reference_seed42_fresh_upload.tar.gz` in the repository root. Use `--dense-source PATH` for the already extracted reference or `--reference-archive PATH` for another location. New server environments use `.venv/bin/python -m pip install -r requirements.txt`.

| Scope | Router input | Separate 16-unit hidden layers |
| --- | --- | --- |
| `mask` | Pooled block input | One for each of the two masks in every bottleneck |
| `block` | Pooled block input | One per bottleneck, shared by its masks |
| `model` | Pooled stem output before the first bottleneck | One for the whole network |

Each mask has its own linear output head with an off/on pair per channel. Hidden layers use BatchNorm and ReLU. Search samples hard gates with Gumbel noise and straight-through gradients. The controller uses deterministic validation accuracy. The gate penalty is computed from per-image opening probabilities, averaged over images and normalized within and across gate groups.

During the ordinary validation pass, record the sample-weighted fraction of images on which each channel opens (`p_on > 0.5`) and its mean soft probability. The default covers all 5,000 validation images (40 batches at size 128). Set `--calibration-batches N` to use the first N batches in the fixed validation order for these statistics. Candidate scoring still uses the full validation split. Both selection windows cover epochs 31–60. Channels open for at most half of calibration images are eligible for removal. When the 8% local floor binds, retain the most frequently open channels and break frequency ties by mean probability. The selected checkpoint, validation mask and router statistics are saved together.

Recovery imports the selected surviving convolution and BN tensors, recalibrates BN on 200 training batches and trains the compact model with fresh AdamW and cosine decay. Full-model routers and channel gates are removed at export. Label smoothing is zero in both phases.

Results go to `outputs/runs/resnet50_channel_routers/comparison.csv`, updated after each scope. Each completed model has three official test rows: `full_gated` (deterministic per-image masks, plus the active fraction over gated channels), `compact_before_bn` (sliced selected search weights, prior to recovery BN recalibration), and `compact_recovered` (validation-selected recovered model). Stored parameters include the routers for `full_gated`. Compare the first two rows to measure the change from input-dependent to fixed masks. Test results are exploratory.

Use `--scopes block` for one model, or `--scopes free` for a separate free-logit control. `--dry-run` resolves the requested recipes without datasets. `--test-only` reads finished runs. A rerun reuses completed training and stops on incomplete run directories. Pass a fresh `--output PATH` for a different experiment.

## Queue nine recovery runs on the training server

Run this from the original checkout, during training or after interruption. The waiter looks for the original Python launcher on the Linux server and waits for it to exit. Each scope can start as soon as the GPU is free and its completed search has saved the selected checkpoint. An interrupted recovery or missing original test report is fine. A scope with missing search files is skipped. A second copy of the waiter exits if one is already active.

```bash
mkdir -p outputs/logs
git fetch origin feature/resnet50-channel-routers && {
    nohup bash -o pipefail -c 'git show "$1:scripts/queue_router_recoveries.sh" | bash -s -- "$1"' \
        _ "$(git rev-parse FETCH_HEAD)" </dev/null >>outputs/logs/router_recovery9.log 2>&1 &
}
tail -f outputs/logs/router_recovery9.log
```

Each variant reuses its scope's selected search weights and saved validation frequencies. The first two exports target about 10M physical parameters, followed by points near 7M and 12M for mask/block and 6M to 7M for model. Each cutoff is fixed before recovery. Per-image gates still open at probability above 0.5. Each compact network receives surviving search weights, train-only BN200 and 90 fresh recovery epochs. Validation selects its final model. The original run supplies the frozen full-gated test row when its checkpoint and dataset match. Both compact test rows are measured for each export. The combined table is updated after each run in `outputs/runs/resnet50_router_recovery9/comparison.csv`.

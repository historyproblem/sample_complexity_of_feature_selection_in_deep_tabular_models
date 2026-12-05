# Four ResNet recoveries, followed by eight MobileNet models

Server-only CUDA queue, CPU8 throughout. Config:
`configs/resnet_recovery4_then_mobilenet8.yaml`.

## First: ResNet50/CIFAR10

Reuse only the first two completed searches from
`outputs/runs/pruning_stochastic_large_search3_20261205`:

| Source | Parameters | Channels retained | Search validation | Fallback | Recovery seeds |
| --- | ---: | ---: | ---: | --- | --- |
| hard032pp | 21,923,823 | 7287/7552 | 91.62% | false | 42,43 |
| hard036pp | 18,302,294 | 6602/7552 | 90.90% | true | 42,43 |

Order: hard032pp/42, hard032pp/43, hard036pp/42, hard036pp/43.
Each is a NEW independent90epoch inherited recovery, then immediate frozen
official CIFAR10test. The existing60epoch search counts toward each model's
150epoch path. No new ResNet search and no extra training on a completed150epoch
deployment. Both repeats inherit the identical full selected search checkpoint
and mask. Seeds affect recovery stochasticity only; validation split stays42.

Use the common Ours recovery recipe: LS0, train-only BN200, fresh AdamW/LR0.001/
weight decay0.0005 and fresh cosine90, selected by validation. Physical recovery
has no gates or gate penalty; adaptive search controller provenance is retained.
No source selector/window/floor changes: feasible/fallback epochs31-60 and0.08.
The9.384M third source is excluded and never required.

## Then: MobileNetV2/TinyImageNet

`configs/mobilenet_after_resnet8_20261206.json` executes each full30search +15recovery
and official test before the next row. ImageNetV2 origin, paper_resnet50 gate init,
internal Gumbel-hard/ST/noise1/T1, deterministic eval and structural thresholds0.5,
BN200 and trained-weight inheritance are preserved. Batch128/workers0/CPU8,
LS0/entropy0, auto lambda step, bounds1e-8..80. All sizes run and are reported.

| Row | Initial lambda | Soft/hard, percentage points | Warmup |
| --- | ---: | --- | ---: |
| 1 | 0.03 | 6/10 | 5 |
| 2 | 0.1 | 6/10 | 5 |
| 3 | 0.1 | 10/15 | 5 |
| 4 | 0.1 | 6/10 | 10 |
| 5 | 0.1 | 10/15 | 10 |
| 6 | 0.1 | 6/10 | 15 |
| 7 | 0.1 | 10/15 | 15 |
| 8 | 1 | 99/100 | **0** |

For rows1-7, automatic-step target is warmup+10epochs. Row8 retains the original
capacity-probe target epoch1 (1/30of30); warmup is explicitly0, not10. No lambda
ceiling changes. Total NEW budget:4x90 +8x45 =720epochs.

## Server command

Run from the existing repository root. Existing `.venv` is used directly, with no
pip installation or dependency-version gate. Separate pinned working copies keep
the different model implementations independent and preserve the current checkout.
Both raw ResNet sources and MobileNet data/reference are checked BEFORE any fit.
No local Mac training, old-job stopping or waiting is performed.

```sh
queue_stamp=$(date +%Y%m%d_%H%M%S)
queue_tree="outputs/pro_model_review/resnet_mobile_queue_${queue_stamp}"
queue_log="resnet_recovery4_mobile8_${queue_stamp}.log"
if git fetch origin &&
   git worktree add --detach "$queue_tree" origin/feature/resnet-recovery4-mobilenet8; then
  nohup env OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 \
    .venv/bin/python -u "$queue_tree/scripts/run_resnet_recovery4_then_mobilenet8.py" \
      --shared-root "$PWD" \
    > "$queue_log" 2>&1 < /dev/null &
  tail -f "$queue_log"
fi
```

The MobileNet source is separately pinned to d927e4355f7eda6e90afb2f8ff54cd26424e1db7.
Its runner already supports the eight-row schema and interleaved model execution.
A separate ResNet worker exits before MobileNet starts, releasing its GPU memory.
All four ResNet tests must finish successfully before MobileNet starts.

Default TinyImageNet path: `data/imagenet/tiny-imagenet-200`.
The MobileNet accepted reference is copied from an existing verified reference
directory under outputs/baselines or outputs/runs. Otherwise the existing
`outputs/baselines/mobilenet_baseline_partial.tar.gz` or root archive is imported.
No new baseline is trained. Missing immutable inputs block before training.

Output: `outputs/runs/resnet_recovery4_then_mobilenet8_20261206`.
ResNet tests: `resnet/test_evaluation/test_comparison.csv`.
ResNet weights: `resnet/<source>_seed<seed>/internal/recovery/inherited/deployment.pt`.
MobileNet incremental results: `mobilenet/comparison.csv`.
Queue status: `queue_state.json`; source/code identities: `queue_manifest.json`.
`--dry-run` previews720epochs without GPU/data/training; `--stage inspect` checks
inputs without fits. Compatible completed jobs/tests are reused; partial training
artifacts are retained and refused. Repeating the command after success does not
repeat finished training. Keep the queue's source code fixed during execution.

# E5: random channel identities from the five article search checkpoints

This queue trains ONLY five random-channel recovery variants. It reuses the
five selected full-width Gumbel-ST search checkpoints and their learned widths.
The previously completed learned/inherited recoveries and official test results
are frozen controls, not new training jobs. There is no search, scratch training,
reselection, extension of a finished deployment or waiting for an old queue.

| Source profile | Physical parameters | Selected search epoch | Learned official test |
| --- | ---: | ---: | ---: |
| CPU8 hard_8pp | 5,963,562 | 59 | 93.29% |
| CPU8 hard_4pp | 6,450,172 | 36 | 93.48% |
| compact_7m | 9,080,879 | 60 | 93.51% |
| middle_12m | 16,678,066 | 34 | 93.48% |
| middle_9m | 21,362,688 | 50 | 93.46% |

The first two use the completed `pruning_small4_cpu8_20261202T113421Z_aabaTw`
root, not the interrupted earlier small4. The other three use
`pruning_stochastic_inheritance4_20261201`. Exact source paths, measured sizes,
selected epochs, checkpoint hash prefixes and control metrics are pinned in
`configs/experiment/pruning_v3/stochastic_st_random_recovery5.yaml`.
These are source identity checks, not parameter targets for another search.

For every gate group, sample retained identities uniformly without replacement
with mask seed42, preserving the learned retained count. Copy the corresponding
trained Conv/BN/head tensors from the SAME selected full search checkpoint.
Do not reinitialize them. All five real random tensors/widths/physical Params
and Conv/Linear MACs are checked on CPU before any training begins. Source and
control config/reference/initializer/split identities, raw tensor hashes and
saved control predictions are also checked. A missing fifth source blocks the
whole queue, without training another search as a substitute.

Each new random model receives90epochs with fresh AdamW/cosine90, train-only
BN200 and the original source recipe (LS0, floor0.08, seed42). The physical model
has no gates or gate penalty and holds the original adaptive-controller state.
Only the random branch is calibrated/trained. An untrained learned physical
export is retained solely for transfer/cost diagnostics; it receives no recovery
training or extra BN pass. Each new deployment accounts for the shared source
search60 plus its own recovery90, totaling150epochs. New cost:5x90=450epochs.

After EVERY recovery, select by validation and immediately evaluate the frozen
deployment on the official10,000-example CIFAR-10 test. No BN/weight updates occur
on test. Results are exploratory because previous test results informed the
article's selected points. New random results accumulate in
`test_evaluation/test_comparison.csv`; the paired table against existing learned
controls updates after each test in `random_channel_comparison.csv`.

## Server command

Run from the existing repository root. CPU intra-op limits8 and DataLoader
workers2 preserve the latest approved runtime setup. No optimized precision or
memory format is silently enabled.

```sh
if git fetch origin &&
   git switch feature/resnet50-random-channel-recovery5 &&
   git pull --ff-only &&
   (test -x .venv/bin/python || python3 -m venv .venv) &&
   .venv/bin/python -m pip install --no-cache-dir -r requirements.txt &&
   .venv/bin/python -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; print(torch.cuda.get_device_name(0))' &&
   OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 \
     .venv/bin/python scripts/run_stochastic_random_recovery5.py --stage inspect; then
  nohup env OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 \
    .venv/bin/python -u scripts/run_stochastic_random_recovery5.py --stage run \
    > pruning_stochastic_random_recovery5.log 2>&1 < /dev/null &
  tail -f pruning_stochastic_random_recovery5.log
fi
```

The existing pinned reference/zero-epoch initializer is reused or restored from
`epoch_split_dense_reference_seed42_fresh_upload.tar.gz`; no baseline fit occurs.
`--dense-source PATH` and `--reference-archive PATH` can locate existing inputs.

Default output: `outputs/runs/pruning_stochastic_random_recovery5_20261203`.
Deployments: `<profile>/internal/recovery/random/deployment.pt`.
`--dry-run` previews0search/5recovery/450epochs with no data/model forward.
`--stage test` retries missing test inference from completed output artifacts,
without original search/reference folders or training. Completed compatible
recoveries are reused; incomplete training remains intact and is refused.

## Consistent console format

Project console messages now use NO wall-clock prefix in either normal or
expanded mode: phase progress and epoch lines follow the same timestamp rule.
Saved timestamps and histories are unchanged. Normal output has one epoch line
with profile/phase/metrics/controller state,120second heartbeat, selection and
test summaries. `--verbose-progress` enables extra counters/test-batch details
and a15second heartbeat; it does not switch timestamp format. Errors keep their
full traceback. Updating code does not change an already running process.

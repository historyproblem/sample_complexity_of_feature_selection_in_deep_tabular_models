# E1: Gumbel-ST weight-inheritance ablation at four sizes

Exactly four NEW 60-epoch searches. Each selected search supplies one fixed
architecture to two 90-epoch physical recoveries, in this order:

`search60 -> inherited90 -> official test -> scratch90 -> official test`.

Then the next search starts. There are four searches, eight recoveries and
eight official tests: 240 + 720 = 960 unique training epochs. Each deployment
has 60 shared search epochs and its own 90 recovery epochs, totaling 150.
There is no random-channel control or dependency on old search checkpoints.

| ID | soft_drop | hard_drop | Previous observed size |
| --- | ---: | ---: | ---: |
| compact_7m | 0.015 | 0.03 | 7,045,869 |
| middle_9m | 0.00025 | 0.0005 | 9,053,329 |
| middle_12m | 0.00025 | 0.03 | 12,566,996 |
| large_18m | 0.00025 | 0.004 | 18,344,554 |

These are historical sizes from the same numeric search recipe, not quotas,
eligibility constraints or promises. All four settings execute regardless of
the measured size. Actual sizes and test accuracies are saved without filtering.
The first repeats timing12/w10_l001_s015; the remaining three repeat full4/
gap_0025_005pp, independent4/soft0025_hard300pp and quality17m3/tighter_hard.

Only soft/hard differ between searches. Preserve lambda_init=0.001,
lambda bounds 1e-8..80, warmup10, automatic lambda step, internal-only gates,
Gumbel-hard training with noise scale1 and temperature1, deterministic-hard
evaluation at0.5, entropy coefficient0, LS0, floor0.08 and seed/split42.
Both feasible and fallback search selection use epochs31-60, pre-BN.

Each pair uses the same selected checkpoint, mask, physical topology, parameter
count and MAC count. Inherited keeps the trained surviving Conv/BN/head state.
Scratch reinitializes all trainable parameters and all BN buffers. Both start
fresh AdamW/cosine90, use the same train-only BN200 procedure and train90 epochs.
Recovery has no gates or gate regularization; controller state is held.
Bounded retention keeps selected/initial/deployment and best/last snapshots,
without retaining every numbered epoch checkpoint.

The official 10,000-image CIFAR-10 test runs through the existing per-deployment
callback immediately after each validation-selected recovery deployment is saved.
It freezes weights and BN and isolates all diagnostic RNGs from later training.
`test_evaluation/test_comparison.csv` updates after each test, not only after all
eight models. Test does not select checkpoints or change subsequent settings.
Comparisons remain exploratory because previous test results informed this grid.

## Server command

Run from the existing repository root. Standard dependencies are installed by
pip before the launcher. The existing immutable reference and zero-epoch
initializer are reused; a new baseline is never trained.

```sh
if git fetch origin &&
   git switch feature/resnet50-stochastic-inheritance4 &&
   git pull --ff-only &&
   (test -x .venv/bin/python || python3 -m venv .venv) &&
   .venv/bin/python -m pip install --no-cache-dir -r requirements.txt &&
   .venv/bin/python -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; print(torch.cuda.get_device_name(0))' &&
   .venv/bin/python scripts/run_stochastic_st_inheritance4.py --stage inspect; then
  nohup .venv/bin/python -u scripts/run_stochastic_st_inheritance4.py \
    > pruning_stochastic_inheritance4.log 2>&1 < /dev/null &
  tail -f pruning_stochastic_inheritance4.log
fi
```

Default reference location: the previously used
`outputs/runs/pruning_stochastic_full4_20261121/reference_inputs`.
The two known original reference locations are also checked by pinned hashes:
`outputs/baseline/one_shot_dense_reference_seed42` and
`outputs/runs/epoch_split_dense_reference_seed42_fresh`.
For another intact reference use `--dense-source PATH`. If it is absent,
upload the existing `epoch_split_dense_reference_seed42_fresh_upload.tar.gz`
to the repository root or pass its actual `--reference-archive PATH`.
The launcher only restores the pinned reference and shared zero-epoch initializer.

Output: `outputs/runs/pruning_stochastic_inheritance4_20261201`.
Selected weights: `<id>/internal/search/selected_checkpoint.pt`.
Recoveries: `<id>/internal/recovery/{inherited,scratch}/deployment.pt`.
Tests: `test_evaluation/test_comparison.csv` and `test_summary.json`.
`--dry-run` previews 4/8/960 without reading reference inputs or training.
`--stage test` retries missing test inference after the four pairs finish.
Completed compatible pairs are reused; partial training artifacts are retained
and refused rather than silently retrained. No old queue is awaited.

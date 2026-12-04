# Stronger constant-lambda ResNet50/CIFAR10 sweep

Four fresh models: lambda=0.25, 0.5, 1 and 2, in this order.
Each executes `search60 -> inherited physical recovery90 -> official test`
before the next search starts. Four searches, four recoveries, four official
tests: 600 new training epochs, 150 per deployment. This is a separate output
directory; the previous completed fixed-lambda4 study is retained.

Only the constant coefficient changes from the previous sweep. All 60 search
epochs use that coefficient with adaptive feedback disabled and gate sparsity
regularization active. Gumbel-hard/ST remains enabled during search, noise
scale1 and temperature1. Evaluation is deterministic-hard at threshold0.5.
Internal gates, mask initialization, floor0.08, LS0, entropy0, optimizer/LR,
seed/split42, reference/zero-epoch initializer and bounds1e-8..80 stay unchanged.
The legacy warmup10/auto-step fields do not schedule a constant coefficient.

Common soft_drop=0.015 and hard_drop=0.05; hard still determines selection
feasibility. Feasible and fallback selection both use epochs31-60, preBN.
Recovery inherits surviving trained weights, uses train-only BN200 and fresh
AdamW/cosine90. The compact model has no gates or gate penalty. Official frozen
CIFAR-10 test runs immediately after each validation-selected deployment is saved.
Results remain exploratory; parameter counts are measured, not guaranteed.
The general fixed-lambda protocol is documented in [the original study](pruning_stochastic_fixed4.md).

## Server command

Run from the existing repository root. Standard requirements are installed before
the launcher; eight CPU threads are requested. Existing pinned reference inputs
are reused, or restored from the existing reference archive. No new baseline is
trained and no old queue is awaited.

```sh
if git fetch origin &&
   git switch feature/resnet50-fixed-lambda4 &&
   git pull --ff-only &&
   (test -x .venv/bin/python || python3 -m venv .venv) &&
   .venv/bin/python -m pip install --no-cache-dir -r requirements.txt &&
   .venv/bin/python -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; print(torch.cuda.get_device_name(0))' &&
   env OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 \
     .venv/bin/python scripts/run_stochastic_fixed_lambda4.py \
       --config configs/experiment/pruning_v3/stochastic_st_fixed_stronger4.yaml --stage inspect; then
  nohup env OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 \
    .venv/bin/python -u scripts/run_stochastic_fixed_lambda4.py \
      --config configs/experiment/pruning_v3/stochastic_st_fixed_stronger4.yaml --stage run \
    > pruning_stochastic_fixed_stronger4.log 2>&1 < /dev/null &
  tail -f pruning_stochastic_fixed_stronger4.log
fi
```

If needed, supply the existing `--dense-source PATH` or `--reference-archive PATH`
to both inspect and run. Missing reference inputs block before training.

Output: `outputs/runs/pruning_stochastic_fixed_stronger4_20261205`.
Test table: `test_evaluation/test_comparison.csv`.
Selected full gated weights: `<id>/internal/search/selected_checkpoint.pt`.
Compact weights: `<id>/internal/recovery/inherited/deployment.pt`.
Bounded retention and compact console logging are unchanged. Compatible completed
models are reused; partial training artifacts are retained and refused.
`--dry-run` previews 4/4/600 without inputs or training; `--stage test` retries
missing frozen test evaluations. The launcher's default still selects the old
study, so the explicit `--config` argument above is required for this new sweep.

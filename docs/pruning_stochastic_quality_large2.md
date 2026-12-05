# Two large-model quality probes: adaptive lambda and Gumbel/ST

Two fresh ResNet50/CIFAR10 models aim to retain more than18M parameters and
improve recovery quality by changing only adaptive-lambda soft/hard tolerances.
The reference configuration soft=0.00025/hard=0.004 previously produced18,344,554
parameters. This is an observed reference, not a guaranteed outcome for new runs.

| ID | soft_drop | hard_drop | Change from reference |
| --- | ---: | ---: | --- |
| lower_soft | 0.000125 | 0.004 | Lower soft: increase lambda for a narrower range of validation gaps |
| earlier_backoff | 0.00025 | 0.003 | Lower hard: decrease lambda sooner when validation quality falls |

In percentage points, these soft/hard tolerances are0.0125/0.4 and0.025/0.3.
Hard also controls checkpoint feasibility, so the second probe changes that
tolerance consistently with controller feedback. Parameter count need not vary
monotonically with the tolerances. Both outcomes are retained and reported;
there is no parameter quota, post-test filtering or extra training allocation.

Lambda is adaptive, with initial0.001, bounds1e-8..80, automatic step and warmup10.
Training uses internal Gumbel-hard/ST gates with noise scale1 and temperature1;
evaluation uses deterministic-hard gates at0.5. Mask initialization, floor0.08,
LS0, entropy0, AdamW/LR0.001/weight decay0.0005, gate weight decay0, seed/split42
and pinned zero-epoch initializer/reference are unchanged. This study inherits
stochastic_st_inherited, not the fixed-lambda comparator configuration.

Each model executes `search60 -> inherited physical recovery90 -> official test`,
then the next model starts. Two searches, two recoveries and two tests cost300
new training epochs,150perdeployment. Both feasible and fallback search selection
use epochs31-60, preBN. Recovery inherits surviving weights, has no gates or gate
penalty, and uses train-only BN200 with fresh AdamW/cosine90. The selected frozen
deployment is evaluated on all10,000official CIFAR10test images immediately after
each recovery. Prior test-informed exploration means comparisons are exploratory.

## Server command

Run from the existing repository root. This checks out the correct branch and
installs standard requirements before the launcher. Eight CPU threads and a
120-second heartbeat are requested. Existing reference inputs are reused; no new
dense baseline is trained, and no old queue is awaited.

```sh
if git fetch origin &&
   git switch feature/resnet50-quality-large2 &&
   git pull --ff-only &&
   (test -x .venv/bin/python || python3 -m venv .venv) &&
   .venv/bin/python -m pip install --no-cache-dir -r requirements.txt &&
   .venv/bin/python -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; print(torch.cuda.get_device_name(0))' &&
   env OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 \
     .venv/bin/python scripts/run_stochastic_st_full4.py \
       --config configs/experiment/pruning_v3/stochastic_st_quality_large2.yaml --stage inspect; then
  nohup env OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 \
    .venv/bin/python -u scripts/run_stochastic_st_full4.py \
      --config configs/experiment/pruning_v3/stochastic_st_quality_large2.yaml \
      --stage run --heartbeat-seconds 120 \
    > pruning_stochastic_quality_large2.log 2>&1 < /dev/null &
  tail -f pruning_stochastic_quality_large2.log
fi
```

The reused launcher's filename contains full4, but the explicit manifest schedules
exactly two models. `--dry-run` reports2searches/2recoveries/300epochs without
inputs or training. `--stage test` retries missing frozen test evaluations.

Output: `outputs/runs/pruning_stochastic_quality_large2_20261205`.
Result: `test_evaluation/test_comparison.csv` (including saved Conv/Linear MACs).
Selected full gated weights: `<id>/internal/search/selected_checkpoint.pt`.
Compact weights: `<id>/internal/recovery/inherited/deployment.pt`.
Bounded selected/best/last retention is unchanged. Completed compatible models
are reused; partial training artifacts are retained and refused. If reference
inputs are elsewhere, pass `--dense-source PATH` to inspect and run; otherwise
the existing pinned reference archive is restored if needed.

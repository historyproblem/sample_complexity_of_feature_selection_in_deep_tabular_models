# Fixed-lambda comparator: four full ResNet50/CIFAR10 models

Four fresh models use lambda=0.0001, 0.001, 0.01 and 0.1 respectively.
Each executes `search60 -> inherited recovery90 -> official test`, then the
next model starts. Total: four searches, four recoveries, four tests and
600 new training epochs. Each deployment consumes 150 training epochs.

Only the constant coefficient differs across these four models. Adaptive
feedback is explicitly disabled, while the gate sparsity penalty remains
active throughout all 60 search epochs, including the first ten. The public
config and actual stage config both record `adaptive_lambda.enabled: false`.
The legacy shared schema is normalized only in a private compatibility copy;
this does not enable a controller at runtime. Every search epoch records and
checks the constant coefficient and absence of feedback. The original adaptive
studies retain their strict adaptive-controller requirement.

All models share soft_drop=0.015 and hard_drop=0.05. Soft has no feedback
effect here; hard still determines checkpoint feasibility. Both feasible and
fallback selection use epochs 31-60, before BN calibration. Internal Gumbel-hard
ST training uses noise scale 1, temperature 1 and deterministic-hard evaluation
at 0.5. Seed/split42, mask initialization, floor0.08, entropy0, LS0,
AdamW/LR0.001/weight decay0.0005, gate weight decay0 and lambda bounds
1e-8..80 remain unchanged. The automatic step and warmup10 fields are inherited
for compatibility and have no scheduling effect with feedback disabled.

Recovery physically removes gates and inherits surviving selected search weights.
It uses train-only BN200 and fresh AdamW/cosine90. Lambda has no gate penalty
there; the selected constant coefficient is retained as provenance. The official
10,000-image CIFAR-10 test runs immediately after each validation-selected
deployment is saved, freezing weights and BN. Test results are exploratory,
since earlier test comparisons informed this study. Model sizes are measured,
not enforced or guaranteed by these coefficients.

## Server command

Run from the existing repository root. This installs the standard requirements
before launching. It reuses the pinned dense reference and zero-epoch initializer;
it never trains a new dense reference or waits for an old queue.

```sh
if git fetch origin &&
   git switch feature/resnet50-fixed-lambda4 &&
   git pull --ff-only &&
   (test -x .venv/bin/python || python3 -m venv .venv) &&
   .venv/bin/python -m pip install --no-cache-dir -r requirements.txt &&
   .venv/bin/python -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; print(torch.cuda.get_device_name(0))' &&
   env OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 \
     .venv/bin/python scripts/run_stochastic_fixed_lambda4.py --stage inspect; then
  nohup env OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 \
    .venv/bin/python -u scripts/run_stochastic_fixed_lambda4.py --stage run \
    > pruning_stochastic_fixed4.log 2>&1 < /dev/null &
  tail -f pruning_stochastic_fixed4.log
fi
```

If the existing reference is elsewhere, supply `--dense-source PATH` to inspect
and run. Otherwise the launcher checks the previous reference locations and
restores `epoch_split_dense_reference_seed42_fresh_upload.tar.gz` from the
repository root if necessary. A missing archive blocks before training.

Output: `outputs/runs/pruning_stochastic_fixed4_20261204`.
Test table: `test_evaluation/test_comparison.csv`.
Full selected gated weights: `<id>/internal/search/selected_checkpoint.pt`.
Compact deployment: `<id>/internal/recovery/inherited/deployment.pt`.
Bounded retention keeps selected/initial/deployment and best/last snapshots,
without retaining every numbered epoch checkpoint. Completed compatible models
are reused; partial training artifacts are retained and refused.

`--dry-run` previews the full 4/4/600 plan without inputs or training.
`--stage test` retries missing frozen test evaluations. `--verbose-progress`
enables detailed progress; default compact output has no wall-clock prefixes.

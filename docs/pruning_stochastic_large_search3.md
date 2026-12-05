# Three search-only probes for18-22.5M ResNet50/CIFAR10 checkpoints

Exactly three NEW60epoch searches,180training epochs total. No recovery or official
test is executed in this launch. The dedicated driver's default stage is search;
the command also specifies it explicitly. Each model retains90epochs for a later,
separately requested physical recovery, keeping the total budget within150epochs.

The latest lower_soft search selected14,123,540parameters (fallback,epoch32), while
earlier_backoff selected23,540,679parameters (epoch32). The supplied log includes
the first recovery/test (93.52%); it ends at the start of the second recovery,
without a second test result. Both searches reached lambda80. Their outcomes show
that tolerances cannot be translated linearly into a selected parameter count.

Keep soft0.00025 and probe hard between the latest nearly dense setting0.003 and
the older0.004setting that produced18,344,554parameters:

| ID | soft_drop | hard_drop | Hard tolerance, percentage points |
| --- | ---: | ---: | ---: |
| hard032pp | 0.00025 | 0.0032 | 0.32 |
| hard036pp | 0.00025 | 0.0036 | 0.36 |
| hard040pp | 0.00025 | 0.0040 | 0.40 |

The last row repeats the older18.345M recipe. The aim is18-22.5M, not a guarantee,
quota, forced mask or selection filter. Keep and report every result. Hard remains
the controller and checkpoint-feasibility tolerance. Choose later recovery models
using search validation and measured physical size, without new official tests.

All three use the main adaptive method: lambda_init0.001, bounds1e-8..80, auto step,
warmup10; internal Gumbel-hard/ST training with noise scale1 and temperature1;
deterministic-hard evaluation at0.5. Mask init, floor0.08, LS0, entropy0,
AdamW/LR0.001/wd0.0005/gate decay0, seed/split42 and pinned reference/zero-epoch
initializer remain unchanged. Feasible/fallback search selection both use
epochs31-60, preBN. Only hard differs between the three searches.

## Server command

Run from the existing repository root. Standard dependencies install before the
launcher. Eight CPU threads and a120second heartbeat are requested. Existing
reference inputs are reused; no new baseline is trained. No old queue is awaited
or stopped by this command.

```sh
if git fetch origin &&
   git switch feature/resnet50-large-search3 &&
   git pull --ff-only &&
   (test -x .venv/bin/python || python3 -m venv .venv) &&
   .venv/bin/python -m pip install --no-cache-dir -r requirements.txt &&
   .venv/bin/python -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; print(torch.cuda.get_device_name(0))' &&
   env OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 \
     .venv/bin/python scripts/run_stochastic_st_large_search3.py --stage inspect; then
  nohup env OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 \
    .venv/bin/python -u scripts/run_stochastic_st_large_search3.py \
      --stage search --heartbeat-seconds 120 \
    > pruning_stochastic_large_search3.log 2>&1 < /dev/null &
  tail -f pruning_stochastic_large_search3.log
fi
```

Output: `outputs/runs/pruning_stochastic_large_search3_20261205`.
Summary: `search_summary.csv` and `search_summary.json` in that directory.
Full selected gated weights: `<id>/internal/search/selected_checkpoint.pt`.
Physical export: `<id>/internal/search/export_only/deployment.pt`.
Selection and diagnostics are retained for subsequent recovery. Bounded checkpoint
retention keeps selected/initial/best/last, rather than every numbered epoch file.
`--dry-run` previews3searches/180epochs/0recovery/0test without inputs or training.
Finished compatible searches are reused; partial training artifacts are retained
and refused. For reference inputs elsewhere, supply `--dense-source PATH` to both
inspect and search. A recovery launch will be prepared after inspecting outcomes.

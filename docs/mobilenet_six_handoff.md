# Six MobileNet handoff results

Branch: `feature/mobilenet-weight-handoff`. Run from the repository root using
`.venv/bin/python`. This runner performs four searches and six sequential
recoveries, all initialized from trained search survivors.

| Result | Initial lambda | Search + recovery | Extra BN calibration |
| --- | --- | --- | --- |
| 1 | 0.001 | 30 + 15 | Off |
| 2 | 0.001 | 20 + 25 | Off |
| 3 | 0.003 | 30 + 15 | Off |
| 4 | 0.003 | 20 + 25 | Off |
| 5 | 0.003 | 30 + 15 | 200 train batches |
| 6 | 0.003 | 20 + 25 | 200 train batches |

The config is `configs/mobilenet_six_handoff.json`. Both forward/evaluation and
structural-removal thresholds are0.9. Common settings are seed42, paper init,
internal gates, LS0, entropy0, adaptive lambda with a6/10pp band and automatic
unboosted step. Warmup is10 for search30 and7 for search20. Each deployment path
uses45 training epochs. Searches use independent20/30-epoch cosine/AL schedules;
the20-epoch search is not a prefix reused from search30.

There are no parameter-count targets, ranges, size gates or forced pruning
quotas. Every recovery runs whatever physical size the learned mask produces.
Actual parameter counts are written only for reporting. Existing method rules
for valid nonempty channel groups remain unchanged.

Results3/5 share the exact search30 checkpoint and mask; results4/6 share the
search20 checkpoint and mask. Four searches consume100 epochs and the six
recoveries120, for220 unique new training epochs. Every recovery uses fresh
AdamW/cosine. BN-on/off preserves the source checkpoint and initialization.

## Server checkout and launch

Use the existing environment with a CUDA wheel compatible with the GPU. The
inspector reports torch/torchvision/device and checks V100 support when relevant;
it does not replace the working CUDA environment.

The default dataset is `data/tiny-imagenet-200`, unpacked with train and official
val files. The accepted historical baseline archive is
`outputs/baselines/mobilenet_baseline_partial.tar.gz`. Its SHA256 is checked
against the previously accepted archive. Only history/config metadata are
imported, never model weights. All86 history rows from the historical
150-epoch/cosine150 recipe are retained; search20/30 uses its matching prefix.
No new dense reference is trained.

```bash
git fetch origin
git switch feature/mobilenet-weight-handoff
git pull --ff-only origin feature/mobilenet-weight-handoff

.venv/bin/python scripts/run_mobilenet_six.py \
  --config configs/mobilenet_six_handoff.json \
  --baseline-archive outputs/baselines/mobilenet_baseline_partial.tar.gz \
  --inspect

mkdir -p outputs/logs
nohup .venv/bin/python -u scripts/run_mobilenet_six.py \
  --config configs/mobilenet_six_handoff.json \
  --baseline-archive outputs/baselines/mobilenet_baseline_partial.tar.gz \
  > outputs/logs/mobilenet_six_handoff_20261129.log 2>&1 < /dev/null &

tail -f outputs/logs/mobilenet_six_handoff_20261129.log
```

Override `--data-root`, `--baseline-archive` or `--output` when their locations
differ. `--dry-run` prints the plan without data/reference/GPU checks or fits.
`--stage search` runs only the four searches; `--stage recover` requires all
four completed sources. The default `--stage all` executes the complete cohort.
`--inspect` prepares/verifies reference metadata and resolved configurations
without starting training. MLflow is disabled for this batch; local run
histories, checkpoints and summaries are retained.

## Results and reuse

Collect a live metadata snapshot with `scripts/collect_mobilenet_results.py`.
It derives the output directory from the cohort config, collects histories,
configs, summaries and the launcher log, and excludes all checkpoint weights.
Every archive includes `COLLECTION_DIAGNOSTICS.json` with the exact paths and
file counts. No-data collections return a nonzero exit status and are explicitly
labeled diagnostic-only.

For a running checkout, obtain the collector without pulling/changing HEAD:

```bash
git fetch origin
git show origin/feature/mobilenet-weight-handoff:scripts/collect_mobilenet_results.py \
  > /tmp/collect_mobilenet_results.py
.venv/bin/python /tmp/collect_mobilenet_results.py
```

This leaves the training code/commit fingerprint unchanged. Use `--run-root`
only if the runner was launched with a custom `--output`, and `--log` if stdout
was redirected to another file. `--repo-root` can identify the training clone
when running outside it. Training does not need to be stopped.

Default output: `outputs/runs/mobilenet_six_handoff_20261129`.

- `comparison.csv` and `comparison.json` are updated after each recovery and
  keep all six rows with explicit status and actual BN batch/example counts.
  `test_accuracy` is the official frozen
  physical-model result; `validation_accuracy` is separately labeled.
- `searches/<id>/single_pass_search.json` records epoch, checkpoint SHA256, mask,
  source configuration, actual physical count and held controller state.
- `recoveries/<id>/cyclic_summary.json` and normal training artifacts retain the
  physical best/last checkpoints and source handoff receipt.
- `cohort_manifest.json` pins configuration, code, reference and resolved config
  identities. `cohort_state.json` and stage receipts record progress.

Completed matching stages are verified and reused. Starting the same command
again does not repeat completed fits. A partial stage, a changed checkpoint or
changed config/code/reference is refused before any new fitting; partial
checkpoints remain available for investigation. There is no automatic partial
training restart or extra search. A launcher lock prevents concurrent runs in
the same output directory.

Selection uses validation only. Search never constructs official test data;
each final physical recovery checkpoint is frozen before test evaluation, with
no BN updates. These comparisons are exploratory because previous test results
have informed the experiment design.

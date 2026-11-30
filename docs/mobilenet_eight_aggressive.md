# Eight MobileNet pressure probes

Config: `configs/mobilenet_eight_aggressive.json`.
Entry point: `scripts/run_mobilenet_eight.py`.
Branch: `feature/mobilenet-weight-handoff`.

Eight independent30-epoch searches, each followed immediately by15epochs of
trained-weight physical recovery. Eight complete models consume360new training
epochs in total,45per model. Every recovery uses the same epoch30last.pt for
weights and mask, fresh AdamW/cosine, train-only BN200, validation selection and
frozen official test. No search test evaluation, automatic refits, parameter
targets, removal quotas or size-based recovery filters are introduced.

| Run | Initial lambda | Soft/hard validation gap, pp | Warmup | Auto target epoch | Earliest cap epoch if every update increases lambda |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.1 | 10/15 | 5 | 10 | 13 |
| 2 | 1 | 10/15 | 5 | 10 | 15 |
| 3 | 0.1 | 20/30 | 5 | 10 | 13 |
| 4 | 1 | 20/30 | 5 | 10 | 15 |
| 5 | 0.1 | 35/50 | 5 | 10 | 13 |
| 6 | 1 | 35/50 | 5 | 10 | 15 |
| 7 | 1 | 60/80 | 2 | 6 | 10 |
| 8 | 1 | 99/100 | 0 | 1 | 2 |

Runs1-6 compare two initial lambdas across three accuracy bands. Auto sizes the
log step to reach lambda10at its target epoch if feedback always permits growth;
its multiplier therefore depends on the initial lambda. Larger initial lambda
does not imply a larger lambda throughout the entire search. Runs7/8 also move
pressure earlier. All steps remain `auto`, updates occur every epoch, acc_window3,
lambda bounds1e-8to80, no booster, no gate reopening and no intermediate recovery.

Common gate/optimizer recipe matches the current aggressive MobileNet profile:
paper_resnet50 initialization with p(open) about0.98016, internal-only gates,
stochastic Gumbel-hard train with beta1/T1, deterministic validation/export
threshold0.5, AdamW LR0.001 for every group, model WD0.0005/gate WD0, LS0/entropy0,
ImageNet1K_V2 weights, seed42. The historical dense-validation reference is
reused with its original150-epoch schedule; it is not relabeled as a newly
matched30-epoch/common-LR baseline and no new dense fit is performed.

## The saturation probe

Run8 deliberately allows99/100percentage points of validation degradation.
For the accepted reference, the maximum validation accuracy at epochs1-30is
0.7086629746835443. Thus even accuracy0is above reference minus0.99, permitting
lambda growth on every finite-feedback update. Auto resolves to ln(10), so:

- Training epoch1uses lambda1; its end update sets10.
- Training epoch2uses lambda10; its end update clips the proposed100to80.
- Training epochs3-30use lambda80; subsequent increase attempts remain clipped.

The adaptive controller is enabled. This last row deliberately makes its
quality feedback permissive enough to saturate, as requested; it is a pruning
capacity diagnostic, not a quality-preserving recipe. Finite metrics and a
completed fit are still necessary. Size and recovery accuracy are not promised.

Offline preflight composed all16stage configurations and simulated the actual
controller with the accepted reference and both zero and perfect accuracy.
The last row stays clipped even for zero accuracy.24targeted tests pass,
covering pairwise orchestration, incremental results after failure, completed
reuse, separate search/recovery commands, old six-result behavior and the cap
trajectory. No real-data or GPU training was launched by the agent.

## Server checkout and launch

Run from the repository root using the existing virtual environment. Update
this checkout only when no live training uses it; otherwise use a separate
checkout for this batch so a live cohort's code/HEAD fingerprint stays fixed.

```bash
git fetch origin
git switch feature/mobilenet-weight-handoff
git pull --ff-only origin feature/mobilenet-weight-handoff

.venv/bin/python scripts/run_mobilenet_eight.py \
  --config configs/mobilenet_eight_aggressive.json \
  --baseline-archive outputs/baselines/mobilenet_baseline_partial.tar.gz \
  --inspect
```

After the inspector succeeds:

```bash
mkdir -p outputs/logs
nohup .venv/bin/python -u scripts/run_mobilenet_eight.py \
  --config configs/mobilenet_eight_aggressive.json \
  --baseline-archive outputs/baselines/mobilenet_baseline_partial.tar.gz \
  > outputs/logs/mobilenet_eight_aggressive_20261201.log 2>&1 < /dev/null &
```

Default data is `data/tiny-imagenet-200`; use `--data-root` or
`--baseline-archive` for other locations. `--dry-run` prints the plan without
data/GPU/reference access. `--stage search` runs all eight searches only;
`--stage recover` requires all eight sources. The default runs complete pairs.

## Intermediate results

Output: `outputs/runs/mobilenet_eight_aggressive_20261201`.
`comparison.csv`/`.json` retain eight rows and update after every stage; each
complete pair supplies a physical model's validation and official test result.
Rows include soft/hard gap values, initial lambda, final source lambda and
whether it ended at the lambda cutoff. Raw lambda history remains in each
search's `history.csv`. The directory also retains resolved configs, reference
provenance, state/receipts, mask/checkpoint hashes and best/last checkpoints.
Matching completed stages are reused; partial/foreign outputs are refused.

Collect metadata and logs while training, excluding checkpoint weights:

```bash
.venv/bin/python scripts/collect_mobilenet_results.py \
  --config configs/mobilenet_eight_aggressive.json
```

The config points the collector to the eight-run directory and matching log.
If the run used custom `--output` or stdout redirection, pass `--run-root` or
`--log` respectively. A collection with no files reports an explicit error.

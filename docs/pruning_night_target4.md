# Night queue: four full large ResNet models from at most12 searches

Config `configs/experiment/pruning_v3/night_target4_candidates12.yaml`.
CUDA server only, CPU8. Each candidate executes a full60epoch stochastic-ST
search. Normal validation-only selection still uses epochs31-60/preBN. The size
filter is applied AFTER this selection, not used to select another checkpoint.

Accept inclusive physical parameter interval **17,500,000..23,000,000**: the
requested18..22.5M with0.5M tolerance on each boundary. Out-of-window candidates
retain their selected checkpoint/export and are labelled skipped; no recovery or
official test is run. In-window candidates execute inherited90epoch recovery
and immediate frozen official test. Stop after FOUR successful complete models.
Test score does not determine acceptance or continuation.

At most12searches; if fewer than4qualify, stop with `exhausted_candidates` and
exit2, without generating a13th configuration. Min budget if first4qualify:
600epochs. Max12searches+4recoveries:1080epochs. Every model path remains at most
150training epochs. Training/test errors stop the queue; they do not silently
launch more fits. Compatible completed jobs/tests are reused; partial training
artifacts are retained and refused.

## Candidate order

Soft tolerance0.00025(0.025percentage points), warmup10 and auto-step rule fixed.
The grid is2lambda_init(.001,.01) x3initial gate probabilities(0.9801597,.88,.73)
x2hard thresholds(.0032,.0036). This replaces the earlier3x2x2grid: lambda_init
.003 and P95 are absent from this queue. Old initialization modes remain supported.
P(open) is nominal before the unchanged Gaussian logit perturbation std0.02.

Rows were shuffled ONCE with a separate order seed20261207. The manifest stores
this order; resume never reshuffles it, and training seed remains42.

| Order | Candidate | Initial lambda | Initial P(open) | hard_drop |
| --- | --- | ---: | ---: | ---: |
| 1 | candidate_08 | 0.01 | 98.016% | 0.0036 |
| 2 | candidate_11 | 0.01 | 73% | 0.0032 |
| 3 | candidate_04 | 0.001 | 88% | 0.0036 |
| 4 | candidate_05 | 0.001 | 73% | 0.0032 |
| 5 | candidate_01 | 0.001 | 98.016% | 0.0032 |
| 6 | candidate_07 | 0.01 | 98.016% | 0.0032 |
| 7 | candidate_09 | 0.01 | 88% | 0.0032 |
| 8 | candidate_06 | 0.001 | 73% | 0.0036 |
| 9 | candidate_10 | 0.01 | 88% | 0.0036 |
| 10 | candidate_12 | 0.01 | 73% | 0.0036 |
| 11 | candidate_02 | 0.001 | 98.016% | 0.0036 |
| 12 | candidate_03 | 0.001 | 88% | 0.0032 |

The probability changes are approximately0.10 then0.15; they are not hard quotas
of removed channels. All nominal initial probabilities exceed the deterministic
threshold0.5. Gumbel-hard/ST training samples masks at temperatureT=1 and noise
scale beta=1; T=1 does NOT disable stochasticity. Evaluation remains deterministic.

The P88/P73 modes change only the on-logit bias to0.1+log(p/(1-p)), preserving
off-logit0.1/std0.02/RNG draw count and the nongate initializer. The actual shared
initializer contains no gate tensors and does not overwrite these gate biases.
P98 stays unchanged. Sizes and quality are not guaranteed: less saturated gates
can move more readily, but stronger masking also changes the training trajectory.

The auto growth factor is2.51 atlambda_init.001 and2.00 at.01. Higher initial
penalty and smaller automatic step have competing effects. This is exploratory,
not a monotonic-size claim. The user reports recentlambda_init.0003 left roughly
12M; its precise count/trajectory has not been independently verified from a log.

Unchanged: internal Gumbel-hard/ST/noise1/T1/deterministic eval0.5; sharedzeroepoch
backbone/reference/seed42; bounds1e-8..80; floor0.08; LS0/entropy0; AdamW/LR0.001/
wd0.0005/gatedecay0;60+90 and BN200/freshoptimizer/cosine90 recovery. No MobileNet
tests or old-queue dependency are appended. All tested quality is exploratory.

Other method-specific knobs for later studies: gate-only learning rate (requires an optimizer option),
temperature, controller gap window/update frequency and warmup. Warmup changes
the auto-step calculation too. Noise remains positive; gate placement changes
would confound accessible pruning capacity, so this queue preserves internal gates.

## Server command

Use a fresh output directory for this revised grid; do not reuse the original
night_target4 output. Existing `.venv`, no dependency installation. New isolated worktree leaves other
running queues' source untouched. Main root supplies existing data/immutable inputs.

```sh
night_stamp=$(date +%Y%m%d_%H%M%S)
night_tree="outputs/pro_model_review/night_target4_${night_stamp}"
night_log="pruning_night_target4_${night_stamp}.log"
night_output="outputs/runs/pruning_stochastic_night_target4_wide_${night_stamp}"
if git fetch origin &&
   git worktree add --detach "$night_tree" origin/feature/resnet50-night-target4; then
  nohup env OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 \
    .venv/bin/python -u "$night_tree/scripts/run_stochastic_st_night_target4.py" \
      --shared-root "$PWD" --output "$night_output" \
    > "$night_log" 2>&1 < /dev/null &
  tail -f "$night_log"
fi
```

The command creates a new queue under
`outputs/runs/pruning_stochastic_night_target4_wide_<timestamp>`.
Without `--output`, the manifest default remains
`outputs/runs/pruning_stochastic_night_target4_wide_20261207`.
A pre-existing incomplete search is retained and blocks training with a diagnostic
showing missing files and saved epoch/update counts. `selection.json` is written
after search/checkpoint selection; its absence is not evidence of zero training.
A fresh output starts a NEW search, not an exact continuation. To reuse completed
results, rerun with the original output and unchanged code/manifest; do not generate
a new timestamp for a resume. Keep old partial directories for diagnostics.

Progress/skip reasons: `night_state.json`; all candidate rows: `night_comparison.csv`.
Selected weights retained even on skips: `<candidate>/internal/search/selected_checkpoint.pt`.
Accepted model: `<candidate>/internal/recovery/inherited/deployment.pt`.
Per-accepted frozen tests: `evaluations/<candidate>/test_evaluation/`.
`--dry-run` previews grid/budget without GPU or inputs; `--inspect` checks CUDA and
all12recipes/initializer/reference without fitting. Do not edit the queue's source
or manifest during execution; receipt hashes pin them on resume.

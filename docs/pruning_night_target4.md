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
P(open) is nominal before the unchanged Gaussian logit perturbation std0.02.

| # | Initial lambda | Initial P(open) | hard_drop |
| --- | ---: | ---: | ---: |
| 1 | 0.003 | 98.016% | 0.0032 |
| 2 | 0.003 | 95% | 0.0032 |
| 3 | 0.01 | 98.016% | 0.0032 |
| 4 | 0.01 | 95% | 0.0032 |
| 5 | 0.001 | 95% | 0.0032 |
| 6 | 0.003 | 98.016% | 0.0036 |
| 7 | 0.003 | 95% | 0.0036 |
| 8 | 0.01 | 98.016% | 0.0036 |
| 9 | 0.01 | 95% | 0.0036 |
| 10 | 0.001 | 95% | 0.0036 |
| 11 | 0.001 | 98.016% | 0.0032 |
| 12 | 0.001 | 98.016% | 0.0036 |

Last2rows repeat the previously measured21.924M/18.302M settings as fallbacks;
earlier rows prioritize new initialization combinations. Sizes are not predicted
linearly or guaranteed. User reports recentlambda_init0.0003 left roughly12M;
without its new log the exact count/trajectory is not independently verified.

Smaller lambda_init increases the automatic multiplicative step:0.0003 gives
factor2.83 versus2.51 at0.001. Here0.003/0.01 give milder2.25/2.00 factors. Higher
initial penalty and smaller step have competing effects; this is a controlled
probe, not a monotonic-size claim. P95 changes only gate logit bias, preserving
off-logit0.1/std0.02/RNG draw count and the nongate initializer. P98 stays unchanged.
The actual shared initializer contains no gate tensors and does not overwrite P95.

Unchanged: internal Gumbel-hard/ST/noise1/T1/deterministic eval0.5; sharedzeroepoch
backbone/reference/seed42; bounds1e-8..80; floor0.08; LS0/entropy0; AdamW/LR0.001/
wd0.0005/gatedecay0;60+90 and BN200/freshoptimizer/cosine90 recovery. No MobileNet
tests or old-queue dependency are appended. All tested quality is exploratory.

Other method-specific knobs for later studies: gate-only learning rate (requires an optimizer option),
temperature, controller gap window/update frequency and warmup. Warmup changes
the auto-step calculation too. Noise remains positive; gate placement changes
would confound accessible pruning capacity, so this queue preserves internal gates.

## Server command

Existing `.venv`, no dependency installation. New isolated worktree leaves other
running queues' source untouched. Main root supplies existing data/immutable inputs.

```sh
night_stamp=$(date +%Y%m%d_%H%M%S)
night_tree="outputs/pro_model_review/night_target4_${night_stamp}"
night_log="pruning_night_target4_${night_stamp}.log"
if git fetch origin &&
   git worktree add --detach "$night_tree" origin/feature/resnet50-night-target4; then
  nohup env OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 \
    .venv/bin/python -u "$night_tree/scripts/run_stochastic_st_night_target4.py" \
      --shared-root "$PWD" \
    > "$night_log" 2>&1 < /dev/null &
  tail -f "$night_log"
fi
```

Output `outputs/runs/pruning_stochastic_night_target4_20261207`.
Progress/skip reasons: `night_state.json`; all candidate rows: `night_comparison.csv`.
Selected weights retained even on skips: `<candidate>/internal/search/selected_checkpoint.pt`.
Accepted model: `<candidate>/internal/recovery/inherited/deployment.pt`.
Per-accepted frozen tests: `evaluations/<candidate>/test_evaluation/`.
`--dry-run` previews grid/budget without GPU or inputs; `--inspect` checks CUDA and
all12recipes/initializer/reference without fitting. Do not edit the queue's source
or manifest during execution; receipt hashes pin them on resume.

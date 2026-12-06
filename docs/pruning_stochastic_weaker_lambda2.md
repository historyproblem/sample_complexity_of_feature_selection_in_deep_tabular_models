# Two weaker initial adaptive lambdas for ResNet50/CIFAR10

## First: frozen tests of ALL completed MobileNets

The full-run command FIRST discovers all completed recoveries in the original
combined MobileNet cohort, in manifest order. Spec:
`configs/evaluation/completed_mobilenet_all.yaml`, selection `all_completed`.
Previously only run01 was selected; now run02/run03 and any further completed
models are included automatically. Running/partial/not-started rows are printed
and skipped. At least one completed model is required. All selected checkpoint
hashes/config paths/receipts are verified before the first inference.

Each validation-selected physical best.pt is loaded strictly with pinned d927e43
MobileNet code, then evaluated on all10000official labelled TinyImageNet val
images using the saved transform. No training, BN calibration or selection.
Weights and BN buffers are hashed before/after. Accuracy is totalcorrect/10000;
previously saved native test is retained separately. No whole-cohort completion
requirement prevents testing the finished subset.

Per-model test results: `outputs/runs/pruning_stochastic_weaker_lambda2_20261206/mobile_test/<run_id>/test_result.json`.
Combined results: the same directory's `mobile_test_summary.json` with the tested
and skipped row lists. Console prints each `[mobile-test] ... test=...`.
Verified unchanged evaluations are reused; if evaluator code changed, older
reports are preserved and inference is repeated. The child exits before ResNet
training, and NEW training budget stays300epochs.

`--mobile-test-only` executes ALL completed MobileNet tests and no ResNet training.
`--skip-mobile-test` retains original ResNet-only behavior. Search-only does not
access the MobileNet test. Source receipts, not incomplete log fragments, define
which runs have fully completed recovery.

## Then: the two ResNet models

User clarification: weaker initialization means INITIAL LAMBDA, not gate logits.
Run two NEW full `search60 -> inherited recovery90 -> official test` models:

| ID | lambda_init | soft_drop | hard_drop |
| --- | ---: | ---: | ---: |
| lambda_init_3em4 | 0.0003 | 0.00025 | 0.0032 |
| lambda_init_1em4 | 0.0001 | 0.00025 | 0.0032 |

The reference initial coefficient is0.001, so these start3.33and10times lower.
Both use the tolerances that produced21,923,823parameters in hard032pp.
Target18-22.5M is a measured outcome, not a guarantee or selection quota.
All results are retained. The hypothesis that initial lambda explains weakly
pruned models' quality is being tested; it is not established by existing runs.

Lambda remains adaptive. Warmup10, automatic step and bounds1e-8..80 stay fixed.
The same auto rule derives log-steps1.0414313176 and1.1512925465 respectively
(versus0.9210340372 at0.001). Thus reducing the initial value also changes the
automatically derived multiplicative step; no manual step tuning is introduced.

Gate initialization remains paper_resnet50: logits0.1/4.0, Gaussian perturbation
std0.02, initial opening probability approximately98%. Same internal Gumbel-hard/ST
training/noise1/T1, deterministic-hard evaluation0.5. Shared zero-epoch backbone
initializer/reference/seed42, floor0.08, LS0/entropy0, AdamW/LR0.001/wd0.0005,
gate weight decay0 and cosine schedule remain unchanged. Both feasible/fallback
checkpoint selection use epochs31-60, preBN. Recovery inherits surviving weights,
uses train-only BN200 and fresh AdamW/cosine90, with no gates or gate penalty.

Each model consumes150training epochs. Total300NEWepochs, two official tests,
each immediately after its validation-selected frozen recovery deployment.
No earlier selected checkpoint is extended with extra training. Comparisons are
exploratory because prior test results informed this grid.

## Server command

Run from the existing repository root. CPU8 and existing `.venv`; no dependency
installation or version gate. An isolated worktree preserves the running queue's
source. `--shared-root` reuses existing data/reference and puts results in the
main repository's outputs. Training is performed only by this CUDA server command.

```sh
init_stamp=$(date +%Y%m%d_%H%M%S)
init_tree="outputs/pro_model_review/weaker_lambda2_${init_stamp}"
init_log="pruning_stochastic_weaker_lambda2_${init_stamp}.log"
if git fetch origin &&
   git worktree add --detach "$init_tree" origin/feature/resnet50-weaker-lambda-init2; then
  nohup env OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 \
    .venv/bin/python -u "$init_tree/scripts/run_stochastic_st_weaker_lambda2.py" \
      --shared-root "$PWD" --stage run \
    > "$init_log" 2>&1 < /dev/null &
  tail -f "$init_log"
fi
```

Config: `configs/experiment/pruning_v3/stochastic_st_weaker_lambda2.yaml`.
Output: `outputs/runs/pruning_stochastic_weaker_lambda2_20261206`.
Results: `test_evaluation/test_comparison.csv`.
Full selected search weights: `<id>/internal/search/selected_checkpoint.pt`.
Compact recovery: `<id>/internal/recovery/inherited/deployment.pt`.
`--dry-run` confirms2searches/2recoveries/300epochs/2tests without GPU or inputs.
Compatible completed stages are reused; partial training artifacts are retained
and refused. No old training process is stopped or awaited automatically.

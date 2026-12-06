# Two weaker initial adaptive lambdas for ResNet50/CIFAR10

## First: explicit frozen test of the completed MobileNet

The same full-run command now FIRST evaluates completed
`run01_l003_gap6_10_w5` from the combined queue:2,471,657parameters, lambda_init0.03.
Spec: `configs/evaluation/completed_mobilenet_first.yaml`. Only this completed
recovery is required; the remaining MobileNet jobs may still be running.

The source stage receipt/fingerprint/checkpoint hash and selected epoch are
checked. Its validation-selected physical `best.pt` is loaded strictly with the
pinned d927e43MobileNet implementation in a separate process. All10,000official
labelled TinyImageNet val images are evaluated with the saved evaluation transform.
No training, optimizer, BatchNorm calibration or checkpoint selection is performed.
Weights and BN buffers are hashed before/after. Accuracy is totalcorrect/10000;
the previously saved native test value is retained separately for comparison.

Test prints `[mobile-test] ... test=...` and saves
`outputs/runs/pruning_stochastic_weaker_lambda2_20261206/mobile_test/run01_l003_gap6_10_w5/test_result.json`.
An identical verified frozen result is reused on repeated invocation. The Mobile
child exits before ResNet training starts. The NEW training budget stays300epochs.
`--mobile-test-only` executes only this frozen test; `--skip-mobile-test` retains
the original ResNet-only behavior. Search-only does not access the MobileNet test.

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

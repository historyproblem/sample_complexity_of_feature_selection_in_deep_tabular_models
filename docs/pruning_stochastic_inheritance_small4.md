# E1: four stronger-pruning threshold probes

The completed inheritance4 study produced 9.081 / 21.363 / 16.678 / 20.653M
physical parameters. Its smallest model used soft_drop=0.015 and hard_drop=0.03;
its search used fallback, with final raw gated validation of 87.60%.
Reusing earlier thresholds did not reproduce their historical sizes.

This follow-up keeps soft_drop=0.015 (1.5 percentage points) and varies only
hard_drop: 0.04, 0.05, 0.06 and 0.08 (4, 5, 6 and 8 percentage points).
A wider hard tolerance delays lambda decreases at a given validation gap
and allows lower-validation compact search candidates to be feasible.
It changes both controller feedback and search feasibility; sizes need not be
monotonic in hard_drop. These probes aim for stronger pruning, not prescribed
5/6/7/8M architectures. All four run regardless of measured sizes or fallback.

Everything else matches the completed compact_7m recipe: lambda_init0.001,
bounds1e-8..80, warmup10, automatic log step, internal Gumbel-ST/noise1/T1,
deterministic eval at0.5, entropy0/LS0/floor0.08, seed/split42, optimizer and data.
Both feasible and fallback selection use epochs31-60, pre-BN.

There are four NEW independent60-epoch searches. Each supplies a common
architecture to inherited90/test followed by scratch90/test, then the next
search starts. The same mask/Params/MACs, different initialization, fresh
AdamW/cosine90 and train-only BN200 define each E1 pair. Recovery has no gates
or regularizer and holds controller state. Total:4searches,8recoveries,8tests,
960unique training epochs,150attributed epochs per deployment.
The official frozen test runs immediately after each recovery. Checkpoints
are selected using validation only; previous test-informed comparisons are
exploratory. No completed model is extended or overwritten.

The original default manifest is unchanged. Select the NEW file explicitly:

```sh
if git fetch origin &&
   git switch feature/resnet50-stochastic-inheritance4 &&
   git pull --ff-only &&
   .venv/bin/python -m pip install --no-cache-dir -r requirements.txt &&
   .venv/bin/python scripts/run_stochastic_st_inheritance4.py \
     --config configs/experiment/pruning_v3/stochastic_st_inheritance_small4.yaml --stage inspect; then
  nohup .venv/bin/python -u scripts/run_stochastic_st_inheritance4.py \
    --config configs/experiment/pruning_v3/stochastic_st_inheritance_small4.yaml --stage run \
    > pruning_stochastic_inheritance_small4.log 2>&1 < /dev/null &
  tail -f pruning_stochastic_inheritance_small4.log
fi
```

The existing pinned reference/zero-epoch initializer is reused with the same
fallback locations and existing archive as the original E1 launcher; no dense
baseline training. `--dense-source PATH` and `--reference-archive PATH` remain
available for another reference location. `--dry-run` previews4/8/960 without
data/model training. No old queue is awaited.

Output: `outputs/runs/pruning_stochastic_inheritance_small4_20261202`.
Each completed test updates `test_evaluation/test_comparison.csv`.
Both deployment checkpoints remain under
`<id>/internal/recovery/{inherited,scratch}/deployment.pt`.
Completed compatible pairs are reused; partial training is retained and refused.

## Console output

Each new E1 process prints its PID, requested device, PyTorch/CUDA build,
intra-op/inter-op threads and requested workers. At the start of each search
or recovery, the engine prints the selected device and GPU name on CUDA, plus
the worker count, batch size and pinning on the constructed train and validation
loaders. A loader's worker count is the configured pool size for each iterator.

Each epoch has one flushed line with the profile, phase, losses, validation
accuracy, train/validation/total time and controller action. During search,
`lambda` is the coefficient used for that epoch and `lambda_next` follows
validation feedback. During physical recovery, `lambda_held` is the saved
controller value and the gate penalty is off. Small values retain scientific
notation. The selection and export messages identify the checkpoint, validation
score, fallback and physical parameter count. Each recovery reports the selected
epoch and deployment path before its frozen official test.

The heartbeat defaults to 120 seconds. Set `--heartbeat-seconds 300` for a
longer interval. `--verbose-progress` adds ledger counters to the epoch line,
runtime details, batch-level test progress and a 15-second default heartbeat.
Detailed histories, controller state, checkpoints, ledgers and predictions
remain in their existing run directories. Redirect both stdout and stderr
with `> run.log 2>&1` to capture epoch summaries, warnings and tracebacks.

Updating files does not change logging in the already running Python process.
For a concise view of its existing log, use:

```sh
tail -f pruning_stochastic_inheritance_small4.log | \
  grep --line-buffered -Ev '\] running:|\] epoch [0-9]+/[0-9]+ completed'
```

This filters terminal display only; the original running process keeps writing
its full log. No restart is required to use this view.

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

New E1 processes use compact console output by default: one engine summary per
epoch (loss, validation, lambda and its action), phase boundaries, checkpoint
selection and test results. The extra ledger-only epoch line is omitted and
the liveness heartbeat is every 120 seconds instead of 15. All per-epoch history,
controller traces, ledgers and checkpoints retain their original contents.
One startup line reports actual PyTorch CPU/inter-op thread counts and the
requested DataLoader worker count; this only observes, never changes them.
`--verbose-progress` restores detailed console progress for a new process.

Updating files does not change logging in the already running Python process.
For a concise view of its existing log, use:

```sh
tail -f pruning_stochastic_inheritance_small4.log | \
  grep --line-buffered -Ev '\] running:|\] epoch [0-9]+/[0-9]+ completed'
```

This filters terminal display only; the original running process keeps writing
its full log. No restart is required to use this view.

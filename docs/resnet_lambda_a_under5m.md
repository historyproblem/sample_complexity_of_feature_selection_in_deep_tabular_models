# CIFAR-10 ResNet-50, fewer than 5,000,000 physical parameters

Use the repository root on the GPU host, the existing .venv, CUDA, GNU
coreutils and epoch_split_dense_reference_seed42_fresh_upload.tar.gz in
data/ or the checkout root. The launcher extracts an isolated checkout.

```bash
git fetch origin feature/resnet50-lambda-a-under5m &&
rev=$(git rev-parse FETCH_HEAD) &&
git show "${rev}:scripts/launch_lambda_a_under5m.sh" | bash -s -- "$rev"
```

Append --inspect for CPU configuration and reference checks only.
The standard launch runs in the background. Ctrl+C leaves the log viewer.
The supervisor PID is printed on launch. followup.lock holds the training PID.

## Design

The target applies to the actual physical network after the existing
validation-based selection of checkpoints from search epochs 31 to 60.
Use the seed-42 A recipe, including initial lambda 0.01, warmup 10,
multiplier 1.995262, internal gates, gate threshold 0.5 and minimum keep
ratio 0.08. All non-tolerance training settings are checked against the
archived A recipe. The fixed ordering uses these tolerances in percentage
points. The YAML stores fractions.

| Order | Soft | Hard |
|---|---:|---:|
| 1 | 2 | 9 |
| 2 | 3 | 12 |
| 3 | 1.5 | 6 |
| 4 | 4 | 15 |
| 5 | 2.5 | 10 |
| 6 | 6 | 12 |
| 7 | 2 | 18 |
| 8 | 1 | 10 |
| 9 | 5 | 8 |

Increasing the tolerances can sustain pruning after the initial accuracy
drop and admit smaller candidates. It can also reduce accuracy. Neither
size nor quality is guaranteed. All searches are recorded. Only a selected
model with at most 4,999,999 parameters proceeds to 90 epochs of inherited
recovery and frozen official test, immediately after its 60-epoch search.
Test scores never control the queue. No new reference training.

## Budget and outputs

Stop at five completed deployments, nine searches, or the time limit.
The launcher budgets 12 h 50 min from invocation for stage admission.
It reserves 86 min for search and 82 min for recovery including test, raising
each reserve when a measured stage duration plus four minutes exceeds it.
A final completed search may have no recovery if time runs out. At 12 h 55 min
GNU timeout sends TERM to the training process, with five minutes for cleanup
before a forced stop. If the machine slows unexpectedly the active stage can
be incomplete. Never delete locks or partial checkpoints to force a retry.
Relaunching an identical queue does not reset the stored budget.

Read outputs/runs/resnet_lambda_a_under5m_<12-character SHA>/night_comparison.csv
and night_state.json. Accuracy fields in the CSV are fractions. A skipped row
keeps the selected checkpoint, with no official test. The status
exhausted_candidates means all searches were tried before reaching five
eligible deployments. In that case the existing driver returns code 2.

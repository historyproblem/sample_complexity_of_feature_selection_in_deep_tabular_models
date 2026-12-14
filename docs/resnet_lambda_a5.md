# ResNet-50 on CIFAR-10, five points for schedule A

From the repository root on the GPU server, after the previous queue finishes,
run the following in Bash with the existing .venv and dense reference archive.

```bash
git fetch origin feature/resnet50-lambda-a5 &&
rev=$(git rev-parse FETCH_HEAD) &&
git show "${rev}:scripts/launch_lambda_a5.sh" | bash -s -- "$rev"
```

Append --inspect to the last command to check all three resolved configurations,
reference hashes and initializer without fitting any models.

A_5m and A_10m are the existing grid12 runs. Each additional point starts
from the same zero-epoch initialization and uses 60 epochs of stochastic
search followed by 90 epochs of recovery with inherited weights and an
official test of the validation-selected model. All three descend from
A_10m with only the hard tolerance changed. Initial lambda is 0.01,
warmup is 10 epochs, the log step is 0.6907755278982137, seed is 42.
The search controller is adaptive throughout the post-warmup phase.

| ID | Soft tolerance (pp) | Hard tolerance (pp) | Source |
|---|---:|---:|---|
| A_5m | 1 | 3 | grid12 |
| A_10m | 0.025 | 0.34 | grid12 |
| A_12m | 0.025 | 0.32 | new |
| A_16m | 0.025 | 0.18 | new |
| A_21m | 0.025 | 0.10 | new |

Size labels are goals. The controller responds to validation accuracy,
and the hard tolerance also changes checkpoint eligibility. The ordering
of actual sizes may differ. All new runs reach recovery and test regardless
of parameter count or test score. The launch uses a separate directory and
does not interrupt other jobs. Ctrl+C exits log viewing only.

In outputs/runs/resnet_lambda_a5_<revision prefix>/ the three new results go
into night_comparison.csv. When all three are complete and the previous
outputs/runs/resnet_lambda12_0e1538e5e809/night_comparison.csv is available,
series_a5.csv combines them with exactly the two earlier A rows, sorted by
measured size. Accuracy fields in these CSVs are fractions. A missing prior
CSV never causes retraining. The queue reuses completed stages of the same
revision and rejects partial stage directories for manual inspection.

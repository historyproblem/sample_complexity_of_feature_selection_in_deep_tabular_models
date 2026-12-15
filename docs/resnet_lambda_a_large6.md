# ResNet-50 / CIFAR-10, six larger-model probes

From the repository root in Bash, with the project .venv, CUDA and the
existing epoch_split_dense_reference_seed42_fresh_upload.tar.gz in data/
or the repository root, run

```bash
git fetch origin feature/resnet50-lambda-a-large6 &&
rev=$(git rev-parse FETCH_HEAD) &&
git show "${rev}:scripts/launch_lambda_a_large6.sh" | bash -s -- "$rev"
```

Append --inspect to the last command to validate all six recipes and
immutable inputs without training. The isolated launcher uses eight CPU
threads and nohup. Ctrl+C exits log viewing. There is no time limit.
The queue checks for existing related processes before starting.

The original A_5m and A_10m resolved configurations in the 0e1538e grid
match after removing the two tolerances and normalizing the input paths.
The launcher checks their shared recipe fingerprint and input hashes.
All six points start fresh with the same zero-epoch weights, paper_resnet50
gates, seed 42 for search, split, loaders and inherited recovery, 10 epochs
of warmup, initial lambda 0.01 and explicit log step 0.6907755278982137.
Each model gets 60 search and 90 recovery epochs. The validation-selected
frozen model is then evaluated on the official test set.

The grid crosses soft tolerances of 0.005 and 0.0125 percentage points
with hard tolerances of 0.02, 0.10 and 0.32 percentage points. YAML values
are fractions. The two higher hard tolerances previously produced large
models in individual A runs. The lower soft tolerances make increasing
lambda harder. The smallest hard tolerance tests earlier decreases.
Size depends on the new validation trajectory and checkpoint selection.
There is no size or test filter. All six fits are independent.

Results are in outputs/runs/resnet_lambda_a_large6_<12-character SHA>/
as night_comparison.csv (accuracy in fractions) and night_state.json.
Completed stages can be reused on the same revision. If a training stage
is interrupted, the launcher refuses to overwrite a partial stage.

#!/usr/bin/env bash
# Run from the server clone after fetching the benchmark bundle into FETCH_HEAD.
set -euo pipefail
case ${1:-} in
  --stop-only) stop_only=true ;;
  '') stop_only=false ;;
  *) echo 'Usage: bash [--stop-only]' >&2; exit 2 ;;
esac
branch=feature/resnet50-deployment-benchmark
revision=$(git rev-parse --verify 'FETCH_HEAD^{commit}')
if [[ $(pwd -P) != "$(git rev-parse --show-toplevel)" ]]; then
  echo 'Run from the repository root.' >&2
  exit 1
fi

# Read the stop helper from the incoming commit without switching a running queue's checkout.
helpers=$(mktemp -d)
trap 'rm -rf -- "$helpers"' EXIT
git archive "$revision" scripts/stop_small4_training.py scripts/diagnose_pruning_runtime.py | tar -x -C "$helpers"
python=python3
if [[ -x .venv/bin/python ]]; then
  python=.venv/bin/python
fi
if [[ $stop_only == true ]]; then
  "$python" "$helpers/scripts/stop_small4_training.py"
  exit 0
fi
"$python" "$helpers/scripts/stop_small4_training.py" --before-benchmark

if git show-ref --verify --quiet "refs/heads/$branch"; then
  git checkout "$branch"
  git merge --ff-only "$revision"
else
  git checkout -b "$branch" "$revision"
fi
printf 'Benchmark branch: %s (%s)\n' "$(git branch --show-current)" "$(git rev-parse --short HEAD)"

checkpoint_ready() {
  [[ -s "$1/deployment.pt" && -s "$1/branch_state.json" && -s "$1/../resolved_config.yaml" ]]
}
selected=outputs/runs/pruning_stochastic_inheritance_small4_20261202/hard_4pp/internal/recovery/inherited
completed=outputs/runs/pruning_stochastic_inheritance4_20261201/compact_7m/internal/recovery/inherited
if ! checkpoint_ready "$selected"; then
  if ! checkpoint_ready "$completed"; then
    echo "Missing recovery artifacts for hard_4pp and compact_7m. Benchmark not started." >&2
    exit 1
  fi
  selected=$completed
fi
printf 'Selected checkpoint: %s/deployment.pt\n' "$selected"
test -x .venv/bin/python || python3 -m venv .venv
.venv/bin/python -m pip install --no-cache-dir -r requirements.txt
.venv/bin/python scripts/run_resnet_inference_benchmark.py \
  --config configs/evaluation/resnet50_small4_inference.yaml \
  --checkpoint "$selected/deployment.pt"

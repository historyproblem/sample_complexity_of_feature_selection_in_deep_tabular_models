#!/usr/bin/env bash
# From the server repo root: git show "$rev:scripts/launch_lambda_two_modes.sh" | bash -s -- "$rev"
set -euo pipefail
cd -P .

rev=$(git rev-parse --verify "${1:?pass the fetched commit}^{commit}")
mode=${2:---run}
start=$(date +%s)
if [[ "$mode" != --run && "$mode" != --inspect ]]; then
  echo "Expected --run or --inspect" >&2
  exit 2
fi
[[ -x .venv/bin/python && "$(git rev-parse --show-toplevel)" = "$PWD" ]] || {
  echo "Run from the repository root with .venv/bin/python available" >&2
  exit 1
}
if [[ "$mode" = --run ]]; then
  if pgrep -u "$(id -u)" -f '[r]esnet50_sd150[.]py|[r]un_stochastic_st_night_target4[.]py|[r]un_search_recovery_triplets[.]py|[r]un_quality04_recovery3[.]py' >/dev/null; then
    echo "An existing ResNet queue is active. No second queue started." >&2
    exit 1
  fi
  .venv/bin/python -c 'import torch, sys; sys.exit(0 if torch.cuda.is_available() else "CUDA unavailable")'
fi

name="resnet_two_modes_${rev:0:12}"
tree="$PWD/outputs/pro_model_review/$name"
out="$PWD/outputs/runs/$name"
mkdir -p outputs/pro_model_review outputs/runs
if [[ ! -e "$tree" ]]; then
  git clone --quiet --shared --no-checkout "$PWD" "$tree"
  git -C "$tree" checkout --quiet --detach "$rev"
fi
[[ "$(git -C "$tree" rev-parse --show-toplevel)" = "$tree" &&
   "$(git -C "$tree" rev-parse HEAD)" = "$rev" &&
   -z "$(git -C "$tree" status --porcelain --untracked-files=no)" ]] || {
  echo "Isolated checkout has changed: $tree" >&2
  exit 1
}
archive=epoch_split_dense_reference_seed42_fresh_upload.tar.gz
if [[ -f "data/$archive" ]]; then archive="data/$archive"; fi
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export PYTHONPATH="$tree/src:$tree/scripts${PYTHONPATH:+:$PYTHONPATH}"
cmd=(.venv/bin/python -u "$tree/scripts/run_stochastic_st_night_target4.py"
     --config "$tree/configs/experiment/pruning_v3/lambda_two_modes.yaml"
     --shared-root "$PWD" --output "$out" --reference-archive "$PWD/$archive")
echo "Commit $rev"
echo "Output $out"
if [[ "$mode" = --inspect ]]; then
  exec "${cmd[@]}" --inspect
fi
if [[ -e "$out/followup.lock" ]]; then
  echo "Queue lock present at $out/followup.lock. Check the existing job." >&2
  exit 1
fi
if [[ -f "$out/night_state.json" ]]; then
  .venv/bin/python - "$out/night_state.json" <<'PYTHON'
import json, sys
with open(sys.argv[1]) as stream:
    state = json.load(stream)
if state["status"] in ("time_budget_reached", "target_completed"):
    sys.exit("This queue has finished. See night_comparison.csv in the output directory.")
PYTHON
fi
cmd+=(--deadline-unix "$((start + 12 * 3600))")
echo "12 hours from invocation. Start another model only if its estimated midpoint fits."
log=$(mktemp --suffix=.log "$PWD/${name}_XXXXXXXX")
nohup "${cmd[@]}" >> "$log" 2>&1 < /dev/null &
pid=$!
echo "PID $pid"
echo "Log $log"
echo "Results $out/night_comparison.csv"
echo "Stop viewing with Ctrl+C. The queue stays in the background."
tail -n +1 --pid="$pid" -f "$log"
wait "$pid"

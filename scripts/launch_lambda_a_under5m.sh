#!/usr/bin/env bash
# From the server repo root: git show "${rev}:scripts/launch_lambda_a_under5m.sh" | bash -s -- "$rev"
set -euo pipefail
cd -P .
start=$(date +%s)

rev=$(git rev-parse --verify "${1:?pass the fetched commit}^{commit}")
mode=${2:---run}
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

name="resnet_lambda_a_under5m_${rev:0:12}"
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
     --config "$tree/configs/experiment/pruning_v3/lambda_a_under5m.yaml"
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
command -v timeout >/dev/null || { echo "GNU timeout is required" >&2; exit 1; }
# Persist the initial deadline even when invoked for the same revision again.
deadline=$((start + 12 * 3600 + 50 * 60))
if [[ -f "$out/night_state.json" ]]; then
  deadline=$(.venv/bin/python - "$out/night_state.json" "$deadline" <<'PYTHON'
import json, sys
with open(sys.argv[1]) as f:
    state = json.load(f)
if state["status"] in ("time_budget_reached", "target_completed", "exhausted_candidates"):
    sys.exit("Queue already finished; see night_comparison.csv")
print(int(min(state["operational_time_budget"]["deadline_unix"], int(sys.argv[2]))))
PYTHON
)
fi
remaining=$((deadline + 300 - $(date +%s)))
(( remaining > 300 )) || { echo "Original time budget expired" >&2; exit 1; }
cmd+=(--deadline-unix "$deadline")
log=$(mktemp --suffix=.log "$PWD/${name}_XXXXXXXX")
# TERM the queue only at 12:55; allow cleanup until 13:00, even without the terminal.
SUB5_TIMEOUT_ACTIVE=1 nohup timeout --foreground --signal=TERM --kill-after=300s "${remaining}s" "${cmd[@]}" >> "$log" 2>&1 < /dev/null &
pid=$!
echo "Supervisor PID $pid. Training PID is recorded in $out/followup.lock"
echo "Log $log"
echo "Results $out/night_comparison.csv"
echo "Strictly under 5M. Stage budget 12h50, wall limit 13h. Ctrl+C only stops viewing."
tail -n +1 --pid="$pid" -f "$log"
wait "$pid"

#!/usr/bin/env bash
# Run from the server repository root. Read the script from the pinned commit.
set -euo pipefail
root=$(pwd -P)
[[ $(git rev-parse --show-toplevel) == "$root" && -x "$root/.venv/bin/python" ]] || {
    echo 'Start in the repository root with its .venv/bin/python' >&2; exit 1;
}
commit=$(git rev-parse --verify "${1:?expected commit}^{commit}")
mode=${2:-train}
[[ "$mode" == train || "$mode" == --inspect-cpu || "$mode" == --inspect ]] || exit 2
data=${DATA_DIR:-"$root/data"}
baselines=${BASELINE_DIR:-"$root/outputs/baselines"}
if [[ -z "${DATA_DIR:-}" && ! -d "$data/imagenet/tiny-imagenet-200" && -d /data/imagenet/tiny-imagenet-200 ]]; then
    data=/data
fi
if [[ -z "${BASELINE_DIR:-}" && ! -d "$baselines/mobilenet_validation_reference" && -d /outputs/baselines/mobilenet_validation_reference ]]; then
    baselines=/outputs/baselines
fi
[[ "$data" == /* ]] || data="$root/$data"
[[ "$baselines" == /* ]] || baselines="$root/$baselines"
reference="$baselines/mobilenet_validation_reference"
echo "Data: $data | Reference: $reference"
src="$root/outputs/sources/mobile_steps_${commit:0:12}"
out="$root/outputs/runs/mobile_steps_${commit:0:12}"
mkdir -p "$root/outputs/sources" "$root/outputs/logs"
if [[ ! -e "$src" ]]; then
    # FETCH_HEAD may be the only reference to the requested commit on a shallow server.
    git init --quiet "$src"
    git -C "$src" fetch --quiet --no-tags --depth=1 "$root" "$commit"
    git -C "$src" checkout --quiet --detach "$commit"
fi
[[ -d "$src/.git" && $(git -C "$src" rev-parse HEAD) == "$commit" &&
   -z $(git -C "$src" status --porcelain) ]] || {
    echo "Unexpected source changes in $src" >&2; exit 1;
}
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export PYTHONPATH="$src/src:$src/scripts"
export PYTHONNOUSERSITE=1
device=cuda:0
if [[ "$mode" == --inspect-cpu ]]; then
    device=cpu
    out="${out}_inspect_cpu"
fi
cd "$src"
runner=("$root/.venv/bin/python" -u scripts/run_mobilenet_six.py
        --config configs/mobilenet_lambda_steps.json --output "$out"
        --data-root "$data/imagenet/tiny-imagenet-200" --baseline-dir "$reference"
        --device "$device")
"${runner[@]}" --inspect
[[ "$mode" == train ]] || exit 0
log="$root/outputs/logs/mobile_steps_${commit:0:12}_$(date +%Y%m%d_%H%M%S)_$$.log"
nohup "${runner[@]}" </dev/null >"$log" 2>&1 &
pid=$!
echo "PID=$pid | Log: $log | Comparison: $out/pairs.csv"
sleep 3
if ! kill -0 "$pid" 2>/dev/null; then
    tail -n 40 "$log"
    wait "$pid"
fi

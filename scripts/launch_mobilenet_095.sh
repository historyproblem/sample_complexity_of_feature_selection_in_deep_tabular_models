#!/usr/bin/env bash
# Read from the pinned revision, with the current server repository as cwd.
set -euo pipefail
root=$(pwd -P)
[[ $(git rev-parse --show-toplevel) == "$root" && -x "$root/.venv/bin/python" ]] || {
    echo 'Start in the original server repository root with .venv/bin/python' >&2
    exit 1
}
commit=$(git rev-parse --verify "${1:?expected commit}^{commit}")
mode=${2:-train}
[[ "$mode" == train || "$mode" == --inspect ]] || exit 2
src="$root/outputs/sources/mobile_095_${commit:0:12}"
out="$root/outputs/runs/mobile_s04_h08_thr095_caps_20261219"
mkdir -p "$root/outputs/sources" "$root/outputs/logs"
if [[ ! -e "$src" ]]; then
    git init --quiet "$src"
    git -C "$src" fetch --quiet --no-tags --depth=1 "$root" "$commit" </dev/null
    git -C "$src" checkout --quiet --detach "$commit"
fi
[[ -d "$src/.git" && $(git -C "$src" rev-parse HEAD) == "$commit" &&
   -z $(git -C "$src" status --porcelain) ]] || {
    echo "Unexpected changes in $src" >&2
    exit 1
}
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export PYTHONNOUSERSITE=1 PYTHONPATH="$src/src:$src/scripts"
runner=("$root/.venv/bin/python" -u "$src/scripts/recover_mobilenet_095.py" --root "$root")
"${runner[@]}" --inspect </dev/null
[[ "$mode" == train ]] || exit 0
log="$root/outputs/logs/mobile_095_$(date +%Y%m%d_%H%M%S)_$$.log"
nohup "${runner[@]}" </dev/null >"$log" 2>&1 &
pid=$!
echo "PID=$pid | Results: $out/comparison.csv"
echo "tail -f \"$log\""
sleep 4
if ! kill -0 "$pid" 2>/dev/null; then
    tail -n 40 "$log"
    wait "$pid"
fi

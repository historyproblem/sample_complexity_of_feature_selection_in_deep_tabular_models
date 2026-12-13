#!/usr/bin/env bash
# Run from the server checkout. The training code always comes from one pinned commit.
set -euo pipefail
pin=${1:?Pass the commit ID}
[[ "$pin" =~ ^[0-9a-f]{12,40}$ ]] || exit 2
sha=$(git rev-parse --verify "${pin}^{commit}")
[[ "$sha" == "$pin"* && "$(git rev-parse --show-prefix)" == "" ]] || exit 2
py=.venv/bin/python
[[ -x "$py" ]] || { echo "Missing $py in repository root" >&2; exit 1; }
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
out="outputs/runs/resnet50_sd150_${sha:0:12}"
mkdir -p "$out" outputs/pro_model_review
src=$(mktemp -d "outputs/pro_model_review/sd150_${sha:0:12}.XXXXXX")
git archive "$sha" src scripts/resnet50_sd150.py | tar -xf - -C "$src"
entry="$src/scripts/resnet50_sd150.py"
"$py" "$entry" --revision "$sha" --inspect
if [[ "${2:-}" == "--inspect" ]]; then exit 0; fi
[[ $# == 1 ]] || { echo 'Unexpected arguments' >&2; exit 2; }
"$py" -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; print(torch.cuda.get_device_name(0))'
log=$(mktemp "$out/run.XXXXXX")
nohup "$py" -u "$entry" --revision "$sha" --output "$out" --data data >"$log" 2>&1 </dev/null &
pid=$!
echo "PID=$pid log=$log results=$out/summary.csv"
echo "Ctrl+C stops only the log viewer."
tail --pid="$pid" -n +1 -f "$log"
wait "$pid"

#!/usr/bin/env bash
# Run from the training checkout. The optional fetched commit is applied only
# after the original launcher and its three frozen evaluations have finished.
set -euo pipefail
old=outputs/runs/resnet50_channel_routers
output=outputs/runs/resnet50_router_recovery9
mkdir -p outputs/logs
exec 9>outputs/logs/resnet50_router_recovery9.wait.lock
command -v flock >/dev/null || { echo "Linux flock is required." >&2; exit 1; }
flock -n 9 || { echo "A router recovery queue is already active."; exit 0; }

if [[ -f "$old/followup.lock" ]]; then
    pid=$(cat "$old/followup.lock" 2>/dev/null || true)
    if [[ ! $pid =~ ^[1-9][0-9]*$ && -f "$old/followup.lock" ]]; then
        echo "The previous launcher lock has no valid PID." >&2
        exit 1
    fi
    if [[ $pid =~ ^[1-9][0-9]*$ ]]; then
        echo "Waiting for the original router launcher (PID $pid)."
        while [[ /proc/$pid/cwd -ef . ]] &&
              grep -Fzxq -e 'scripts/run_channel_routers.py' -e "$PWD/scripts/run_channel_routers.py" \
                  "/proc/$pid/cmdline" 2>/dev/null; do
            sleep 15
        done
    fi
fi

# A vanished PID can also mean a crash. The final summary is written only
# after the last test pass. Validate just these small, atomically written files.
.venv/bin/python - "$old" <<'PY'
import csv
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
stages = {"full_gated", "compact_before_bn", "compact_recovered"}
try:
    with (root / "comparison.csv").open() as stream:
        summary = {(r["scope"], r["stage"]): r for r in csv.DictReader(stream)}
    for scope in ("mask", "block", "model"):
        report = json.loads((root / scope / "router_test_results.json").read_text())
        rows = report["rows"]
        if report["dataset"]["split"] != "official_test" or {r["stage"] for r in rows} != stages or len(rows) != 3:
            raise ValueError(f"Incomplete test report for {scope}")
        for row in rows:
            csv_row = summary[scope, row["stage"]]
            if row["examples"] != 10000 or int(csv_row["correct"]) != row["correct"]:
                raise ValueError(f"Incomplete comparison for {scope}")
except (OSError, ValueError, KeyError) as exc:
    raise SystemExit(f"Previous queue has no complete results ({exc}). Follow-up was not started.")
PY

if [[ $# -gt 0 ]]; then
    [[ $(git branch --show-current) == feature/resnet50-channel-routers ]] ||
        { echo "Expected branch feature/resnet50-channel-routers." >&2; exit 1; }
    git merge --ff-only "$1"
fi

echo "Previous queue finished. Starting nine recoveries using its three selected search checkpoints."
for scope in mask block model; do
    [[ -s "$old/$scope/selected_checkpoint.pt" ]] ||
        { echo "Missing selected search weights for $scope" >&2; exit 1; }
done
while read -r variant scope cutoff; do
    echo "Starting $variant from $scope with export frequency $cutoff"
    .venv/bin/python -u scripts/run_channel_routers.py --reexport-from "$old/$scope" \
        --min-open-frequency "$cutoff" --output "$output/$variant" </dev/null
    awk -F, 'FNR==1 {if (NR==1) print "variant," $0; next}
        {n=split(FILENAME,p,"/"); print p[n-1] "," $0}' \
        "$output"/*/comparison.csv > "$output/comparison.csv.tmp"
    mv "$output/comparison.csv.tmp" "$output/comparison.csv"
done <<'CASES'
block_10m block 0.0082
mask_10m mask 0.0268
mask_7m mask 0.0522
block_7m block 0.2504
model_7m model 0.0
block_12m block 0.0012
mask_12m mask 0.014
model_6m model 0.0254
model_6_5m model 0.0014
CASES

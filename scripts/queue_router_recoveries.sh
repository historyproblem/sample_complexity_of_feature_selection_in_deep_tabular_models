#!/usr/bin/env bash
# Run from the training checkout. The optional fetched commit is applied only
# after the original launcher releases the GPU.
set -euo pipefail
old=outputs/runs/resnet50_channel_routers
output=outputs/runs/resnet50_router_recovery9
mkdir -p outputs/logs
exec 9>outputs/logs/resnet50_router_recovery9.wait.lock
command -v flock >/dev/null || { echo "Linux flock is required." >&2; exit 1; }
flock -n 9 || { echo "A router recovery queue is already active."; exit 0; }

# The PID file can disappear after interruption. Inspect live launchers of the
# original output directory, including relative or absolute script invocations.
.venv/bin/python -u - "$old" <<'PY'
import os
from pathlib import Path
import sys
import time

old = Path(sys.argv[1]).resolve()
script = Path("scripts/run_channel_routers.py").resolve()
def is_original(proc):
    try:
        if proc.stat().st_uid != os.getuid():
            return False
        argv = [os.fsdecode(a) for a in (proc / "cmdline").read_bytes().split(b"\0") if a]
        if not argv or not Path(argv[0]).name.startswith("python"):
            return False
        cwd = (proc / "cwd").resolve(strict=True)
        if not any(Path(a).name == script.name and (cwd / a).resolve() == script for a in argv[1:]):
            return False
        for i, arg in enumerate(argv):
            if arg == "--output" and i+1 < len(argv):
                return (cwd / argv[i+1]).resolve() == old
            if arg.startswith("--output="):
                return (cwd / arg.partition("=")[2]).resolve() == old
        return True
    except OSError:
        return False

if not Path("/proc/self/cmdline").exists():
    raise SystemExit("Run this waiter on the Linux training server")
previous = []
while True:
    active = sorted(p.name for p in Path("/proc").glob("[0-9]*") if is_original(p))
    if not active:
        break
    if active != previous:
        print("Waiting for original router launcher:", ", ".join(active), flush=True)
        previous = active
    time.sleep(15)
PY

if [[ $# -gt 0 ]]; then
    [[ $(git branch --show-current) == feature/resnet50-channel-routers ]] ||
        { echo "Expected branch feature/resnet50-channel-routers." >&2; exit 1; }
    git merge --ff-only "$1"
fi

echo "Original launcher is no longer running. Starting recoveries from available selected search checkpoints."
finished=0
while read -r variant scope cutoff; do
    missing=
    for file in selected_checkpoint.pt selection.json one_shot_state.json resolved_config.yaml; do
        [[ -s "$old/$scope/$file" ]] || { missing=$file; break; }
    done
    if [[ -n $missing ]]; then
        echo "Skipping $variant: missing $old/$scope/$missing" >&2
        continue
    fi
    echo "Starting $variant from $scope with export frequency $cutoff"
    .venv/bin/python -u scripts/run_channel_routers.py --reexport-from "$old/$scope" \
        --min-open-frequency "$cutoff" --output "$output/$variant" </dev/null
    awk -F, 'FNR==1 {if (NR==1) print "variant," $0; next}
        {n=split(FILENAME,p,"/"); print p[n-1] "," $0}' \
        "$output"/*/comparison.csv > "$output/comparison.csv.tmp"
    mv "$output/comparison.csv.tmp" "$output/comparison.csv"
    finished=$((finished + 1))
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
echo "Finished $finished of 9 recovery variants."
(( finished > 0 ))

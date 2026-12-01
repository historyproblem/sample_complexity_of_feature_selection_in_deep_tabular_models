#!/usr/bin/env bash
# Observe an existing MobileNet process; never launch or signal training.
set -u
set -o pipefail

if [[ "${1:-}" == --help ]]; then
  printf 'Run from the repository root: bash scripts/profile_mobilenet_cpu.sh\n'
  printf 'Optional: CPU_PROFILE_PID=<pid> CPU_PROFILE_SECONDS=120\n'
  exit 0
fi
cpu_profile_seconds=${CPU_PROFILE_SECONDS:-120}
if [[ ! "$cpu_profile_seconds" =~ ^[1-9][0-9]*$ ]] || [[ "$cpu_profile_seconds" -gt 3600 ]]; then
  printf 'CPU_PROFILE_SECONDS must be an integer from 1 to 3600.\n' >&2
  exit 2
fi
[[ -x .venv/bin/python ]] || { printf 'Run from the repository root with .venv present.\n' >&2; exit 2; }
cpu_profile_pid=${CPU_PROFILE_PID:-}
if [[ -z "$cpu_profile_pid" ]]; then
  cpu_profile_pid=$(pgrep -f '^[^ ]*python[^ ]* -u src/net_complexity/cli/cyclic_train.py.*experiment=mobilenetv2_single_pass_weight_handoff_aggressive' || true)
fi
if [[ ! "$cpu_profile_pid" =~ ^[1-9][0-9]*$ ]] || [[ ! -r "/proc/$cpu_profile_pid/cmdline" ]]; then
  printf 'No unique live training process found. Set CPU_PROFILE_PID explicitly.\n' >&2
  exit 2
fi
if ! tr '\0' '\n' < "/proc/$cpu_profile_pid/cmdline" | grep -F 'net_complexity/cli/cyclic_train.py' >/dev/null; then
  printf 'The selected PID is not the cyclic training command.\n' >&2
  exit 2
fi

cpu_profile_dir="outputs/diagnostics/cpu_$(date +%Y%m%d_%H%M%S)_$$"
mkdir -p "$cpu_profile_dir" || exit 1
cpu_profile_jobs=""
cpu_profile_tool=""
finish_cpu_profile() {
  trap - EXIT INT TERM
  for cpu_profile_job in $cpu_profile_jobs; do
    kill "$cpu_profile_job" 2>/dev/null || true
    wait "$cpu_profile_job" 2>/dev/null || true
  done
  date -u +%Y-%m-%dT%H:%M:%SZ > "$cpu_profile_dir/finished_at_utc.txt"
  tar -czf "$cpu_profile_dir.tar.gz" -C outputs/diagnostics "$(basename "$cpu_profile_dir")"
  printf '\nSaved: %s.tar.gz\n' "$cpu_profile_dir"
}
trap finish_cpu_profile EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

{
  date -u +%Y-%m-%dT%H:%M:%SZ
  printf 'target_pid=%s\nrequested_seconds=%s\n' "$cpu_profile_pid" "$cpu_profile_seconds"
  ps -p "$cpu_profile_pid" -o pid,ppid,etimes,nlwp,comm
  for cpu_profile_file in /proc/sys/kernel/yama/ptrace_scope /sys/fs/cgroup/cpu.max; do
    [[ -r "$cpu_profile_file" ]] || continue
    printf '\n%s\n' "$cpu_profile_file"
    cat "$cpu_profile_file"
  done
  grep -E '^(CapEff|Seccomp):' /proc/self/status
} > "$cpu_profile_dir/metadata.txt" 2>&1

if [[ -x .venv/bin/py-spy ]]; then
  cpu_profile_tool=.venv/bin/py-spy
elif command -v py-spy >/dev/null; then
  cpu_profile_tool=$(command -v py-spy)
else
  cpu_profile_tool_dir=$(mktemp -d /tmp/mobilenet-pyspy.XXXXXX)
  if [[ -n "$cpu_profile_tool_dir" ]] && .venv/bin/python -m pip install \
      --only-binary=:all: --no-deps --target "$cpu_profile_tool_dir" py-spy \
      > "$cpu_profile_dir/profiler_install.log" 2>&1; then
    cpu_profile_tool="$cpu_profile_tool_dir/bin/py-spy"
  else
    printf 'py-spy installation failed; collecting CPU/thread counters only.\n' >&2
  fi
fi

TZ=UTC top -b -H -p "$cpu_profile_pid" -d 1 -n "$((cpu_profile_seconds+1))" -w 200 \
  > "$cpu_profile_dir/threads.log" 2>&1 &
cpu_profile_jobs="$cpu_profile_jobs $!"
(
  for ((cpu_profile_i=0; cpu_profile_i<cpu_profile_seconds; cpu_profile_i++)); do
    kill -0 "$cpu_profile_pid" 2>/dev/null || break
    date -u +%Y-%m-%dT%H:%M:%SZ
    for cpu_profile_file in /sys/fs/cgroup/cpu.stat /sys/fs/cgroup/cpu.pressure \
        "/proc/$cpu_profile_pid/schedstat"; do
      [[ -r "$cpu_profile_file" ]] || continue
      printf '\n%s\n' "$cpu_profile_file"
      cat "$cpu_profile_file"
    done
    sleep 1
  done
) > "$cpu_profile_dir/cpu_timeline.log" 2>&1 &
cpu_profile_jobs="$cpu_profile_jobs $!"

printf 'Profiling PID %s for %s seconds; output: %s\n' \
  "$cpu_profile_pid" "$cpu_profile_seconds" "$cpu_profile_dir"
date -u +%Y-%m-%dT%H:%M:%SZ > "$cpu_profile_dir/stacks_started_at_utc.txt"
if [[ -n "$cpu_profile_tool" && -x "$cpu_profile_tool" ]]; then
  "$cpu_profile_tool" --version > "$cpu_profile_dir/profiler_version.txt" 2>&1
  "$cpu_profile_tool" record --pid "$cpu_profile_pid" --duration "$cpu_profile_seconds" \
    --rate 50 --nonblocking --idle --threads --format speedscope \
    --output "$cpu_profile_dir/python.speedscope.json" \
    2>&1 | tee "$cpu_profile_dir/profiler.log"
  cpu_profile_status=${PIPESTATUS[0]}
  printf '%s\n' "$cpu_profile_status" > "$cpu_profile_dir/profiler_exit_code.txt"
  if [[ "$cpu_profile_status" -ne 0 ]]; then
    printf 'Python stack profiling failed; its error and CPU counters will be archived.\n' >&2
  fi
else
  printf 'py-spy unavailable\n' > "$cpu_profile_dir/profiler.log"
fi
date -u +%Y-%m-%dT%H:%M:%SZ > "$cpu_profile_dir/stacks_finished_at_utc.txt"
for cpu_profile_job in $cpu_profile_jobs; do
  wait "$cpu_profile_job" || true
done
cpu_profile_jobs=""

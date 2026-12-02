#!/usr/bin/env bash
# Invoke from the training repository after fetching the benchmark branch (see docs/pruning_phase_benchmarks.md).
set -euo pipefail
repo=$(git rev-parse --show-toplevel)
[[ $(pwd -P) == "$repo" ]] || { echo 'Run from the root of the server clone.' >&2; exit 1; }
python="$repo/.venv/bin/python"
"$python" -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; print("GPU:", torch.cuda.get_device_name(0), flush=True)'
bench_rev=$(git rev-parse 'FETCH_HEAD^{commit}')
mobile_rev=d927e4355f7eda6e90afb2f8ff54cd26424e1db7
if ! git cat-file -e "$mobile_rev^{commit}" 2>/dev/null; then
  git fetch origin feature/mobilenet-weight-handoff
fi
code=$(mktemp -d)
trap 'rm -rf -- "$code"' EXIT
for name in resnet mobilenet; do
  rev=$bench_rev
  if [[ $name == mobilenet ]]; then rev=$mobile_rev; fi
  mkdir "$code/$name"
  git archive "$rev" src scripts configs | tar -xf - -C "$code/$name"
  printf '%s\n' "$rev" > "$code/$name/.benchmark-source-revision"
done
script="$code/resnet/scripts/benchmark_pruning_phases.py"
root=outputs/benchmarks/pruning_phases
mkdir -p "$root"
out=$(mktemp -d "$root/$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")
printf 'Results: %s\n' "$out"
printf 'group\tstatus\n' > "$out/status.tsv"
failed=0
incomplete=0
skip() {
  printf '%s\tskipped_missing_artifacts\n' "$1" >> "$out/status.tsv"
  printf 'Skipping %s: %s\n' "$1" "$2" >&2
  incomplete=1
}
run() {
  local group=$1
  shift
  printf '\nStarting %s\n' "$group"
  if "$python" "$script" --output "$out/$group" "$@" 2>&1 | tee "$out/$group.log"; then
    printf '%s\tcompleted\n' "$group" >> "$out/status.tsv"
  else
    printf '%s\tfailed\n' "$group" >> "$out/status.tsv"
    failed=1
    return 1
  fi
}
ready() {
  local cfg
  local folder=$1
  local alternate=${2:-}
  for cfg in "$folder"/*/config_resolved.yaml; do
    if [[ -s $cfg && ( -s ${cfg%/*}/checkpoints/best.pt || ( -n $alternate && -s $alternate ) ) ]]; then
      return 0
    fi
  done
  return 1
}
resnet=${RESNET_RUN:-outputs/runs/pruning_stochastic_inheritance_small4_20261202/hard_4pp/internal}
mobile=${MOBILE_RUN:-}
if [[ -z $mobile ]]; then
  # Prefer a complete 99/100 run. Within the same coverage prefer the most recently modified root.
  best=0
  for path in outputs/runs/mobilenet_gap99_100_*; do
    [[ -d $path ]] || continue
    score=0
    if ready "$path/cycle_0"; then score=$((score + 1)); fi
    if ready "$path/final"; then score=$((score + 2)); fi
    if ((score > 0)) && { ((score > best)) || { ((score == best)) && [[ $path -nt $mobile ]]; }; }; then
      best=$score
      mobile=$path
    fi
  done
fi
for name in resnet mobilenet; do
  source_run=$resnet
  data=${CIFAR_DATA:-data}
  search="$resnet/search/shared_search/training"
  recovery="$resnet/recovery/inherited/training"
  search_alt="$resnet/search/selected_checkpoint.pt"
  recovery_alt="$resnet/recovery/inherited/deployment.pt"
  if [[ $name == mobilenet ]]; then
    source_run=$mobile
    data=${TINY_DATA:-data/imagenet/tiny-imagenet-200}
    search="$mobile/cycle_0"
    recovery="$mobile/final"
    search_alt=''
    recovery_alt=''
  fi
  if [[ ! -d $source_run || ! -d $data ]]; then
    skip "$name" "Missing run or data root (run='$source_run', data='$data'). Set RESNET_RUN or MOBILE_RUN and the corresponding data path."
    continue
  fi
  printf '%s checkpoint root: %s\n' "$name" "$source_run"
  flags=(--family "$name" --code-root "$code/$name" --run-root "$source_run" --data "$data")
  has_search=0; has_recovery=0
  if ready "$search" "$search_alt"; then has_search=1; fi
  if ready "$recovery" "$recovery_alt"; then has_recovery=1; fi
  if ((has_search && has_recovery)); then
    stage=both
  elif ((has_search)); then
    stage=search; skip "$name-recovery" "No physical recovery checkpoint in $source_run"
  elif ((has_recovery)); then
    stage=recovery; skip "$name-search" "No search checkpoint in $source_run"
  else
    skip "$name" "No saved training stages in $source_run"; continue
  fi
  if run "$name-phases" "${flags[@]}" --stage "$stage" --mode phases --full-test-workload \
      --batches "${PHASE_BATCHES:-24}" --repeats "${PHASE_REPEATS:-4}"; then
    if ((has_recovery)); then
      # One predeclared candidate, already compared on validation. No optimizer or BN update here.
      run "$name-official" "${flags[@]}" --stage recovery --mode official --runtime candidate || :
    fi
  fi
  if [[ $name == mobilenet ]]; then
    warm_stage=recovery
    if ((!has_recovery)); then warm_stage=search; fi
    warm_flags=("${flags[@]}" --stage "$warm_stage" --mode warmup --batch-size "${WARM_BATCH:-128}" --batches 16 --warmup 8 --repeats 2)
    run "$name-warmup-eager-$warm_stage" "${warm_flags[@]}" || :
    if [[ ${INCLUDE_COMPILE:-1} == 1 ]]; then
      run "$name-warmup-compile-$warm_stage" "${warm_flags[@]}" --compiled-warmup || :
    fi
  fi
done
cat "$out/status.tsv"
tar -czf "$out.tar.gz" -C "$out" .
printf 'Archive: %s.tar.gz\n' "$out"
printf 'Results: %s\n' "$out"
if ((failed)); then exit 1; fi
if ((incomplete)); then exit 2; fi

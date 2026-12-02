# MobileNetV2 single-pass weight handoff

For the six-result20+25/30+15 and BN cohort, see
[the batch runner instructions](mobilenet_six_handoff.md).
For a new search with stronger initial lambda, earlier adaptation and both
thresholds0.5, see [the aggressive profile](mobilenet_aggressive_handoff.md).
For eight pressure levels including a lambda-cutoff saturation probe, see
[the eight-run cohort](mobilenet_eight_aggressive.md).

`feature/mobilenet-weight-handoff` supports one gated search followed by one
physically compact recovery. Only search-to-recovery transfer is implemented;
MobileNet recovery-to-search is not supported. Existing ResNet cyclic behavior
is preserved.

## One checkpoint for the mask and weights

Enable `cyclic_channel_pruning.weight_handoff.enabled` with `max_cycles: 1`.
MobileNet then requires `channel_selection: handoff_checkpoint`; this is also
the default selection source for MobileNet when handoff is enabled.

`weight_handoff.checkpoint_name` chooses the search checkpoint. `best.pt` uses
the search run's validation monitor; `last.pt` selects the last saved epoch.
The checkpoint is read once: its validation channel probabilities define the
mask and its model state initializes recovery. The initializer retains that
same loaded state even if the file path is replaced later. Missing/incomplete
probabilities, a wrong epoch, incompatible model tensors or invalid original
channel coordinates fail before recovery training.

The structural threshold and one-survivor floor retain their existing behavior.
The forward/evaluation gate threshold remains a separate setting.

Transfer copies trained expand/depthwise/project tensors, all BatchNorm
parameters and running buffers, the stem/final convolution and classifier.
Depthwise groups and project input channels use the same original hidden
channel coordinates. The compact model contains no gates. Pretrained parameter
names are preserved so a fresh optimizer keeps the configured feature/head LR
split. AdamW moments and scheduler state are not loaded from search.

## Reference profile and configuration preview

`experiment=mobilenetv2_single_pass_weight_handoff` provides the existing
pretrained MobileNet recipe with a single 30-epoch search and 15-epoch recovery.
It uses internal/output gates, structural threshold 0.9, forward threshold 0.5,
LS0, adaptive lambda with automatic step, no entropy regularization and a
6/10 percentage-point accuracy band. It is a reference recipe, not the earlier
ten-run hyperparameter grid. Method hyperparameters remain configurable. Automatic step sizing uses the full
30-epoch search horizon (`auto_log_step_epoch_fraction: 1.0`), leaving 20 updates
after warmup10. Other recipes retain their existing default horizon.

Supply a directory containing an existing matching dense-validation
`history.csv` covering search epochs 1-30. Missing or incomplete reference data
fails before training; this profile does not train a new dense reference.

Preview from the repository root without loading data or starting training:

```bash
.venv/bin/python src/net_complexity/cli/cyclic_train.py \
  --config-name cyclic_channel_train \
  experiment=mobilenetv2_single_pass_weight_handoff \
  training_arguments.adaptive_lambda.baseline_history_dir=/path/to/existing/reference \
  --cfg job --resolve
```

Remove `--cfg job --resolve` to execute with the prepared TinyImageNet data,
pretrained cache and validation reference. Set `mlflow.enabled=false` to run
without MLflow; the MobileNet handoff honors this setting in recovery as well.
The driver rejects multiple MobileNet cycles, disabled adaptive search,
nonzero label smoothing, nonpositive phases and paths exceeding 150 total
training epochs. The provided profile uses 45 epochs per model.

## Recovery BatchNorm ablation

The native and pretrained MobileNet channel recipes expose:

```yaml
cyclic_channel_pruning:
  recovery_batchnorm_recalibration:
    enabled: false
    num_batches: 200
```

With `enabled: true`, the train-only pass runs after trained weights have been
copied and before the first recovery optimizer update. It resets/rebuilds BN
running statistics with cumulative averaging; trainable parameters, optimizer
state and training epoch/update counters are unchanged. Non-BN modules remain
in eval mode during calibration. Module modes, BN momentum and local training
RNG/DataLoader-generator state are restored afterwards.

With `enabled: false`, no additional pass runs. Ordinary BN updates during
recovery training continue. Search is unaffected. The older
`training_arguments.batchnorm_recalibration` controls a separate post-training
pass; the MobileNet reference profile disables it. Keep that legacy pass off
for an isolated pre-recovery ablation. Exact epoch-resume with an enabled
initial pass is rejected to avoid repeating calibration on saved state.

## Results and provenance

Search constructs only train/validation loaders and performs no official-test
evaluation. Recovery selects its best checkpoint on validation and evaluates
that frozen compact deployment on the official test split without BN updates.
Final quality is `final_result.test_metrics`; search validation and compact
parameter counts are reported separately.

`cyclic_summary.json` records the selected search epoch, checkpoint SHA256,
mask and held adaptive-controller state in `search_selections`. Recovery
`config_resolved.yaml` and summary runtime metadata carry the corresponding
`search_handoff` receipt. Source controller state is held for provenance;
ungated recovery does not regularize gates or run an adaptive controller.

The optional calibration result records its actual batch/example counts and
`position: before_training`. Search and recovery keep `best.pt` and `last.pt`;
the handoff does not delete checkpoints.

## Phase timestamps

Every epoch prints UTC timestamps with an explicit `+00:00` offset for the
start and end of training, validation and post-epoch work. Post-epoch work
includes metric aggregation, controller decisions, checkpoints, history
writes and callbacks. The final `Epoch ...` line also includes `timestamp_utc`.
Each RunHistory directory contains the same phase events in
`phase_events.jsonl`; completed phases include their wall duration in seconds.
These markers let GPU monitoring samples be matched to the active phase.

The events describe host phase boundaries. They do not add CUDA synchronization
or measure data loading, forward and backward separately. The existing
`train_time_sec` and `valid_time_sec` fields remain in `history.csv`.
Its `epoch_time_sec` snapshot precedes the final checkpoint/history writes;
the console epoch duration and post-epoch end event are recorded after those
writes. Use the phase events when investigating persistence overhead.

An already running Python process keeps its previously loaded code. These
timestamps become available in subsequent launches using the updated source;
updating the checkout does not instrument the existing process.

## CPU profile of a running search

Collect two minutes of per-thread CPU activity and Python stack samples:

```bash
git fetch origin
git show origin/feature/mobilenet-weight-handoff:scripts/profile_mobilenet_cpu.sh > /tmp/profile_mobilenet_cpu.sh
bash /tmp/profile_mobilenet_cpu.sh
```

The standalone script runs from the repository root and finds the single live
aggressive MobileNet cyclic CLI process. Set `CPU_PROFILE_PID` to select an
explicit PID when necessary, and `CPU_PROFILE_SECONDS` to change the duration
(default 120, maximum 3600). Fetching the script does not change the running
checkout's HEAD or source files.

The output is one timestamped archive under `outputs/diagnostics`. It includes
UTC observation times, thread activity from `top -H`, CPU quota/pressure
counters, the main thread's scheduler counters and, when permitted, a
`python.speedscope.json` stack profile. An existing `py-spy` is reused; otherwise
its binary wheel is installed without dependencies into a fresh `/tmp`
directory. The repository virtual environment is not modified.

Stack sampling uses `--nonblocking --idle --threads` at 50 Hz. Idle stacks help
locate waits; their sample weights are not CPU-utilization percentages. This
mode does not collect native C++ worker-thread stacks, so combine it with the
per-thread CPU log. Linux/container permissions can forbid reading another
process's memory. Such failures are recorded in the archive while CPU counters
are still collected; the script does not change permissions or start another
training process. It never signals the target process.

## CPU preprocessing thread probe

Compare the current search's train/validation transforms with 12, 4 and 1 CPU
threads, without constructing a model or executing optimizer updates:

```bash
git fetch origin
git show origin/feature/mobilenet-weight-handoff:scripts/benchmark_mobilenet_preprocessing.py > /tmp/benchmark_mobilenet_preprocessing.py
.venv/bin/python /tmp/benchmark_mobilenet_preprocessing.py
```

The probe reads the newest `mobilenet_gap99_100_*` search's resolved config;
`--config` selects another existing resolved config and `--data-root` overrides
its dataset path. It uses a fixed random subset of 256 training images, decoded
before timing, and measures both actual transform pipelines plus tensor
stacking at batch 128. Each thread setting runs in a fresh process with matching
OpenMP/MKL/OpenBLAS settings. The default is two repeats per pipeline; `--threads`,
`--images`, `--batch-size` and `--repeats` control this bounded CPU-only probe.

The result JSON in `outputs/diagnostics` includes UTC timestamps, source-config
and selected-path hashes, package versions, actual thread counts and preparation
throughput. Background training can affect the measurements. The rates exclude
JPEG decoding, disk reads, pinning and model execution, and are not epoch-time
predictions. No GPU work, DataLoader workers or shared-memory queues are used.

## Single 99/100 run with eight CPU threads

`scripts/run_mobilenet_99_100_cpu8.sh` starts a new independent 30-search plus
15-recovery run of the existing 99/100-percentage-point saturation variant.
It uses lambda_init1, warmup10, the automatic epoch11 horizon, adaptive lambda,
LS0, batch128 and workers0. Existing outputs and checkpoints remain in their
original directories. The current cyclic CLI does not offer exact continuation
of this legacy MobileNet run's optimizer/controller through a resume argument;
this launcher starts from the profile's ImageNet initialization.

Before changing the checkout or launching, the script refuses to proceed if
another cyclic CLI training process is present, including a stopped process.
Finish the old foreground job explicitly first. For a job paused with Ctrl+Z,
use `fg` in its original terminal and then Ctrl+C; wait for its shell prompt.
The launcher does not send signals to existing training jobs.

The script updates only feature/mobilenet-weight-handoff with a fast-forward
pull, sets OpenMP/MKL/OpenBLAS threads to8, checks the actual PyTorch thread
count and CUDA availability, and validates the dataset location and accepted
reference-history hash. The existing dataset is
`data/imagenet/tiny-imagenet-200`; reference metadata is under
`outputs/baselines/mobilenet_validation_reference`.

Timestamped outputs/logs use the `mobilenet_gap99_100_cpu8_` prefix. Compare
epochs2–3 against unpaused baseline epochs; the first epoch includes startup
effects and any epoch containing a diagnostic pause is unsuitable for a raw
speed comparison. This run changes CPU resources and logging names only;
other speed optimizations should be evaluated separately.

# MobileNetV2 on TinyImageNet-200, paired log steps

Run from the server repository root with its existing GPU environment in
`.venv`. The two input directories default to `/data` and `/outputs/baselines`.
If the files are absent there the script checks `data` and `outputs/baselines`
inside the repository. Set DATA_DIR and BASELINE_DIR to override the paths.

* Upload all eight parts, from `tiny-imagenet-200.zip.part-a.sub-a` through
  `tiny-imagenet-200.zip.part-d.sub-b`. The script verifies the joined SHA256
  and restores the data under `imagenet/tiny-imagenet-200`. It keeps the parts
  and reuses an existing dataset after counting the images.
* Upload `mobilenet_baseline_partial.tar.gz`. The accepted archive is the
  20261002_194727 pretrained baseline. Only the metadata and the validation
  history are imported. Epochs 1–30 of the available 86 supply feedback.
  No baseline fit or checkpoint load occurs. The search uses torchvision
  IMAGENET1K_V2 weights, which must be cached or downloadable.

```bash
git fetch origin feature/mobilenet-tinyimagenet-lambda-steps &&
ref=$(git rev-parse FETCH_HEAD) &&
git show "${ref}:scripts/launch_mobilenet_lambda_steps.sh" | bash -s -- "$ref"
```

Append `--inspect` after the last argument to prepare data and verify the
CUDA setup and composed configurations only. For CPU inspection use
`--inspect-cpu`, which uses a separate output directory. With no flag the
launcher starts one sequential CUDA queue under nohup after inspection.
It prints the PID and log. It uses an isolated source clone under outputs/sources
and leaves the current branch and working files alone.

## Protocol

The manifest is `configs/mobilenet_lambda_steps.json`. Soft/hard bands are
2/4, 4/8 and 6/10 percentage points. For each band the fixed-step search and
its recovery finish first, followed by the accelerated search and recovery.
Both controllers start at 0.0001, hold for 3 epochs and then compare current
reference accuracy to the last 3 epochs of gated validation accuracy every epoch.
Within each pair only the acceleration flag and run labels differ.

The base log step is ln(1.25). The accelerated variant can double it twice
while the mean closing probability grows by less than 0.02 per epoch and
accuracy permits increasing lambda. The controller from d927e43 resets
acceleration for growth at or above 0.02, including above 0.07, and for
hold or decrease. A zero count of boosted epochs means acceleration never
took effect in that search.

Each search uses seed 42, batch 128, the MobileNet paper initialization,
internal and output gates, forward threshold 0.5 and selection threshold 0.9.
The phase budgets are 30 search epochs and 15 compact recovery epochs.
Transfer the mask and surviving weights from epoch 30. Select the compact
model by validation and evaluate it once on the held-out labeled TinyImageNet
validation images used as the project test split. One seed per setting.

## Outputs

See `outputs/runs/mobile_steps_<first 12 commit characters>/`. The per-run
`comparison.csv` includes the validation and test fractions, selected epoch
and physical parameter counts. The paired `pairs.csv` reports test percentages
and accelerated minus fixed differences in percentage points and parameters.
Deltas appear only for complete pairs. Search histories and resolved configs
remain available. Repeat the same command to reuse completed, verified
stages. The runner refuses to overwrite an incomplete stage or changed inputs.

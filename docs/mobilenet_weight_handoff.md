# MobileNet weight handoff: recovery BatchNorm ablation

The handoff implementation is being developed on `feature/mobilenet-weight-handoff`.
Transfer directions and checkpoint selection are still under discussion.

The pre-recovery BatchNorm pass is independently configurable in the native and
pretrained MobileNet `ours_iterative_channels` experiment recipes:

```yaml
cyclic_channel_pruning:
  recovery_batchnorm_recalibration:
    enabled: false
    num_batches: 200
```

Set `enabled: true` to recalibrate before the first optimizer update of each
structural recovery, after any model weight initializer. The pass uses only the
training loader and changes BN running statistics and counters. Trainable
parameters, optimizer state and training epoch/update counters are unchanged.
Dropout and other non-BN modules stay in evaluation mode during this pass. BN
momentum and model modes are restored afterwards, along with the local training
RNG and DataLoader generator state.

With `enabled: false`, there is no additional pass; ordinary BN updates during
recovery training still run. Search configuration is unaffected. No extra epochs
or experiment runs are scheduled by this option.

Preview the ablation configuration without starting training:

```bash
.venv/bin/python src/net_complexity/cli/cyclic_train.py \
  --config-name cyclic_channel_train \
  experiment=ablation_mobilenetv2_tinyimagenet200_pretrained/ours_iterative_channels/mobilenetv2_tinyimagenet200 \
  cyclic_channel_pruning.recovery_batchnorm_recalibration.enabled=true \
  cyclic_channel_pruning.recovery_batchnorm_recalibration.num_batches=200 \
  --cfg job --resolve
```

The historical experiment recipe still needs the complete handoff and an
appropriate training budget before it is used for a new experiment.

The driver forwards this option to
`training_arguments.pre_training_batchnorm_recalibration` for recovery only.
Its actual batch/example counts and `position: before_training` are saved under
`pre_training_batchnorm_recalibration` in the run metadata and returned result.
The older `training_arguments.batchnorm_recalibration` controls a separate
post-training pass and retains its existing behavior. The MobileNet recipes
disable that legacy pass; keep it disabled for an isolated pre-recovery ablation.

Exact epoch-resume with an enabled pre-training pass is rejected so that
resuming cannot silently repeat calibration over a saved training state.

# MobileNet handoff with ResNet-style gate initialization

Profile: `experiment=mobilenetv2_single_pass_weight_handoff_aggressive`.
This is a new 30-epoch search followed by 15 epochs of physical recovery.
It does not reuse or extend a previous trained model.
Updated on2026-12-01. The earlier2026-11-30 profile is retained in commit5bbb228.

| Setting | Previous six-result cohort | Aggressive profile |
| --- | --- | --- |
| Forward/evaluation threshold | 0.9 | 0.5 |
| Physical export threshold | 0.9 | 0.5 |
| Gate initialization | paper, p(open) about0.87 | paper_resnet50, p(open) about0.98 |
| Gate boundaries | Internal + residual output | Internal only |
| Initial lambda | 0.001 or 0.003 | 0.1 |
| Adaptive-controller warmup | 10 for search30 | 5 |
| Automatic-step horizon | End of search | First third of search |
| Validation soft/hard gap | 6/10 percentage points | 10/15 percentage points |
| Gate weight decay | 0.0005 | 0 |
| Gate/classifier/backbone starting LR | 0.001/0.001/0.0001 | 0.001 for all |
| Pre-recovery train-only BN calibration | Off or200 batches | On,200 batches |
| Training budget | 30 + 15 | 30 + 15 |

For a second, more permissive accuracy band, use
`experiment=mobilenetv2_single_pass_weight_handoff_aggressive_widegap`.
It changes only the band to15/20percentage points and the output labels.
These are accuracy-gap thresholds for the adaptive lambda controller, not
parameter-count targets or pruning quotas. Wider gaps permit stronger search
quality degradation; recovery quality is measured rather than guaranteed.

## Why these settings

The paper gate initialization uses off/on logits 0.1/2.0 plus small noise,
giving p(open) about 0.87. Deterministic evaluation at threshold0.9 therefore
starts with almost every gate closed, including internal widths. Poor
validation can then make the controller hold or decrease lambda. This is a
code-derived explanation to investigate, not a diagnosis confirmed by the
unavailable previous training histories.

The new profile uses the ResNet stochastic-ST initialization: off/on logits
0.1/4.0 with independent Gaussian noise of standard deviation0.02, giving
p(open) about0.98016. This is a more open initialization than paper0.87, not
an initial pruning mask. At threshold0.5 the gates start open. Training retains stochastic hard
Gumbel gates; validation and physical export use the same probability cutoff.
The regularizer must actually move p(open) below0.5 to remove a channel.
Changing the Gumbel temperature alone does not move the deterministic cutoff,
which is computed from the untempered posterior.

Initial lambda0.1 is about33 or100 times the previous MobileNet values.
Adaptive warmup keeps this initial lambda for five epochs; it does not disable
regularization or bypass gates. Warmup5/search30 matches ResNet's10/60ratio.
The one-third auto-step horizon also matches ResNet. The auto step is
ln(10/0.1)/(10-5), about0.921034 per update (a multiplier of about2.512).
If every eligible update increases lambda, the end-of-epoch value reaches10
at epoch10, used for training from epoch11. With cosine30, appreciable learning
rate remains.
Accuracy feedback can hold or reverse these changes; the inherited lambda
bounds are1e-8to80, matching ResNet. The horizon only sizes the step: updates continue until
the end of search. Pruning-rate step boosts and gate reopening remain off.

Only internal-width gates remain enabled, as in the selected ResNet search.
MobileNet couples expand output, depthwise channels and project input with one
gate per expanded block; the16gates include non-residual blocks. The new
`model.backbone.block.gate_output` option defaults totrue, preserving existing
MobileNet recipes, and isfalse in these two profiles. This removes pressure on
the cheaper residual-output boundary while retaining the main prunable width.
Before a single search there are no permanent drops, so the existing per-gate
survivor mean has the same denominator as the initial-width mean in ResNet;
recovery is ungated. The existing MobileNet accuracy-feedback controller is
retained; this is a parameter port, not a port of ResNet's one-shot driver.

AdamW uses LR0.001 for gates, classifier and pretrained features, weight
decay0.0005 for model weights and0for gates. MobileNet still starts from
ImageNet1K_V2 with ImageNet preprocessing; ResNet's random CIFAR initializer is
not substituted. Dataset, normalization and architecture stay MobileNet-specific.
The immutable historical dense-validation reference is reused. Its original
150-epoch schedule and pretrained LR split are not relabeled as this new
30-epoch/common-LR recipe, and a matching new dense baseline is not trained.
Accuracy gaps here are measured against that historical reference.
Entropy regularization and label smoothing remain zero.
Recovery copies trained weights and BN statistics
from the same epoch30 last.pt that supplies the mask, creates a fresh optimizer
and cosine schedule, and performs train-only BN calibration on200batches before
the first recovery optimizer update, as in the selected ResNet runs. Set
`cyclic_channel_pruning.recovery_batchnorm_recalibration.enabled=false` for
the BN-off ablation. Ordinary recovery training still updates BN. Final recovery checkpoint selection uses validation;
official test evaluates that frozen compact checkpoint.

Half the dense2480072 parameters would be about1240036. This is a reporting
goal, with no target loss, rank-based removal, parameter budget or size gate.
The current loss averages open probabilities per gate rather than weighting
each channel by physical parameter savings. Half the gated channels does not
imply half the total parameters. Whether this profile reaches that size and
what quality it retains require an actual run; no training results are claimed.

## Weight-transfer verification

The focused CPU regression suite passes151tests, including public-driver
best/last checkpoint selection and BN on/off. Four new full-width MobileNetV2
audits cover all17blocks, both internal-only and internal+output gating, and
irregular masks keeping half or just one channel per gate. Every retained
Conv/BN tensor is checked against independently sliced original coordinates,
including BN affine parameters, running moments and num_batches_tracked;
stem/final-conv/classifier are checked too. Depthwise groups and original
pretrained LR-group names are preserved. Source tensors are unchanged.
Frozen deterministic logits agree within atol2e-5/rtol2e-4 before BN calibration
or recovery training. These are synthetic non-default weight/BN states, not
the unavailable server-trained checkpoints or real-data accuracy measurements.
MobileNet handoff export now closes exact p(open)==threshold ties, matching
hard evaluation's open-iff-p>threshold decision. Public best/last driver tests
include this boundary. Legacy ResNet's strict-less export policy is unchanged.

The inherited nonempty-group floor can keep one channel whose live posterior
is below0.5 if an entire group would otherwise disappear. In that case the
exported fixed mask differs from raw deterministic search gating. Weight
transfer is defined for the final exported survivor mask; equality with the
raw search forward requires that mask to match its live hard decisions. This
case has a separate regression test. The existing floor is not a half-size
target and is unchanged by these profiles.

## Server command

Run from the repository root with the existing virtual environment. The
accepted baseline archive is required; the importer copies only its existing
validation metadata and does not train a reference.

```bash
.venv/bin/python scripts/prepare_mobilenet_reference.py \
  --archive outputs/baselines/mobilenet_baseline_partial.tar.gz \
  --output-dir outputs/baselines/mobilenet_validation_reference
```

After that command succeeds, launch the new profile:

```bash
mkdir -p outputs/logs
nohup .venv/bin/python -u src/net_complexity/cli/cyclic_train.py \
  --config-name cyclic_channel_train \
  experiment=mobilenetv2_single_pass_weight_handoff_aggressive \
  > outputs/logs/mobilenet_handoff_resnet_init_20261201.log 2>&1 < /dev/null &
```

Each launch creates a timestamped directory under
`outputs/runs/mobilenet_handoff_resnet_init_20261201`. The wide-gap profile uses
`outputs/runs/mobilenet_handoff_resnet_init_widegap_20261201` and should have its
own launcher log. These profiles use
the normal cyclic-training CLI, not the fixed six-result cohort runner.
The old JSON cohort and its outputs remain a separate experiment. Do not
update a checkout used by a live cohort merely to obtain this new profile;
use a separate checkout when another training process is still using it.

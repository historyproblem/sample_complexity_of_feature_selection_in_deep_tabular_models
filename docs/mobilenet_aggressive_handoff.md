# MobileNet handoff with earlier adaptive regularization

Profile: `experiment=mobilenetv2_single_pass_weight_handoff_aggressive`.
This is a new 30-epoch search followed by 15 epochs of physical recovery.
It does not reuse or extend a previous trained model.

| Setting | Previous six-result cohort | Aggressive profile |
| --- | --- | --- |
| Forward/evaluation threshold | 0.9 | 0.5 |
| Physical export threshold | 0.9 | 0.5 |
| Initial lambda | 0.001 or 0.003 | 0.1 |
| Adaptive-controller warmup | 10 for search30 | 3 |
| Automatic-step horizon | End of search | Middle of search |
| Validation soft/hard gap | 6/10 percentage points | 6/10 percentage points |
| Training budget | 30 + 15 | 30 + 15 |

## Why these settings

The paper gate initialization uses off/on logits 0.1/2.0 plus small noise,
giving p(open) about 0.87. Deterministic evaluation at threshold0.9 therefore
starts with almost every gate closed, including internal widths. Poor
validation can then make the controller hold or decrease lambda. This is a
code-derived explanation to investigate, not a diagnosis confirmed by the
unavailable previous training histories.

At threshold0.5 those gates start open. Training retains stochastic hard
Gumbel gates; validation and physical export use the same probability cutoff.
The regularizer must actually move p(open) below0.5 to remove a channel.
Changing the Gumbel temperature alone does not move the deterministic cutoff,
which is computed from the untempered posterior.

Initial lambda0.1 is about33 or100 times the previous values. Adaptive warmup
keeps this initial lambda for three epochs; it does not disable regularization
or bypass gates. The auto step is ln(10/0.1)/(15-3), about0.383764 per update
(a multiplier of about1.468). If every eligible update increases lambda, the
end-of-epoch values are1 at epoch9 and10 at epoch15, used for training from
epochs10 and16 respectively. With cosine30, appreciable learning rate remains.
Accuracy feedback can hold or reverse these changes; the inherited lambda
bounds still apply. The horizon only sizes the step: updates continue until
the end of search. Pruning-rate step boosts and gate reopening remain off.

Internal and output gates remain enabled. Entropy regularization and label
smoothing remain zero. Recovery copies trained weights and BN statistics
from the same epoch30 last.pt that supplies the mask, creates a fresh optimizer
and cosine schedule, and performs no extra BN calibration. Ordinary recovery
training still updates BN. Final recovery checkpoint selection uses validation;
official test evaluates that frozen compact checkpoint.

Half the dense2480072 parameters would be about1240036. This is a reporting
goal, with no target loss, rank-based removal, parameter budget or size gate.
The current loss averages open probabilities per gate rather than weighting
each channel by physical parameter savings. Half the gated channels does not
imply half the total parameters. Whether this profile reaches that size and
what quality it retains require an actual run; no training results are claimed.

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
  > outputs/logs/mobilenet_handoff_aggressive_thr05_20261130.log 2>&1 < /dev/null &
```

Each launch creates a timestamped directory under
`outputs/runs/mobilenet_handoff_aggressive_thr05_20261130`. This profile uses
the normal cyclic-training CLI, not the fixed six-result cohort runner.
The old JSON cohort and its outputs remain a separate experiment. Do not
update a checkout used by a live cohort merely to obtain this new profile;
use a separate checkout when another training process is still using it.

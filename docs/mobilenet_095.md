# Reuse s04_h08_fixed for three higher-threshold masks

Start in the same server checkout that produced outputs/runs/mobile_steps_64c251cbf1b4.
The original search checkpoint must still be there. No archive import, new search,
baseline training or change to the original results is involved.

```bash
git fetch origin feature/mobilenet-s04-h08-caps &&
ref=$(git rev-parse FETCH_HEAD) &&
git show "${ref}:scripts/launch_mobilenet_095.sh" | bash -s -- "$ref"
```

Append --inspect for preflight only. The launcher checks CUDA, the data, the
original search record, the saved recovery configuration and the SHA-256 of
the original epoch-30 last.pt. It checks mask hashes from the original gate
history and tries the physical weight transfer for every cap before training.
Each model starts from the same search weights. The pretrained and new weight
learning rates, optimizer, seed 42, data split, 15-epoch cosine recovery, batch
size 128 and eight CPU threads follow the previous run. Search feedback used
4/8 pp and a fixed log step. There is no gate penalty during physical recovery.

| Probability threshold | Removal budget | Removed channels | Physical parameters |
|---|---:|---:|---:|
| 0.95 | 10% | 1010 | 2235514 |
| 0.95 | 20% | 1821 | 2011053 |
| 0.95 | 30% | 2583 | 1810909 |

The cap applies to estimated channel costs on the gated model. Actual savings
use physical parameters relative to the 2480072-parameter dense baseline.
The runner selects by validation, tests the selected model once per cap and
updates outputs/runs/mobile_s04_h08_thr095_caps_20261219/comparison.csv.
The differences are test percentage points relative to 70.42% (original 0.90)
and 71.6% (dense). These comparisons are exploratory because previous test
results helped choose this search. Repeating the command skips completed caps
and stops on an incomplete stage. Logs and original checkpoints are retained.

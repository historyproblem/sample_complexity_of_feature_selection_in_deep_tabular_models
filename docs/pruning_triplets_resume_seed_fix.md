# Recovery seed override: frozen artifact reuse fix

Continuation log pruning_search_triplets_continue_St6ci4EX.log is new evidence:
seed42 cached predictions were reused, then the reader rejected seed43 with
"configured method/repeat/handoff policy differs". No new training happened.

Training correctly records recovery_training_seed and effective_branch_plan in
provenance, keeping config.seed/split42 unchanged. The frozen reader previously
rebuilt its plan from config.seed only. It now honors the explicit override ONLY
for inherited-only ablations with a reused-search source, a nonnegative integer
seed and an effective plan identical to the configured plan except that seed.
Branch JSON/checkpoint provenance must agree. Method, repeat, optimizer, scheduler,
weights, mask, normalization, selection and150epoch ledger checks remain intact.

Regression tests use tiny CPU artifacts, not real ResNet training. They exercise
actual prepare_branches and DeploymentTests.existing with nondefault seeds and
cached predictions, plus refusal of inconsistent provenance/seeds/policies.

The repair tool creates a NEW clean worktree for the reader fix. It verifies
EVERY training-code hash against the EXISTING queue receipt before launching.
The training script, engine, configuration and test runner must be byte-identical;
the unchanged main driver also checks all resolved configuration hashes as before.
No receipt is migrated or weakened. The old worktree and all model/prediction
files remain untouched. Only the artifact reader differs, and the exact commit
and reader hash are recorded in evaluator_seed_fix.json. New fits record the
clean fix commit in their provenance.

Run from the server repository root, after exiting the old tail with Ctrl+C:

```sh
git fetch origin &&
git show origin/feature/resnet50-night-target4:scripts/repair_triplet_evaluator.py > /tmp/repair_triplet_evaluator.py &&
.venv/bin/python /tmp/repair_triplet_evaluator.py --hours 10
```

The output remains outputs/runs/pruning_search_triplets_20261210_171445.
A unique new source worktree is created under outputs/pro_model_review/. The tool refuses
launching while a triplet queue is running. It creates a log before launching the
unchanged queue under nohup, then tail-F. A fresh relative10hour window applies.
Completed trial01 search/recoveries/tests are reused, pending trial02 rec42/43/44
runs next, followed by the remaining search grid. No reinstall or expensive
preflight is repeated. --check-only creates/verifies the worktree without launching a
queue; --commit selects a specific fetched fix commit for reproducibility.

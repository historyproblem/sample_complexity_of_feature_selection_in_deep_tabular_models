"""Cohort orchestration and reuse, with no target-size filtering or GPU jobs."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import run_mobilenet_six as cohort
import prepare_mobilenet_reference as prepare
from test_prepare_mobilenet_reference import make_archive


def setup_plan(tmp_path):
    archive = tmp_path / "baseline.tar.gz"
    digest, _, _ = make_archive(archive)
    output = tmp_path / "cohort"
    reference = prepare.import_reference(archive, output / "reference", digest)
    identity = json.loads((reference / "reference_provenance.json").read_text())
    plan = cohort.build_plan(cohort.load_manifest(), output=output, reference=identity, device="cpu")
    return plan, cohort.compose_configs(plan)


class FakeTraining:
    def __init__(self, fail_at=None):
        self.calls = []
        self.fail_at = fail_at

    def __call__(self, cfg, root, *, search_only=False, reuse_search_from=None):
        root = Path(root)
        self.calls.append(("search" if search_only else "recovery", root.name))
        if len(self.calls) == self.fail_at:
            raise RuntimeError("Injected failure")
        directory = root / ("cycle_0/run" if search_only else "final/run")
        (directory / "checkpoints").mkdir(parents=True)
        for name in ("best.pt", "last.pt"):
            (directory / "checkpoints" / name).write_bytes((root.name + name).encode())
        if search_only:
            checkpoint = directory / "checkpoints/last.pt"
            record = {
                "artifact_type": "single_pass_channel_search", "version": 1, "status": "completed",
                "run_dir_relative": "cycle_0/run", "search_result": {},
                "selection": {"checkpoint": str(checkpoint), "checkpoint_sha256": prepare.sha256_file(checkpoint),
                              "epoch": int(cfg.cyclic_channel_pruning.gumbel_epochs), "pruning_mask": {}},
                # Deliberately outside the old proposal's1.75-1.85M interval.
                # Every recovery still has to run; size is report-only.
                "physical_parameters": 1200000, "mask_sha256": "same_" + root.name,
            }
            cohort.write_json(root / "single_pass_search.json", record)
            return record
        source = json.loads((Path(reuse_search_from) / "single_pass_search.json").read_text())
        result = {"final_result": {
            "run_dir": str(directory), "model_parameters": {"total": source["physical_parameters"]},
            "search_handoff": source["selection"], "test_metrics": {"test_accuracy": 0.7},
            "best_metric_name": "valid_accuracy", "best_metric_value": 0.8, "best_epoch": 1,
        }, "training_cost": {"actual_epochs_executed_this_call": int(cfg.cyclic_channel_pruning.final_epochs)}}
        if cfg.cyclic_channel_pruning.recovery_batchnorm_recalibration.enabled:
            result["final_result"]["pre_training_batchnorm_recalibration"] = {
                "num_batches_processed": 200, "num_examples_processed": 25600,
            }
        cohort.write_json(root / "cyclic_summary.json", result)
        return result


def test_manifest_matches_six_rows_both_thresholds_and_phase_budgets():
    manifest = cohort.load_manifest()
    plan = cohort.build_plan(manifest)
    configs = cohort.compose_configs(plan)
    specs = {item["id"]: item for item in manifest["searches"]}
    assert len(specs) == 4 and len(manifest["runs"]) == 6
    assert sum(s["search_epochs"] for s in specs.values()) + sum(specs[r["search"]]["recovery_epochs"] for r in manifest["runs"]) == 220
    for item in manifest["runs"]:
        cfg = configs["recovery"][item["id"]]
        assert cfg.cyclic_channel_pruning.gumbel_epochs + cfg.cyclic_channel_pruning.final_epochs == 45
        assert cfg.model.backbone.block.gate_threshold == cfg.cyclic_channel_pruning.g_prob_threshold == 0.9
        assert cfg.cyclic_channel_pruning.recovery_batchnorm_recalibration.enabled is item["bn"]
        assert cfg.training_arguments.adaptive_lambda.log_step_init == "auto"
        assert cfg.training_arguments.adaptive_lambda.warmup_epochs == round(cfg.cyclic_channel_pruning.gumbel_epochs / 3)


def test_all_sizes_run_once_and_bn_pairs_reuse_sources(tmp_path):
    plan, configs = setup_plan(tmp_path)
    trainer = FakeTraining()
    result = cohort.execute_plan(plan, configs, trainer=trainer)
    assert result["status"] == "completed"
    assert result["completed_stage_epochs"] == 220
    assert [kind for kind, _ in trainer.calls] == ["search"] * 4 + ["recovery"] * 6
    rows = result["models"]
    assert len(rows) == 6 and all(row["physical_parameters"] == 1200000 for row in rows)
    assert all(row["test_accuracy"] == 0.7 and row["validation_accuracy"] == 0.8 for row in rows)
    assert [row["bn_batches_processed"] for row in rows] == [0, 0, 0, 0, 200, 200]
    assert rows[2]["source_checkpoint_sha256"] == rows[4]["source_checkpoint_sha256"]
    assert rows[3]["mask_sha256"] == rows[5]["mask_sha256"]
    again = FakeTraining()
    reused = cohort.execute_plan(plan, configs, trainer=again)
    assert not again.calls
    assert reused["models"] == rows


def test_partial_future_stage_blocks_every_new_fit(tmp_path):
    plan, configs = setup_plan(tmp_path)
    bound = cohort.bind_configurations(plan, configs)
    cohort.initialize_plan(bound)
    directory = cohort.stage_directory(plan, "recovery", plan["manifest"]["runs"][-1]["id"])
    directory.mkdir(parents=True)
    marker = directory / "user.txt"
    marker.write_text("keep")
    trainer = FakeTraining()
    with pytest.raises(ValueError, match="Partial/foreign"):
        cohort.execute_plan(plan, configs, trainer=trainer)
    assert not trainer.calls and marker.read_text() == "keep"


def test_search_and_recovery_can_be_launched_separately(tmp_path):
    plan, configs = setup_plan(tmp_path)
    searches = FakeTraining()
    initial = cohort.execute_plan(plan, configs, stage="search", trainer=searches)
    assert len(searches.calls) == 4
    assert initial["status"] == "searches_completed"
    assert all(row["test_accuracy"] is None for row in initial["models"])
    recoveries = FakeTraining()
    final = cohort.execute_plan(plan, configs, stage="recover", trainer=recoveries)
    assert len(recoveries.calls) == 6
    assert all(kind == "recovery" for kind, _ in recoveries.calls)
    assert final["completed_stage_epochs"] == 220


def test_changed_completed_checkpoint_blocks_reuse_before_any_fit(tmp_path):
    plan, configs = setup_plan(tmp_path)
    cohort.execute_plan(plan, configs, trainer=FakeTraining())
    first = plan["manifest"]["searches"][0]["id"]
    checkpoint = cohort.stage_directory(plan, "search", first) / "cycle_0/run/checkpoints/last.pt"
    checkpoint.write_bytes(checkpoint.read_bytes() + b"changed")
    trainer = FakeTraining()
    with pytest.raises(ValueError, match="artifact changed"):
        cohort.execute_plan(plan, configs, trainer=trainer)
    assert not trainer.calls


def test_changed_configs_cannot_reuse_existing_results(tmp_path):
    plan, configs = setup_plan(tmp_path)
    cohort.execute_plan(plan, configs, trainer=FakeTraining())
    changed = deepcopy(configs)
    first = next(iter(changed["search"].values()))
    first.model.lambda_coef *= 2
    trainer = FakeTraining()
    with pytest.raises(ValueError, match="code/config/reference changed"):
        cohort.execute_plan(plan, changed, trainer=trainer)
    assert not trainer.calls


def test_reference_tampering_blocks_even_fully_completed_cohort(tmp_path):
    plan, configs = setup_plan(tmp_path)
    cohort.execute_plan(plan, configs, trainer=FakeTraining())
    reference = Path(plan["output"]) / "reference/history.csv"
    reference.write_text(reference.read_text() + "changed")
    trainer = FakeTraining()
    with pytest.raises(ValueError, match="refusing to replace"):
        cohort.execute_plan(plan, configs, trainer=trainer)
    assert not trainer.calls


def test_failure_keeps_completed_rows_and_partial_checkpoint_without_retry(tmp_path):
    plan, configs = setup_plan(tmp_path)
    trainer = FakeTraining(fail_at=7)
    with pytest.raises(RuntimeError, match="Injected failure"):
        cohort.execute_plan(plan, configs, trainer=trainer)
    report = json.loads((Path(plan["output"]) / "comparison.json").read_text())
    assert report["status"] == "failed"
    assert [row["status"] for row in report["models"][:3]] == ["completed", "completed", "failed"]
    retry = FakeTraining()
    with pytest.raises(ValueError, match="Partial or changed"):
        cohort.execute_plan(plan, configs, trainer=retry)
    assert not retry.calls


def test_dry_run_needs_no_data_or_reference_and_prints_exact_budget():
    result = subprocess.run([sys.executable, str(SCRIPTS / "run_mobilenet_six.py"), "--dry-run"],
                            cwd=SCRIPTS.parent, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    plan = json.loads(result.stdout)
    assert plan["unique_training_epochs"] == 220
    assert len(plan["searches"]) == 4 and len(plan["recoveries"]) == 6

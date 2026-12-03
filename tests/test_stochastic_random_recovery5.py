"""Random-only controls: frozen sources, no repeated search/control training."""
from copy import deepcopy
import json
from pathlib import Path
import re
import sys

from omegaconf import OmegaConf
import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_stochastic_random_recovery5 as driver
from net_complexity.training.one_shot_pruning_config import compose_config, validate_config
from net_complexity.training.pruning_measurement import state_hash
from test_pruning_ablations import fixture as synthetic_config
from test_stochastic_st_followup import arguments
from test_stochastic_pruning_test import deployment, fake_loader


@pytest.fixture(autouse=True)
def one_cpu_thread():
    previous = torch.get_num_threads(); torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_five_frozen_sources_450_epochs_and_only_random_branch(tmp_path):
    study = driver.load_study(driver.DEFAULT_CONFIG)
    plan = driver.main(["--dry-run", "--output", str(tmp_path / "absent")])
    assert (plan["new_searches"], plan["new_recoveries"], plan["new_training_epochs"]) == (0, 5, 450)
    assert plan["recovery_branches"] == ["random"] and plan["official_test_after_each_recovery"]
    assert [r["expected_parameters"] for r in study["architectures"]] == [5963562, 6450172, 9080879, 16678066, 21362688]
    for row in study["architectures"]:
        cfg = driver.configured(study, row, arguments(None))
        baseline = compose_config("experiment/pruning_v3/stochastic_st_inheritance", [
            f"training_arguments.adaptive_lambda.soft_drop={row['soft_drop']}",
            f"training_arguments.adaptive_lambda.hard_drop={row['hard_drop']}",
        ], dense_source=ROOT / study["reference_output"])
        baseline.device = cfg.device; baseline.one_shot.branches = ["random"]
        assert OmegaConf.to_container(cfg, resolve=True) == OmegaConf.to_container(baseline, resolve=True)
        assert validate_config(cfg) == 150
    assert not (tmp_path / "absent").exists()


@pytest.mark.parametrize("drift", ["count", "source", "hash", "seed", "extra"])
def test_invalid_manifest_is_rejected_without_training(tmp_path, drift):
    study = driver.load_study(driver.DEFAULT_CONFIG)
    if drift == "count": study["architectures"].pop()
    elif drift == "source": study["architectures"][0]["source"] = "../old/search"
    elif drift == "hash": study["architectures"][0]["selected_checkpoint_sha256_prefix"] = "invalid"
    elif drift == "seed": study["random_mask_seed"] = 43
    else: study["searches"] = ["not allowed"]
    path = tmp_path / "bad.yaml"; path.write_text(yaml.safe_dump(study))
    with pytest.raises(ValueError): driver.load_study(path)


def test_missing_fifth_source_blocks_before_any_model_or_reference_read(tmp_path, monkeypatch):
    study = driver.load_study(driver.DEFAULT_CONFIG)
    monkeypatch.setattr(driver, "ROOT", tmp_path)
    for row in study["architectures"][:4]:
        source = tmp_path / row["source"]; control = source.parent / "recovery"
        paths = [source / name for name in driver.SOURCE_FILES]
        paths += [control / "resolved_config.yaml", control / "one_shot_state.json",
                  control / "inherited/branch_state.json", control / "inherited/deployment.pt",
                  source.parents[2] / "test_evaluation/test_summary.json"]
        for path in paths: path.parent.mkdir(parents=True, exist_ok=True); path.touch()
    monkeypatch.setattr(driver, "prepare_reference", lambda *a: pytest.fail("reference imported with missing source"))
    with pytest.raises(SystemExit) as exc:
        driver.main(["--output", str(tmp_path / "new")])
    assert exc.value.code == 2 and not (tmp_path / "new").exists()


@pytest.mark.parametrize("reuse", [False, True])
def test_only_five_random_recoveries_and_immediate_incremental_tests(tmp_path, monkeypatch, reuse):
    import net_complexity.training.one_shot_pruning as runtime
    study = driver.load_study(driver.DEFAULT_CONFIG); output = tmp_path / "out"; args = arguments(output)
    cells = []
    for row in study["architectures"]:
        cells.append(dict(row=row, config=driver.configured(study, row, args), source=tmp_path / row["id"] / "source",
            output=output / row["id"] / "internal/recovery", review={"physical_parameters": row["expected_parameters"],
            "macs_per_image": 100, "files": {}}, control={"record": {"test": {"accuracy": row["control_test_accuracy"]}}},
            random={}, completed={} if reuse else None))
    monkeypatch.setattr(driver, "preflight", lambda *a: (output, cells))
    monkeypatch.setattr(driver, "check_completed", lambda *a: None)
    events = []

    class Reporter:
        def __init__(self, path, ids, device, branches):
            assert len(ids) == 5 and branches == ("random",)
            self.report = {"runs": []}

        def callback(self, cfg):
            def observed(model, branch, path):
                events.append("test")
                self.report["runs"].append({"architecture": path.parent.parent.name, "test": {"accuracy": .9}})
            return observed

        def existing(self, path):
            events.append("existing_test")
            self.report["runs"].append({"architecture": path.parent.parent.name, "test": {"accuracy": .9}})

        def finish(self):
            assert len(self.report["runs"]) == 5
            return {"status": "completed"}

    monkeypatch.setattr(driver, "DeploymentTests", Reporter)

    def run(cfg, path, **kwargs):
        assert list(cfg.one_shot.branches) == ["random"]
        assert "search_only" not in kwargs and kwargs["reuse_search_from"] is not None
        assert kwargs["bounded_checkpoints"] and not kwargs["keep_epoch_checkpoints"]
        events.append("random90")
        kwargs["frozen_deployment_callback"](None, {"branch": "random"}, path)
        rows = json.loads((output / "random_channel_comparison.json").read_text())
        assert sum(r["status"] == "completed" for r in rows) == events.count("test")

    monkeypatch.setattr(runtime, "run_one_shot_pruning", run)
    assert driver.execute(study, args)["status"] == "completed"
    assert events == (["existing_test"] * 5 if reuse else ["random90", "test"] * 5)
    assert not (output / "followup.lock").exists()


def test_actual_random_only_recovery_slices_trained_weights_and_never_retrains_search(tmp_path, monkeypatch, capsys):
    import net_complexity.training.one_shot_pruning as runtime
    source_cfg = synthetic_config(tmp_path / "inputs")
    source_cfg.one_shot.branches = ["inherited", "scratch"]
    block = source_cfg.model.backbone.resnet_block
    block.train_gate_mode, block.eval_gate_mode = "gumbel_hard", "deterministic_hard"
    block.beta, block.temperature = 1., 1.
    source = tmp_path / "search"
    search = runtime.run_one_shot_pruning(source_cfg, source, search_only=True, bounded_checkpoints=True)
    cfg = deepcopy(source_cfg); cfg.one_shot.branches = ["random"]
    # In this two-channel probe seed42 happens to reproduce the learned mask.
    # Production sources use the manifest's fixed42 and are checked separately.
    cfg.one_shot.random_mask_seed = 43
    validate_config(cfg)
    monkeypatch.setattr(runtime, "build_physical_branches", lambda *a: pytest.fail("constructed a scratch branch"))
    review = {"selected_model_state_hash": search["selection"]["selected_model_state_hash"],
              "mask_hash": search["selection"]["mask_hash"],
              "physical_parameters": search["export_only"]["physical_cost"]["physical_total_parameters"],
              "macs_per_image": search["export_only"]["physical_cost"]["conv_linear_macs_per_image"]}
    expected = driver.prepare_random(source, cfg, review, image_shape=(3, 8, 8))
    pins = {str(p.relative_to(source)): driver.digest(p) for p in source.rglob("*") if p.is_file()}
    events = []; train = runtime.run_training

    def only_recovery(stage, **kwargs):
        assert stage.run_history.run_name == "random"
        assert stage.training_arguments.accuracy_guided_stage.kind == "physical_final"
        assert not stage.training_arguments.adaptive_lambda.enabled
        events.append("random_fit")
        return train(stage, **kwargs)

    def observe(model, branch, path):
        assert (path / "random/deployment.pt").is_file()
        assert state_hash(model.state_dict()) == branch["model_state_hash"]
        events.append("test")

    monkeypatch.setattr(runtime, "run_training", only_recovery)
    result = runtime.run_one_shot_pruning(cfg, tmp_path / "random", reuse_search_from=source,
        bounded_checkpoints=True, keep_epoch_checkpoints=False, frozen_deployment_callback=observe)
    assert events == ["random_fit", "test"] and list(result["branches"]) == ["random"]
    branch = result["branches"]["random"]
    assert branch["mask_hash"] == expected["mask_hash"] != review["mask_hash"]
    assert branch["pre_bn_calibration_state_hash"] == expected["initialization_state_hash"]
    assert branch["initialization"] == "selected_surviving_state" and branch["training_initializer_verified"]
    assert branch["ledger"]["global_training_epoch"] == 5
    assert branch["optimizer_state_initialization"] == "fresh" and branch["bn_calibration"]["batches"] == 1
    assert result["compute_ledger"]["actual_training_epochs_executed"] == 2
    assert result["compute_ledger"]["reused_search_epochs"] == 3
    assert result["export_only"]["bn_calibration_batches"] == 0
    assert branch["final_cost"] == search["export_only"]["physical_cost"]
    assert pins == {str(p.relative_to(source)): driver.digest(p) for p in source.rglob("*") if p.is_file()}
    assert not re.search(r"^\[\d\d:\d\d:\d\d\]", capsys.readouterr().out, re.M)


def test_random_only_core_cannot_start_a_new_search(tmp_path, monkeypatch):
    import net_complexity.training.one_shot_pruning as runtime
    cfg = driver.configured(driver.load_study(driver.DEFAULT_CONFIG),
                            driver.load_study(driver.DEFAULT_CONFIG)["architectures"][0], arguments(None))
    monkeypatch.setattr(runtime, "validate_inputs", lambda *a: pytest.fail("read training inputs"))
    with pytest.raises(ValueError, match="new search training is forbidden"):
        runtime.run_one_shot_pruning(cfg, tmp_path / "absent")


def test_frozen_test_accepts_exactly_one_random_control(tmp_path, monkeypatch, deployment):
    config, model, branch, root = deployment
    config.one_shot.branches = ["random"]
    reporter = driver.DeploymentTests(tmp_path, ["profile"], "cpu", branches=("random",))
    fake_loader(monkeypatch, reporter, [])
    reporter.evaluate(model, {**branch, "branch": "random"}, root, config)
    assert len(reporter.finish()["runs"]) == 1 and reporter.expected == {"profile__random"}


@pytest.mark.parametrize("drift", [None, "source", "metric", "weights", "predictions"])
def test_learned_control_is_reused_only_with_matching_source_and_frozen_test(tmp_path, drift):
    study = driver.load_study(driver.DEFAULT_CONFIG); row = study["architectures"][0]
    cfg = driver.configured(study, row, arguments(None))
    source = tmp_path / "study/profile/internal/search"; source.mkdir(parents=True)
    control = source.parent / "recovery"; (control / "inherited").mkdir(parents=True)
    expected_cfg = deepcopy(cfg); expected_cfg.one_shot.branches = ["inherited", "scratch"]
    OmegaConf.save(expected_cfg, control / "resolved_config.yaml")
    weights = {"weight": torch.tensor([1.])}; weight_hash = state_hash(weights)
    review = {"files": {"selected_checkpoint.pt": "source-hash"}, "mask_hash": "learned-mask", "physical_parameters": 123}
    branch = {"initialization": "selected_surviving_state", "selected_checkpoint_hash": "source-hash",
              "mask_hash": "learned-mask", "model_state_hash": weight_hash,
              "ledger": {"global_training_epoch": 150, "search_epochs_consumed": 60},
              "final_training_epochs_executed": 90, "final_cost": {"physical_total_parameters": 123}}
    if drift == "source": branch["selected_checkpoint_hash"] = "foreign-source"
    driver.write_json(control / "inherited/branch_state.json", branch)
    driver.write_json(control / "one_shot_state.json", {"status": "completed", "branches": {"inherited": branch}})
    checkpoint = control / "inherited/deployment.pt"
    torch.save({**branch, "model_state_dict": weights}, checkpoint)
    test_root = source.parents[2] / "test_evaluation"; test_root.mkdir()
    predictions = test_root / "control.npz"; predictions.write_bytes(b"prediction hash fixture")
    record = {"job": "profile__inherited", "checkpoint_sha256": driver.digest(checkpoint),
              "mask_hash": "learned-mask", "model_state_hash": weight_hash,
              "predictions": predictions.name, "predictions_sha256": driver.digest(predictions),
              "test": {"accuracy": row["control_test_accuracy"], "correct_count": 9329, "example_count": 10000}}
    if drift == "metric": record["test"]["correct_count"] = 1
    elif drift == "weights": checkpoint.write_bytes(b"corrupt checkpoint")
    elif drift == "predictions": predictions.unlink()
    driver.write_json(test_root / "test_summary.json", {"runs": [record]})
    if drift:
        with pytest.raises(ValueError): driver.review_control(source, cfg, review, row)
    else:
        assert driver.review_control(source, cfg, review, row)["record"] == record


def test_standalone_test_stage_does_not_restore_inputs_or_restart_training(tmp_path, monkeypatch):
    study = driver.load_study(driver.DEFAULT_CONFIG); output = tmp_path / "out"; args = arguments(output, stage="test")
    receipt = {}
    for row in study["architectures"]:
        profile = row["id"]; path = output / profile / "internal/recovery"; path.mkdir(parents=True)
        driver.write_json(path / "one_shot_state.json", {"status": "completed"})
        receipt[profile] = {"review": {"physical_parameters": row["expected_parameters"], "macs_per_image": 100},
                            "control": {"record": {"test": {"accuracy": row["control_test_accuracy"]}}}}
    driver.write_json(output / "source_receipt.json", receipt)
    monkeypatch.setattr(driver, "preflight", lambda *a: pytest.fail("test reread original search"))
    monkeypatch.setattr(driver, "prepare_reference", lambda *a: pytest.fail("test required original initializer"))
    events = []

    class Reporter:
        def __init__(self, path, ids, device, branches): self.report = {"runs": []}
        def existing(self, path):
            events.append(path.parent.parent.name)
            self.report["runs"].append({"architecture": events[-1], "test": {"accuracy": .9}})
        def finish(self): return {"status": "completed"}

    monkeypatch.setattr(driver, "DeploymentTests", Reporter)
    assert driver.execute(study, args)["status"] == "completed" and set(events) == set(receipt)

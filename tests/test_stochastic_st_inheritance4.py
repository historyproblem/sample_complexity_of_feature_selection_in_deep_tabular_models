"""E1 pairs, immediate test ordering and tiny real optimization; no CIFAR access."""
from copy import deepcopy
import json
from pathlib import Path
import sys

from omegaconf import OmegaConf
import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_stochastic_st_followup as queue
import run_stochastic_st_full4 as launcher
import stochastic_pruning_test
from net_complexity.training.one_shot_progress import progress_profile, progress_style
from net_complexity.training.one_shot_pruning_config import compose_config, validate_config
from net_complexity.training.pruning_measurement import state_hash
from test_pruning_ablations import fixture as synthetic_config
from test_stochastic_st_followup import arguments, fake_cells
from test_stochastic_pruning_test import deployment, fake_loader

CONFIG = ROOT / "configs/experiment/pruning_v3/stochastic_st_inheritance4.yaml"


@pytest.fixture(autouse=True)
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_four_searches_eight_recoveries_960_epochs_and_threshold_only_changes(tmp_path):
    study = queue.load_study(CONFIG)
    plan = launcher.main(["--config", str(CONFIG), "--dry-run", "--output", str(tmp_path / "absent")])
    assert (plan["new_searches"], plan["new_recoveries"], plan["models"]) == (4, 8, 8)
    assert plan["new_training_epochs"] == 960 and plan["per_model_total_epochs"] == 150
    assert plan["recovery_branches_per_model"] == ["inherited", "scratch"]
    assert plan["test_after_each_recovery"] and not plan["wait_for_original_search_process"]
    assert plan["search_gate_modes"] == {"train_gate_mode": "gumbel_hard",
        "eval_gate_mode": "deterministic_hard", "beta": 1., "temperature": 1.}
    assert [(r["soft_drop"], r["hard_drop"]) for r in study["searches"]] == [
        (.015, .03), (.00025, .0005), (.00025, .03), (.00025, .004)]
    args = arguments(None)
    for row in study["searches"]:
        config = queue.configured(study, row, args)
        baseline = compose_config("experiment/pruning_v3/stochastic_st_inherited", [
            f"training_arguments.adaptive_lambda.soft_drop={row['soft_drop']}",
            f"training_arguments.adaptive_lambda.hard_drop={row['hard_drop']}",
        ], dense_source=ROOT / study["reference_output"])
        baseline.device = config.device
        baseline.one_shot.branches = ["inherited", "scratch"]
        assert OmegaConf.to_container(config, resolve=True) == OmegaConf.to_container(baseline, resolve=True)
        assert validate_config(config) == 150
        assert config.training_arguments.adaptive_lambda.alpha_max == 80
        assert config.training_arguments.adaptive_lambda.alpha_init == .001
        assert config.training_arguments.adaptive_lambda.initial_search_warmup == 10
    assert not (tmp_path / "absent").exists()


@pytest.mark.parametrize("count", [0, 1, 3, 5])
def test_manifest_refuses_other_search_counts(tmp_path, count):
    study = queue.load_study(CONFIG)
    study["searches"] = (study["searches"] * 2)[:count]
    p = tmp_path / "invalid.yaml"
    p.write_text(yaml.safe_dump(study))
    with pytest.raises(ValueError, match="number of models"):
        queue.load_study(p)


def test_manifest_refuses_lambda_changes_and_duplicate_threshold_pairs(tmp_path):
    for change in ("lambda", "duplicate"):
        study = queue.load_study(CONFIG)
        if change == "lambda":
            study["searches"][0]["lambda_init"] = .01
        else:
            study["searches"][0].update(soft_drop=.00025, hard_drop=.0005)
        p = tmp_path / (change + ".yaml")
        p.write_text(yaml.safe_dump(study))
        with pytest.raises(ValueError):
            queue.load_study(p)


@pytest.mark.parametrize("completed", [False, True])
def test_four_shared_searches_and_test_before_next_recovery(tmp_path, monkeypatch, completed):
    import net_complexity.training.one_shot_pruning as runtime
    study = queue.load_study(CONFIG)
    cells = fake_cells(study, tmp_path / "out", completed)
    monkeypatch.setattr(launcher, "prepare_reference", lambda *a: None)
    monkeypatch.setattr(queue, "preflight", lambda *a: (tmp_path / "out", cells))
    monkeypatch.setattr(queue, "review_source", lambda *a, **k: {"physical_parameters": 123})
    monkeypatch.setattr(queue, "check_completed", lambda *a: {"status": "completed"})
    monkeypatch.setattr(queue, "wait_for_original_searches", lambda: pytest.fail("must not wait for old runs"))
    events = []

    class Reporter:
        def __init__(self, output, ids, device, branches):
            assert len(ids) == 4 and branches == ("inherited", "scratch")

        def callback(self, config):
            return lambda model, branch, root: events.append("test_" + branch["branch"])

        def existing(self, root):
            events.extend(["test_inherited", "test_scratch"])

        def finish(self):
            return {"status": "completed"}

    monkeypatch.setattr(stochastic_pruning_test, "DeploymentTests", Reporter)

    def run(config, output, **kwargs):
        assert list(config.one_shot.branches) == ["inherited", "scratch"]
        if kwargs.get("search_only"):
            assert kwargs["bounded_checkpoints"] and not kwargs["keep_epoch_checkpoints"]
            events.append("search60")
        else:
            for name in config.one_shot.branches:
                events.append(name + "90")
                kwargs["frozen_deployment_callback"](None, {"branch": name}, output)

    monkeypatch.setattr(runtime, "run_one_shot_pruning", run)
    result = launcher.main(["--config", str(CONFIG), "--output", str(tmp_path / "out")])
    expected = (["test_inherited", "test_scratch"] if completed else
                ["search60", "inherited90", "test_inherited", "scratch90", "test_scratch"])
    assert events == expected * 4
    assert result["planned_models"] == len(result["completed_models"]) == 8
    assert result["planned_architectures"] == len(result["completed_architectures"]) == 4
    assert result["new_training_epochs_allocated"] == 960


def test_real_gumbel_search_pair_has_one_architecture_no_random_and_immediate_callbacks(tmp_path, monkeypatch, capsys):
    import net_complexity.training.one_shot_pruning as runtime
    import net_complexity.training.pruning_ablations as forks
    config = synthetic_config(tmp_path / "inputs")
    config.one_shot.branches = ["inherited", "scratch"]
    block = config.model.backbone.resnet_block
    block.train_gate_mode, block.eval_gate_mode = "gumbel_hard", "deterministic_hard"
    block.beta, block.temperature = 1., 1.
    validate_config(config)
    monkeypatch.setattr(forks, "make_matched_random_mask", lambda *a, **k: pytest.fail("E1 built a random-channel fork"))
    source = tmp_path / "search"
    with progress_style(detailed_epochs=False), progress_profile("hard_4pp"):
        search = runtime.run_one_shot_pruning(config, source, search_only=True, bounded_checkpoints=True)
    lines = capsys.readouterr().out.splitlines()
    epochs = [line for line in lines if "Epoch " in line]
    assert len(epochs) == 3 and all("profile=hard_4pp | phase=shared_search" in line for line in epochs)
    assert all("lambda_next=" in line and "lambda_action=" in line for line in epochs)
    assert any("[loaders] pid=" in line and "valid_workers=0" in line for line in lines)
    assert "[profile=hard_4pp selection]" in "\n".join(lines)
    assert not any("epoch 1/3 completed" in line for line in lines)
    # A second tiny search exercises the same seed and model with verbose logging.
    # Compare scientific outputs; file paths and wall-clock measurements vary.
    with progress_style(detailed_epochs=True), progress_profile("hard_4pp"):
        verbose = runtime.run_one_shot_pruning(config, tmp_path / "verbose", search_only=True, bounded_checkpoints=True)
    verbose_epoch_lines = [line for line in capsys.readouterr().out.splitlines() if "Epoch " in line]
    assert len(verbose_epoch_lines) == 3 and all("train_examples=" in line for line in verbose_epoch_lines)
    assert search["stages"]["shared_search"]["epoch_events"] == verbose["stages"]["shared_search"]["epoch_events"]
    assert search["shared_search_ledger"] == verbose["shared_search_ledger"]
    for field in ("mask_hash", "selected_model_state_hash", "selected_epoch"):
        assert search["selection"][field] == verbose["selection"][field]
    compact_payload = torch.load(source / "selected_checkpoint.pt", map_location="cpu", weights_only=True)
    verbose_payload = torch.load(tmp_path / "verbose/selected_checkpoint.pt", map_location="cpu", weights_only=True)
    assert compact_payload["epoch_event"]["controller_after_feedback"] == verbose_payload["epoch_event"]["controller_after_feedback"]
    pins = {str(p.relative_to(source)): queue.digest(p) for p in source.rglob("*") if p.is_file()}
    events = []
    train = runtime.run_training

    def recovery_only(cfg, **kwargs):
        assert cfg.training_arguments.accuracy_guided_stage.kind == "physical_final"
        assert not cfg.training_arguments.adaptive_lambda.enabled
        events.append(cfg.run_history.run_name)
        return train(cfg, **kwargs)

    def test_callback(model, branch, output):
        assert branch["ledger"]["global_training_epoch"] == 5
        assert (output / branch["branch"] / "deployment.pt").is_file()
        assert state_hash(model.state_dict()) == branch["model_state_hash"]
        events.append("test_" + branch["branch"])

    monkeypatch.setattr(runtime, "run_training", recovery_only)
    with progress_profile("hard_4pp"):
        result = runtime.run_one_shot_pruning(config, tmp_path / "recovery", reuse_search_from=source,
            bounded_checkpoints=True, keep_epoch_checkpoints=False, frozen_deployment_callback=test_callback)
    lines = capsys.readouterr().out.splitlines()
    epochs = [line for line in lines if "Epoch " in line]
    assert len(epochs) == 4 and all("profile=hard_4pp | phase=recovery/" in line for line in epochs)
    assert all("lambda_held=" in line and "gate_penalty=off" in line and "lambda_action=hold" in line for line in epochs)
    assert all("optimizer_updates=" in line for line in epochs)
    assert not any("epoch 1/2 completed" in line for line in lines)
    assert events == ["inherited", "test_inherited", "scratch", "test_scratch"]
    assert list(result["branches"]) == ["inherited", "scratch"]
    inherited, scratch = result["branches"].values()
    assert inherited["architecture_hash"] == scratch["architecture_hash"]
    assert inherited["mask_hash"] == scratch["mask_hash"] == search["selection"]["mask_hash"]
    assert inherited["final_cost"] == scratch["final_cost"]
    assert inherited["pre_bn_calibration_state_hash"] != scratch["pre_bn_calibration_state_hash"]
    assert all(r["training_initializer_verified"] and r["optimizer_state_initialization"] == "fresh"
               and r["scheduler_state_initialization"] == "fresh_final_stage_cosine" for r in result["branches"].values())
    assert result["compute_ledger"]["actual_training_epochs_executed"] == 4
    assert result["compute_ledger"]["reused_search_epochs"] == 3
    assert pins == {str(p.relative_to(source)): queue.digest(p) for p in source.rglob("*") if p.is_file()}


def test_frozen_report_expects_exactly_two_branches(tmp_path, monkeypatch, deployment):
    config, model, branch, root = deployment
    config.one_shot.branches = ["inherited", "scratch"]
    reporter = stochastic_pruning_test.DeploymentTests(tmp_path, ["profile"], "cpu", branches=("inherited", "scratch"))
    fake_loader(monkeypatch, reporter, [])
    for name in ("inherited", "scratch"):
        reporter.evaluate(model, {**branch, "branch": name}, root, config)
        assert len(json.loads((reporter.output / "test_summary.json").read_text())["runs"]) == (1 if name == "inherited" else 2)
        assert (reporter.output / "test_comparison.csv").is_file()
    assert len(reporter.finish()["runs"]) == 2
    assert reporter.expected == {"profile__inherited", "profile__scratch"}


@pytest.mark.parametrize("drift", [None, "mask", "initialization", "bn", "partial"])
def test_completed_pair_reuse_checks_both_branches_and_same_architecture(tmp_path, drift):
    study = queue.load_study(CONFIG)
    config = queue.configured(study, study["searches"][0], arguments(None))
    root = tmp_path / "pair"
    root.mkdir()
    OmegaConf.save(config, root / "resolved_config.yaml")
    (root / "selected_checkpoint.pt").write_bytes(b"reader fixture, not a trainable checkpoint")
    review = {"mask_hash": "learned-mask", "selected_epoch": 45, "physical_parameters": 123,
              "files": {"selected_checkpoint.pt": queue.digest(root / "selected_checkpoint.pt")}}
    queue.write_json(root / "selection.json", {"mask_hash": "learned-mask", "selected_epoch": 45})
    state = {"status": "completed", "test_evaluated": False, "branches": {}, "stages": {}}
    for name in ("inherited", "scratch"):
        state["branches"][name] = {
            "status": "completed", "ledger": {"global_training_epoch": 150, "search_epochs_consumed": 60},
            "final_training_epochs_executed": 90, "optimizer_state_initialization": "fresh",
            "scheduler_state_initialization": "fresh_final_stage_cosine", "bn_calibration": {"batches": 200},
            "mask_hash": "learned-mask", "architecture_hash": "same-architecture",
            "final_cost": {"physical_total_parameters": 123, "conv_linear_macs_per_image": 100},
            "initialization": "selected_surviving_state" if name == "inherited" else "pytorch_default_all_trainable_and_bn",
            "pre_bn_calibration_state_hash": name + "-initial-hash",
        }
        state["stages"][name] = {"stage_metadata": {"kind": "physical_final", "held_controller_state": {"lambda": 1}}}
        (root / name).mkdir()
        for file in ("initial_state.pt", "deployment.pt"):
            (root / name / file).touch()
    if drift == "mask":
        state["branches"]["scratch"]["mask_hash"] = "different-mask"
    elif drift == "initialization":
        state["branches"]["scratch"]["initialization"] = "selected_surviving_state"
    elif drift == "bn":
        state["branches"]["scratch"]["bn_calibration"]["batches"] = 0
    elif drift == "partial":
        state["status"] = "running"
    queue.write_json(root / "one_shot_state.json", state)
    for name, branch in state["branches"].items():
        queue.write_json(root / name / "branch_state.json", branch)
    if drift:
        with pytest.raises(ValueError):
            queue.check_completed(root, config, review, ("inherited", "scratch"))
    else:
        assert queue.check_completed(root, config, review, ("inherited", "scratch")) == state["branches"]["inherited"]


def test_known_reference_fallback_prevents_an_unnecessary_new_baseline(tmp_path, monkeypatch):
    study = queue.load_study(CONFIG)
    args = arguments(tmp_path / "out")
    args.reference_archive = tmp_path / "absent.tar.gz"
    monkeypatch.setattr(queue, "ROOT", tmp_path)
    expected = tmp_path / "outputs/baseline/one_shot_dense_reference_seed42"
    monkeypatch.setattr(launcher, "matching_reference", lambda path, manifest: path == expected)
    assert launcher.prepare_reference(study, args) == expected
    assert args.dense_source == expected and not args.output.exists()


@pytest.mark.parametrize("verbose", [False, True])
def test_launcher_compact_logging_is_scoped_and_keeps_epoch_metrics(capsys, monkeypatch, verbose):
    from net_complexity.training.one_shot_progress import epoch_progress
    monkeypatch.setattr(launcher, "prepare_reference", lambda *a: None)
    valid = {"valid_accuracy": .8, "valid_ce_loss": .45}
    ledger = {"global_training_epoch": 1, "optimizer_updates": 3, "consumed_training_examples": 12}

    def execute(study, args):
        with progress_profile(study["searches"][0]["id"]):
            epoch_progress("search", 1, 60, valid, ledger, 1.)
            print("Epoch 1/60 | train_loss=.5 | val_acc=.8 | lambda=.001 | lambda_action=hold")
        return {"status": "fixture_only"}

    monkeypatch.setattr(queue, "execute", execute)
    argv = ["--config", str(CONFIG), "--heartbeat-seconds", "37.5"] + (["--verbose-progress"] if verbose else [])
    launcher.main(argv)
    output = capsys.readouterr().out
    assert "epoch 1/60 completed" not in output
    assert "Epoch 1/60 |" in output and "lambda_action=hold" in output
    assert "heartbeat_seconds=37.5" in output and "device_requested=" in output
    assert "[runtime] torch_cpu_threads=" in output and "dataloader_workers_requested=2" in output
    epoch_progress("search", 1, 60, valid, ledger, 1.)
    assert "epoch 1/60 completed" in capsys.readouterr().out

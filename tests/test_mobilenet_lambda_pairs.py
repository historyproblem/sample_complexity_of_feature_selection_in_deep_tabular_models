"""Verify actual composed controllers and paired reporting, without fitting models."""
import csv
import json
import math
from pathlib import Path
import torch

import pytest

from test_mobilenet_six_runner import FakeTraining, cohort, prepare
from test_prepare_mobilenet_reference import make_archive
import mobilenet_lambda_pairs as pairs
import prepare_uploaded_tinyimagenet as tiny
from net_complexity.training.engine import _build_adaptive_lambda
from net_complexity.training.cyclic_channel_pruning import _build_search_cycle_config


CONFIG = cohort.ROOT / "configs/mobilenet_lambda_steps.json"


def setup_pairs(root):
    archive = root / "baseline.tar.gz"
    digest, _, _ = make_archive(archive)
    out = root / "pairs"
    ref = prepare.import_reference(archive, out / "reference", digest)
    plan = cohort.build_plan(cohort.load_manifest(CONFIG), output=out, device="cpu",
                             reference=json.loads((ref / "reference_provenance.json").read_text()))
    return plan, cohort.compose_configs(plan)


def test_paired_controller_and_warmup(tmp_path):
    plan, configs = setup_pairs(tmp_path)
    assert plan["manifest"]["bands_pp"] == [[2, 4], [4, 8], [6, 10]]
    for spec in plan["manifest"]["searches"]:
        cfg = _build_search_cycle_config(configs["search"][spec["id"]], 0, {}, tmp_path)
        model = torch.nn.Identity()
        model.lambda_coef = cfg.model.lambda_coef
        ctrl = _build_adaptive_lambda(cfg.training_arguments, model,
                                      baseline_accuracy_by_epoch={t: .7 for t in range(1, 10)})
        assert ctrl.lambda_coef == pytest.approx(.0001)
        changes = []
        for epoch, zero in enumerate([.1, .1, .1, .1, .11, .12, .21, .22, .23], 1):
            old = ctrl.lambda_coef
            ctrl.on_epoch_end(epoch=epoch, model=model, apply_lambda=lambda *args: None,
                              valid_metrics={"valid_accuracy": .7 if epoch < 9 else .2,
                                             "valid_average_zero_prob": zero})
            changes.append(ctrl.lambda_coef / old)
        expected = [1.25, 1.5625, 2.44140625, 1.25, 1.5625] if spec["mode"] == "accelerated" else [1.25]*5
        assert changes == pytest.approx([1]*3 + expected + [.8])
    configs["search"]["s04_h08_fixed"].model.lambda_coef = .001
    with pytest.raises(ValueError):
        pairs.verify_pair_configs(plan, configs)


class WithHistory(FakeTraining):
    def __call__(self, cfg, root, **kwargs):
        result = super().__call__(cfg, root, **kwargs)
        boost = cfg.training_arguments.adaptive_lambda.adaptive_log_step_enabled
        if kwargs.get("search_only"):
            path = root / result["run_dir_relative"] / "history.csv"
            with path.open("w") as stream:
                stream.write("epoch,adaptive_lambda_log_step_boost_level,adaptive_lambda_effective_log_step\n")
                for epoch in range(1, 31):
                    k = 2 if boost and epoch == 6 else 0
                    stream.write(f"{epoch},{k},{math.log(1.25)*2**k}\n")
        elif boost:
            result["final_result"]["test_metrics"]["test_accuracy"] = .71
        return result


def test_pairs_reporting_and_reuse(tmp_path):
    plan, configs = setup_pairs(tmp_path)
    plan["manifest"]["test_baseline"] = dict(test_accuracy=.716, parameters=2480072)
    trainer = WithHistory()
    out = Path(plan["output"])
    result = cohort.execute_plan(plan, configs, trainer=trainer)
    assert [kind for kind, _ in trainer.calls] == ["search", "recovery"] * 6
    assert result["completed_stage_epochs"] == 270
    with (out / "pairs.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 3
    assert all(r["baseline_test_pct"] == "71.6" and r["fixed_minus_baseline_pp"] == "-1.6"
               and r["accelerated_minus_baseline_pp"] == "-0.6" for r in rows)
    assert result["models"][0]["params_saved_pct"] == pytest.approx(100 * (1 - 1200000 / 2480072))
    assert all(r["accelerated_minus_fixed_test_pp"] == "1.0" and r["boosted_epochs"] == "1" for r in rows)
    cohort.execute_plan(plan, configs, trainer=WithHistory(fail_at=1))
    path = out / "searches/s02_h04_fixed/cycle_0/run/history.csv"
    path.write_text("invalid")
    with pytest.raises(ValueError, match="artifact changed"):
        cohort.execute_plan(plan, configs, trainer=WithHistory(fail_at=1))


def test_partial_pair_has_no_delta(tmp_path):
    plan, configs = setup_pairs(tmp_path)
    with pytest.raises(RuntimeError, match="Injected failure"):
        cohort.execute_plan(plan, configs, trainer=WithHistory(fail_at=3))
    with (Path(plan["output"]) / "pairs.csv").open() as stream:
        first = next(csv.DictReader(stream))
    assert first["fixed_status"] == "completed" and not first["accelerated_minus_fixed_test_pp"]


def test_part_names_and_corruption(tmp_path):
    for a in "abcd":
        for b in "ab":
            (tmp_path / f"tiny-imagenet-200.zip.part-{a}.sub-{b}").write_text(a+b)
    with pytest.raises(ValueError, match="SHA256"):
        tiny.prepare(tmp_path)
    assert not (tmp_path / "tiny-imagenet-200.zip").exists()
    assert len(tiny.find_parts(tmp_path)) == 8


def test_real_history_has_step_levels_and_frozen_pair_scores(tmp_path):
    """Run a tiny CPU fixture through the real staged search and recovery."""
    from test_mobilenet_weight_handoff import _config, SyntheticLoaders
    plan, configs = setup_pairs(tmp_path)
    for field in ("runs", "searches"):
        plan["manifest"][field] = plan["manifest"][field][:2]
    plan["manifest"]["bands_pp"] = [[2, 4]]
    for kind in configs:
        tiny_configs = {}
        for spec in plan["manifest"]["searches"]:
            name = spec["id"]
            src = configs[kind][name]
            cfg = _config()
            cfg.training_arguments.adaptive_lambda = src.training_arguments.adaptive_lambda
            cfg.training_arguments.num_epochs = cfg.scheduler.T_max = 30
            cfg.model.lambda_coef = src.model.lambda_coef
            cfg.cyclic_channel_pruning = src.cyclic_channel_pruning
            tiny_configs[name] = cfg
        configs[kind] = tiny_configs
    SyntheticLoaders.test_reads = 0
    result = cohort.execute_plan(plan, configs)
    assert result["completed_stage_epochs"] == 90 and SyntheticLoaders.test_reads == 2
    assert result["models"][0]["max_boost_level"] == 0
    assert all(r["status"] == "completed" for r in result["models"])


def test_directory_input_keeps_validation_and_test_separate(tmp_path, monkeypatch):
    archive = tmp_path / "baseline.tar.gz"
    digest, _, _ = make_archive(archive)
    src = prepare.import_reference(archive, tmp_path / "source", digest)
    target = tmp_path / "run/reference"
    monkeypatch.setattr(prepare, "EXPECTED_ARCHIVE_SHA256", digest)
    monkeypatch.setattr(pairs, "HISTORY_SHA256", prepare.sha256_file(src / "history.csv"))
    (src / "baseline (2).csv").write_text("Run,test_accuracy\nresnet_baseline_cifar10,0.93928\n")
    with pytest.raises(FileNotFoundError):
        pairs.import_pair_inputs(src, target)
    (src / pairs.TEST_FILE).write_bytes((src / "baseline (2).csv").read_bytes())
    with pytest.raises(ValueError, match="MobileNetV2"):
        pairs.import_pair_inputs(src, target)
    (src / pairs.TEST_FILE).write_text(
        "Run,Run ID,model.trainable_parameters,test_accuracy,training_epochs\n"
        "baseline_pretrained_mobilenetv2_tinyimagenet200_45_epochs,0,2480072,0.716,45\n")
    baseline = pairs.import_pair_inputs(src, target)
    assert baseline["test_accuracy"] == .716
    assert (target / "history.csv").read_bytes() == (src / "history.csv").read_bytes()
    assert not (target / "baseline (2).csv").exists()
    assert pairs.import_pair_inputs(src, target) == baseline
    (target / "history.csv").write_text("epoch,valid_accuracy\n1,0.716\n")
    with pytest.raises(ValueError, match="incomplete or different"):
        pairs.import_pair_inputs(src, target)

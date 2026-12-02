"""Frozen validation provenance and timing/report boundaries of the benchmark CLI."""
from copy import deepcopy
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.utils.data import TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import benchmark_resnet_deployment as bench


class FrozenClassifier(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bn = torch.nn.BatchNorm2d(3)
        self.fc = torch.nn.Linear(3, 10)

    def forward(self, x):
        assert torch.is_inference_mode_enabled() and not self.training and not self.bn.training
        return self.fc(self.bn(x).mean((2, 3)))


def test_paired_cpu_runs_cover_both_timing_paths_and_frozen_quality(tmp_path, monkeypatch):
    model = FrozenClassifier().eval().requires_grad_(False)
    template = deepcopy(model)
    before = bench.state_hash(model.state_dict())
    dataset = TensorDataset(torch.arange(18 * 3 * 4 * 4).view(18, 3, 4, 4).float() / 1000, torch.arange(18) % 10)
    record = {"checkpoint_sha256": "test-fixture", "split_indices_hash": "test-split",
              "saved_validation": {"example_count": len(dataset)}}
    monkeypatch.setattr(bench, "load_deployment", lambda _: (deepcopy(template), None, record))
    monkeypatch.setattr(bench, "validation_data", lambda *a: (dataset, {"split": "validation"}))
    argv = ["--checkpoint", "unused", "--output", str(tmp_path / "base"), "--device", "cpu",
            "--batch-sizes", "1", "4", "--repeats", "3", "--warmup", "1", "--steps", "3",
            "--workers", "0", "--quality-samples", "11", "--threads", "1"]
    original_threads = torch.get_num_threads()
    try:
        report = bench.run(bench.parse_args(argv))
        with pytest.raises(ValueError, match="fresh"):
            bench.run(bench.parse_args(argv))
        path = tmp_path / "base" / "benchmark.json"
        assert json.loads(path.read_text()) == report
        argv[3] = str(tmp_path / "candidate")
        result = bench.run(bench.parse_args([*argv, "--baseline", str(path), "--channels-last"]))
        assert result["frozen_backbone_state_sha256"] == report["frozen_backbone_state_sha256"] == before
        assert result["baseline_report_sha256"] == bench.file_hash(path)
        assert "Rate speedup" in (tmp_path / "candidate" / "results.md").read_text()
        for row in result["results"]:
            assert row["quality"]["examples"] == 11
            assert row["quality"]["top1_disagreements"] == 0
            assert row["quality"]["max_abs_logit_error"] < 1e-5
            assert len(row["forward"]["latency_ms"]) == 9
            assert len(row["end_to_end"]["latency_ms"]) == 6
            assert len(row["end_to_end"]["first_batch_ms"]) == 3
            assert len(row["end_to_end"]["including_startup_images_per_s"]) == 3
            for key in ("end_to_end", "forward"):
                assert row[key]["latency_speedup"] > 0 and row[key]["rate_speedup"] > 0
                assert row[key]["memory"] is None and len(row[key]["images_per_s"]) == 3
        unrelated = deepcopy(result)
        unrelated["deployment"]["checkpoint_sha256"] = "different"
        with pytest.raises(ValueError, match="checkpoint"):
            bench.baseline_rows(path, unrelated)
    finally:
        torch.set_num_threads(original_threads)


def test_split_identity_matches_training_and_never_opens_test(tmp_path, monkeypatch):
    called = []

    class TrainOnly:
        data = np.arange(50000, dtype=np.int64)
        targets = data % 10

        def __init__(self, *, root, train, transform, download):
            called.append((train, download))

        def __len__(self):
            return 50000

    assert bench.CIFAR10Train.test_list == []
    monkeypatch.setattr(bench, "CIFAR10Train", TrainOnly)
    config = SimpleNamespace(seed=42, train_val_ratio=[0.9, 0.1])
    # The published immutable E1 dense-reference split.
    expected = "0e014034dd7ffb459c07bf57c1b0a8945f9b33208f3ca6c4adb91106b0b5aaf0"
    subset, info = bench.validation_data(tmp_path, config, expected)
    assert len(subset) == info["count"] == 5000 and info["split_indices_hash"] == expected
    assert called == [(True, False)]
    config.seed = 43
    with pytest.raises(ValueError, match="split|indices"):
        bench.validation_data(tmp_path, config, expected)


def test_precision_change_reports_decision_and_logit_drift():
    ref = torch.tensor([[2., 1.], [1., 2.]])
    variation = torch.tensor([[2., 1.], [3., 1.]])
    metrics = bench.compare_quality(ref, variation, torch.tensor([0, 1]))
    assert metrics["delta_accuracy_pp"] == -50 and metrics["top1_disagreements"] == 1
    assert metrics["max_abs_logit_error"] == 2 and metrics["mean_abs_logit_error"] == 0.75

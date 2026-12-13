from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from scripts import resnet50_sd150 as sd
from net_complexity.models.stochastic_depth import HuangStochasticDepthBottleneck


def test_protocol_and_expected_sizes():
    assert sd.EPOCHS == 150
    assert sd.TEST_SEEDS == (42, 43, 44, 45, 46)
    assert list(sd.EXPECTED) == [0.9, 0.8, 0.7, 0.5, 0.3]
    for p in sd.EXPECTED:
        net = sd.build(p)
        assert tuple(net.stochastic_depth_survival_probabilities) == pytest.approx(
            [1 - i * (1 - p) / 16 for i in range(1, 17)]
        )


def test_resnet_projection_is_always_counted_and_bn_is_frozen():
    net = sd.build(0.5)
    modules = sd.get_stochastic_depth_blocks(net)
    for block in modules.values():
        block.survival_probability = 0.0
    projection = []
    skipped = []
    first = modules["layer1.0"]
    first.i_downsample.register_forward_hook(lambda *args: projection.append(True))
    first.conv1.register_forward_hook(lambda *args: skipped.append(True))
    batch = [(torch.randn(3, 3, 32, 32), torch.zeros(3, dtype=torch.long))]
    actual = sd.evaluate_stochastic_depth(net, batch, mode="stochastic")
    assert len(projection) == len(skipped) + 1  # FLOPs profiling also runs the full graph
    assert actual["mean_active_blocks"] == 0
    assert actual["mean_active_parameters"] == actual["expected_active_parameters"]
    assert actual["mean_active_parameters"] > sum(p.numel() for p in net.fc.parameters())
    assert actual["mean_forward_flops_per_image"] < actual["full_forward_flops_per_image"]
    assert actual["parameters_and_bn_unchanged"]
    assert all(b.eval_mode == "expected" for b in modules.values())
    assert net.training


def test_sampled_branch_is_unscaled_and_shared_within_batch():
    b = HuangStochasticDepthBottleneck(4, 1, survival_probability=0.5).eval()
    x = torch.ones(5, 4, 4, 4)
    b._residual_branch = lambda z: z
    torch.testing.assert_close(b(x), 1.5 * x)
    b.eval_mode = "stochastic"
    torch.manual_seed(42)
    masks = set()
    for _ in range(20):
        y = b(x)
        masks.add(b.last_residual_branch_active)
        torch.testing.assert_close(y, x * (1 + b.last_residual_branch_active))
    assert masks == {True, False}


def test_validation_weights_images():
    dl = DataLoader(TensorDataset(torch.ones(9, 2), torch.tensor([0] * 8 + [1])), 4)
    assert sd.validate(nn.Identity(), dl, torch.device("cpu")) == 8 / 9


def test_resume_preserves_epoch_order_and_selection(tmp_path, monkeypatch):
    monkeypatch.setattr(sd, "EPOCHS", 3)
    cpu = torch.device("cpu")
    train = TensorDataset(torch.arange(18.).view(9, 2) / 18, torch.arange(9) % 2)
    dl = SimpleNamespace(train_dataloader=DataLoader(train, 4, shuffle=True),
                         valid_dataloader=DataLoader(train, 4))
    direct, interrupted = tmp_path / "direct", tmp_path / "interrupted"
    direct.mkdir()
    interrupted.mkdir()
    torch.manual_seed(5)
    first = sd.fit(nn.Linear(2, 2), dl, cpu, direct, 0.8)
    original = sd.save

    def stop_after_epoch(path, obj):
        original(path, obj)
        if path.name == "last.pt":
            raise InterruptedError

    torch.manual_seed(5)
    monkeypatch.setattr(sd, "save", stop_after_epoch)
    with pytest.raises(InterruptedError):
        sd.fit(nn.Linear(2, 2), dl, cpu, interrupted, 0.8)
    monkeypatch.setattr(sd, "save", original)
    resumed = sd.fit(nn.Linear(2, 2), dl, cpu, interrupted, 0.8)
    assert first == resumed
    assert (direct / "history.csv").read_bytes() == (interrupted / "history.csv").read_bytes()
    assert sd.fit(nn.Linear(2, 2), dl, cpu, interrupted, 0.8) == first


def test_five_frozen_passes_include_last_16_and_reuse_results(tmp_path, monkeypatch):
    net = nn.Sequential(
        HuangStochasticDepthBottleneck(4, 1, survival_probability=0.5),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4, 2),
    ).eval()
    with torch.no_grad():
        net[-1].weight.zero_()
        net[-1].bias.copy_(torch.tensor([1.0, 0.0]))
    params = sum(p.numel() for p in net.parameters())
    active = params - 0.5 * sd.residual_parameter_count(net[0])
    monkeypatch.setattr(sd, "EXPECTED", {0.5: active})
    labels = torch.zeros(10000, dtype=torch.long)
    labels[-16:] = 1
    loader = DataLoader(TensorDataset(torch.zeros(10000, 4, 2, 2), labels), 128)
    winner = {"epoch": 5, "val_accuracy": 0.90}
    report = sd.sampled_test(net, loader, torch.device("cpu"), 0.5, winner, tmp_path)
    assert report["repeats"] == 5
    assert report["test_accuracy_pct"] == pytest.approx(99.84)
    assert report["test_sd_pp"] == 0
    assert len(list(tmp_path.glob("test_seed*.json"))) == 5
    assert len((tmp_path / "per_repeat.csv").read_text().splitlines()) == 6
    assert sd.sampled_test(net, None, torch.device("cpu"), 0.5, winner, tmp_path) == report
    with torch.no_grad():
        net[-1].bias.zero_()
    with pytest.raises(ValueError, match="Invalid test result"):
        sd.sampled_test(net, None, torch.device("cpu"), 0.5, winner, tmp_path)

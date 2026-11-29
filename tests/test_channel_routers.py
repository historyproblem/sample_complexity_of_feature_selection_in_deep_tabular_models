from functools import partial

import pytest
import torch

from net_complexity.models.channel_routers import RoutedChannelGate, RoutedResNet, RouterUsage
from net_complexity.models.channel_pruning import apply_channel_mask, transfer_gated_weights_to_structural
from net_complexity.models.feature_selection import MaskedGumbelBottleneckLayer
from net_complexity.models.pruned_bottleneck import PrunedResNet
from net_complexity.models.pruning_budget import select_learned_closed


def small_model(scope):
    block = partial(MaskedGumbelBottleneckLayer, gate_internal_width=True, gate_output=False,
                    train_gate_mode="gumbel_hard", eval_gate_mode="deterministic_hard")
    return RoutedResNet(block, [1, 1, 1, 1], 2, base_width=2, stem_kernel_size=3,
                        stem_stride=1, stem_padding=1, use_maxpool=False, scope=scope, hidden=3)


@pytest.mark.parametrize(("scope", "trunks"), [("mask", 8), ("block", 4), ("model", 1)])
def test_router_placement_and_gradient(scope, trunks):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(12)
        model = small_model(scope)
        gates = [g for g in model.modules() if isinstance(g, RoutedChannelGate)]
        assert len(model.router_trunks) == trunks and len(gates) == 8
        x = torch.randn(3, 3, 8, 8)
        logits = model(x)
        p = gates[0].batch_probabilities
        assert p.shape == (3, 2) and not torch.equal(p[0], p[1])
        logits.square().mean().backward()
        assert all(g.head.weight.grad is not None for g in gates)
        assert any(trunk[0].weight.grad.abs().sum() > 0 for trunk in model.router_trunks)


def test_frequency_is_sample_weighted_and_differs_from_thresholding_the_mean():
    model = small_model("block").eval()
    usage = RouterUsage(model)
    # Channel 0 opens for 2/3 despite mean p=.34. Channel 1 opens for 1/3
    # despite mean p=.66. The export must follow the hard opening frequency.
    for batch in (torch.tensor([[.51, .49], [.51, .49]]), torch.tensor([[.001, .999]])):
        for gate in usage.gates:
            gate.batch_probabilities = batch.repeat(1, gate.initial_channels // 2)
        usage.observe(len(batch))
    usage.save_validation(31)
    mask, report = select_learned_closed(model, {}, min_keep_ratio=.08)
    gate = model.layer1[0].mid1_gumbel_layer
    assert mask["layer1.0.mid1_gumbel_layer"] == [1]
    torch.testing.assert_close(gate.validation_open_rate, torch.tensor([2/3, 1/3]))
    torch.testing.assert_close(gate.validation_mean_probability, torch.tensor([1.021/3, 1.979/3]))
    assert (report["calibration_examples"], report["calibration_batches"]) == (3, 2)

    spec = {}
    for name, removed in mask.items():
        block_name, position = name.rsplit(".", 1)
        spec.setdefault(block_name, {})[position.split("_")[0]] = removed
    compact = PrunedResNet(spec, [1, 1, 1, 1], 2, base_width=2, stem_kernel_size=3,
                           stem_stride=1, stem_padding=1, use_maxpool=False).eval()
    transfer_gated_weights_to_structural(model, compact)
    assert sum(p.numel() for p in compact.parameters()) == report["params_after"]
    apply_channel_mask(model, mask)
    for gate in usage.gates:
        gate.set_bypass(True)
    with torch.no_grad():
        x = torch.randn(2, 3, 8, 8)
        torch.testing.assert_close(model(x), compact(x))

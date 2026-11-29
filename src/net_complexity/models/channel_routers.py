"""Image-conditioned internal channel masks for one-shot Bottleneck pruning."""
from __future__ import annotations

from functools import partial

import torch
from torch import nn
from torch.nn import functional as F

from .feature_selection import MaskedGumbelLayer
from .resnet import ResNet


class RoutedChannelGate(MaskedGumbelLayer):
    """The inherited off/on logits are the per-channel biases of this head."""

    def __init__(self, input_dim, *, hidden, min_open_frequency, **kwargs):
        super().__init__(input_dim, **kwargs)
        self.min_open_frequency = min_open_frequency
        self.head = nn.Linear(hidden, 2 * input_dim, bias=False)
        nn.init.normal_(self.head.weight, std=0.001)
        self.register_buffer("validation_open_rate", torch.zeros(input_dim))
        self.register_buffer("validation_mean_probability", torch.zeros(input_dim))
        self.batch_probabilities = None
        self._loss_terms = None

    def forward(self, x, context):
        mask_shape = (x.size(0), -1, 1, 1)
        if self._bypass:
            self.batch_probabilities = None
            self._loss_terms = None
            return x * self.channel_mask.view(1, -1, 1, 1)
        logits = self.head(context).reshape(x.size(0), -1, 2) + self.logits
        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()
        p = probs[..., 1]
        self.batch_probabilities = p.detach()
        denom = (self.initial_channels_count if self.regularization_normalization == "initial_channels"
                 else self.channel_mask.sum()).clamp_min(1) * x.size(0)
        mean_open = (p * self.channel_mask).sum() / denom
        neg_entropy = ((probs * log_probs).sum(-1) * self.channel_mask).sum() / denom
        self._loss_terms = mean_open, neg_entropy
        if self.training:
            sampled = self._sample_gumbel_softmax(logits)
            gate = self._straight_through_hard_sample(sampled)[..., 1]
        else:
            gate = self._hard_decision_from_probs(p)
        return x * (gate * self.channel_mask).view(mask_shape)

    def posterior_regularization_terms(self):
        if self._loss_terms is None:
            zero = self.logits.new_zeros(())
            return zero, zero
        return self._loss_terms

    def regularization_loss(self):
        if self._loss_terms is not None or self._bypass:
            return self.posterior_regularization_terms()[0]
        # Epoch-end telemetry uses the whole calibration split after the last batch.
        denominator = (self.initial_channels_count if self.regularization_normalization == "initial_channels"
                       else self.channel_mask.sum()).clamp_min(1)
        return (self.validation_mean_probability * self.channel_mask).sum() / denominator

    def get_raw_selection_probs(self):
        if self.batch_probabilities is not None:
            return self.batch_probabilities.mean(0)
        return self.validation_mean_probability

    def get_effective_selection_probs(self):
        if self._bypass:
            return torch.ones_like(self.channel_mask)
        return self.get_raw_selection_probs()

    def get_selection_probs(self):
        return self.get_effective_selection_probs() * self.channel_mask

    def get_hard_gate_decisions(self, *, raw=False, apply_permanent_mask=True):
        if not self._bypass or raw:
            raise ValueError("Routed hard masks depend on the image; use validation_open_rate for export")
        return super().get_hard_gate_decisions(apply_permanent_mask=apply_permanent_mask)


class RouterTrunk(nn.Sequential):
    def __init__(self, input_width, hidden):
        super().__init__(nn.Linear(input_width, hidden), nn.BatchNorm1d(hidden), nn.ReLU())


class RoutedResNet(ResNet):
    def __init__(self, block, *args, scope, hidden=16, calibration_batches=None,
                 min_open_frequency=0.5, **kwargs):
        if scope not in ("mask", "block", "model") or type(hidden) is not int or hidden <= 0:
            raise ValueError("Expected router scope mask/block/model and a positive hidden width")
        if calibration_batches is not None and (type(calibration_batches) is not int or calibration_batches < 1):
            raise ValueError("calibration_batches must be null (all) or a positive integer")
        if not 0 <= min_open_frequency <= 1:
            raise ValueError("min_open_frequency must be between zero and one")
        gate_factory = partial(RoutedChannelGate, hidden=hidden, min_open_frequency=min_open_frequency)
        super().__init__(partial(block, internal_gate_factory=gate_factory), *args, **kwargs)
        self.router_scope = scope
        self.calibration_batches = calibration_batches
        self.router_trunks = nn.ModuleList()
        self.register_buffer("calibration_epoch", torch.zeros((), dtype=torch.long))
        self.register_buffer("calibration_examples", torch.zeros((), dtype=torch.long))
        self.register_buffer("calibration_batch_count", torch.zeros((), dtype=torch.long))
        if scope == "model":
            self.router_trunks.append(RouterTrunk(self.conv1.out_channels, hidden))
        trunks_per_block = {"mask": 2, "block": 1, "model": 0}[scope]
        for stage in self.stages():
            for unit in stage:
                if not unit.gate_internal_width or unit.gate_output:
                    raise ValueError("Channel routers require the two internal bottleneck masks only")
                for gate in (unit.mid1_gumbel_layer, unit.mid2_gumbel_layer):
                    if gate.train_gate_mode != "gumbel_hard" or gate.eval_gate_mode != "deterministic_hard":
                        raise ValueError("Channel routers require stochastic hard ST training and hard deterministic eval")
                for _ in range(trunks_per_block):
                    self.router_trunks.append(RouterTrunk(unit.conv1.in_channels, hidden))

    def stages(self):
        return (self.layer1, self.layer2, self.layer3, self.layer4)

    def forward_stages(self, x):
        trunks = iter(self.router_trunks)
        if self.router_scope == "model":
            context = next(trunks)(x.mean(dim=(-2, -1)))
        for stage in self.stages():
            for block in stage:
                if self.router_scope == "model":
                    first = second = context
                else:
                    pooled = x.mean(dim=(-2, -1))
                    first = next(trunks)(pooled)
                    second = next(trunks)(pooled) if self.router_scope == "mask" else first
                x = block(x, first, second)
        return x


class RouterUsage:
    """Stream sample-weighted conditional probabilities and hard gate usage."""

    def __init__(self, backbone):
        self.backbone = backbone
        self.gates = [m for m in backbone.modules() if isinstance(m, RoutedChannelGate)]
        self.prob_sums = [torch.zeros_like(g.channel_mask) for g in self.gates]
        self.open_counts = [torch.zeros_like(g.channel_mask) for g in self.gates]
        self.examples = 0
        self.batches = 0

    @torch.no_grad()
    def observe(self, batch_size):
        for gate, prob_sum, open_count in zip(self.gates, self.prob_sums, self.open_counts):
            p = gate.batch_probabilities
            if p is None or p.shape != (batch_size, gate.logits.shape[0]):
                raise ValueError("Missing per-image router probabilities for this batch")
            prob_sum.add_(p.sum(dim=0, dtype=prob_sum.dtype))
            open_count.add_((p > gate.gate_threshold).sum(dim=0))
        self.examples += batch_size
        self.batches += 1

    @torch.no_grad()
    def save_validation(self, epoch):
        if not self.examples:
            raise ValueError("Cannot select a routed mask from an empty validation split")
        for gate, prob_sum, open_count in zip(self.gates, self.prob_sums, self.open_counts):
            gate.validation_mean_probability.copy_(prob_sum / self.examples)
            gate.validation_open_rate.copy_(open_count / self.examples)
            gate.batch_probabilities = None
            gate._loss_terms = None
        self.backbone.calibration_epoch.fill_(epoch)
        self.backbone.calibration_examples.fill_(self.examples)
        self.backbone.calibration_batch_count.fill_(self.batches)

    def active_fraction(self):
        return sum(float(count.sum()) for count in self.open_counts) / (
            self.examples * sum(count.numel() for count in self.open_counts)
        )

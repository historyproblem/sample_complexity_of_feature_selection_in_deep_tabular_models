"""Real tiny CPU search/recovery staging used by the six-result runner."""
from copy import deepcopy

import pytest

from net_complexity.training import cyclic_channel_pruning as cyclic
from test_mobilenet_weight_handoff import _config, SyntheticLoaders


def test_one_real_search_feeds_both_bn_recoveries_without_refitting(tmp_path):
    cfg = _config()
    cfg.cyclic_channel_pruning.weight_handoff.checkpoint_name = "last.pt"
    SyntheticLoaders.constructions = []
    SyntheticLoaders.test_reads = 0
    root = tmp_path / "search"
    search = cyclic.run_cyclic_channel_pruning_training(cfg, root, search_only=True)
    assert search["status"] == "completed"
    assert search["selection"]["epoch"] == 2
    assert SyntheticLoaders.constructions == [False]
    assert SyntheticLoaders.test_reads == 0
    plain = cyclic.run_cyclic_channel_pruning_training(cfg, tmp_path / "plain", reuse_search_from=root)
    calibrated_cfg = deepcopy(cfg)
    calibrated_cfg.cyclic_channel_pruning.recovery_batchnorm_recalibration.enabled = True
    calibrated = cyclic.run_cyclic_channel_pruning_training(calibrated_cfg, tmp_path / "bn", reuse_search_from=root)
    for result in (plain, calibrated):
        assert result["search_selections"][0]["checkpoint_sha256"] == search["selection"]["checkpoint_sha256"]
        assert result["final_disabled_channels"] == search["selection"]["pruning_mask"]
        assert result["final_result"]["model_parameters"]["total"] == search["physical_parameters"]
        assert result["training_cost"]["num_epochs_executed"] == 3
        assert result["training_cost"]["actual_epochs_executed_this_call"] == 1
    assert SyntheticLoaders.constructions == [False, True, True]
    assert SyntheticLoaders.test_reads == 2


@pytest.mark.parametrize("field,value", [
    ("model.lambda_coef", 0.002),
    ("cyclic_channel_pruning.g_prob_threshold", 0.8),
    ("training_arguments.adaptive_lambda.warmup_epochs", 1),
    ("seed", 43),
])
def test_changed_search_settings_fail_without_automatic_fit(tmp_path, monkeypatch, field, value):
    from omegaconf import OmegaConf

    cfg = _config()
    root = tmp_path / "search"
    cyclic.run_cyclic_channel_pruning_training(cfg, root, search_only=True)
    changed = deepcopy(cfg)
    OmegaConf.update(changed, field, value)
    monkeypatch.setattr(cyclic, "run_training", lambda *args, **kwargs: pytest.fail("Unexpected fit"))
    with pytest.raises(ValueError, match="configuration changed"):
        cyclic.run_cyclic_channel_pruning_training(changed, tmp_path / "recovery", reuse_search_from=root)


def test_partial_search_is_not_restarted(tmp_path, monkeypatch):
    cfg = _config()
    (tmp_path / "cycle_0").mkdir()
    monkeypatch.setattr(cyclic, "run_training", lambda *args, **kwargs: pytest.fail("Unexpected fit"))
    with pytest.raises(FileExistsError, match="partial fit"):
        cyclic.run_cyclic_channel_pruning_training(cfg, tmp_path, search_only=True)


def test_changed_checkpoint_is_not_reused(tmp_path, monkeypatch):
    cfg = _config()
    root = tmp_path / "search"
    record = cyclic.run_cyclic_channel_pruning_training(cfg, root, search_only=True)
    from pathlib import Path
    checkpoint = Path(record["selection"]["checkpoint"])
    checkpoint.write_bytes(checkpoint.read_bytes() + b"changed")
    monkeypatch.setattr(cyclic, "run_training", lambda *args, **kwargs: pytest.fail("Unexpected fit"))
    with pytest.raises(ValueError, match="checkpoint bytes changed"):
        cyclic.run_cyclic_channel_pruning_training(cfg, tmp_path / "recovery", reuse_search_from=root)

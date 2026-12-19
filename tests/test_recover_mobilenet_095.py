"""Small CPU exercises of three independent recoveries and restart protection."""
import csv
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import recover_mobilenet_095 as job
from test_mobilenet_weight_handoff import _config, SyntheticLoaders


def test_recoveries_share_one_source_without_training_it(monkeypatch, tmp_path):
    torch.set_num_threads(1)
    cfg = _config()
    cfg.cyclic_channel_pruning.final_epochs = 15
    cfg.cyclic_channel_pruning.threshold_max_param_fraction = None
    model = job.cp.hydra_instantiate(cfg.model)
    snapshot = {k: v.clone() for k, v in model.state_dict().items()}
    reference = tmp_path / "last.pt"
    selection = dict(checkpoint=str(reference), checkpoint_sha256="fixture", epoch=30)
    def initialize(compact):
        job.cp._search_to_structural_initializer(cfg, reference, source_model=model)(compact)
    fixture = {}
    masks = {}
    for cap in (10, 20, 30):
        mask = {"backbone.features.2.mid_gumbel_layer": list(range(cap // 10))}
        count = job.cp.count_physical_channel_parameters(cfg, mask)
        fixture[cap] = (cap // 10, count, job.digest(mask))
        masks[cap] = mask
    monkeypatch.setattr(job, "EXPECTED", fixture)
    prepared = cfg, selection, initialize, masks
    SyntheticLoaders.test_reads = 0
    SyntheticLoaders.constructions = []
    job.run(tmp_path, prepared, inspect=True)
    assert not SyntheticLoaders.constructions
    job.run(tmp_path, prepared)
    job.run(tmp_path, prepared)
    assert SyntheticLoaders.test_reads == 3 and SyntheticLoaders.constructions == [True]*3
    assert all(torch.equal(value, snapshot[key]) for key, value in model.state_dict().items())
    with (tmp_path / "comparison.csv").open() as fp:
        rows = list(csv.DictReader(fp))
    assert [int(r["cap_pct"]) for r in rows] == [10, 20, 30]
    assert all(r["status"] == "completed" for r in rows)
    for cap in fixture:
        history, = (tmp_path / f"cap{cap}/final").glob("*/history.csv")
        with history.open() as fp:
            epochs = list(csv.DictReader(fp))
        assert len(epochs) == 15 and all(float(x["lambda_used"]) == 0 for x in epochs)


def test_wrong_or_missing_source_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="Missing"):
        job.read_source(tmp_path)
    f = tmp_path / "last.pt"
    f.write_bytes(b"not the requested weights")
    with pytest.raises(ValueError, match="Changed"):
        job.checked(f, job.CHECKPOINT_SHA)


def test_partial_stage_refuses_refit(tmp_path):
    (tmp_path / "cap30").mkdir()
    with pytest.raises(ValueError, match="Incomplete"):
        job.run(tmp_path, (None, None, None, {}))

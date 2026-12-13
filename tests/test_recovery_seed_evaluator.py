"""Frozen recovery seed overrides must survive artifact reuse; tiny CPU fixtures."""
from copy import deepcopy
import hashlib
from pathlib import Path
import sys

import pytest
from omegaconf import OmegaConf
import torch
from torch.utils.data import DataLoader,TensorDataset
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import evaluate_one_shot_pruning_test as evaluation
from stochastic_pruning_test import DeploymentTests
from net_complexity.training.one_shot_pruning_config import compose_config,resolved_branch_plan
from net_complexity.training.pruning_measurement import state_hash,write_json
from test_one_shot_pruning_evaluator import pair,FrozenProbe


def recorded_provenance(config,seed):
    plan=resolved_branch_plan(config);plan[0]["training_seed"]=seed
    return {"recovery_training_seed":seed,"effective_branch_plan":plan,"reused_search_from":"original/search"}


@pytest.mark.parametrize("seed",[42,43,44,45])
def test_valid_effective_plan_preserves_only_the_recovery_seed(seed):
    cfg=compose_config("experiment/pruning_v3/stochastic_st_inherited")
    before=OmegaConf.to_container(cfg,resolve=True)
    plan=evaluation.artifact_branch_plan(cfg,recorded_provenance(cfg,seed))
    expected=resolved_branch_plan(cfg);expected[0]["training_seed"]=seed
    assert plan==expected and OmegaConf.to_container(cfg,resolve=True)==before
    assert cfg.seed==cfg.dataloaders.seed==42


@pytest.mark.parametrize("mutation",["missing_plan","wrong_plan_seed","method","optimizer","missing_source","negative_seed","bool_seed"])
def test_override_provenance_cannot_weaken_other_policy_checks(mutation):
    cfg=compose_config("experiment/pruning_v3/stochastic_st_inherited")
    provenance=recorded_provenance(cfg,43)
    if mutation=="missing_plan":provenance.pop("effective_branch_plan")
    elif mutation=="wrong_plan_seed":provenance["effective_branch_plan"][0]["training_seed"]=44
    elif mutation=="method":provenance["effective_branch_plan"][0]["method"]="scratch"
    elif mutation=="optimizer":provenance["effective_branch_plan"][0]["optimizer_state"]="mapped"
    elif mutation=="missing_source":provenance.pop("reused_search_from")
    elif mutation=="negative_seed":provenance["recovery_training_seed"]=-1
    else:provenance["recovery_training_seed"]=True
    with pytest.raises(ValueError):evaluation.artifact_branch_plan(cfg,provenance)


def make_override_pair(pair,monkeypatch,seed):
    config=compose_config("experiment/pruning_v3/stochastic_st_inherited")
    OmegaConf.save(config,pair/"resolved_config.yaml",resolve=True)
    selection=evaluation.read_json(pair/"selection.json")
    state=evaluation.read_json(pair/"inherited/branch_state.json")
    checkpoint=torch.load(pair/"inherited/deployment.pt",weights_only=True)
    initial=FrozenProbe();initial_weights=initial.state_dict();initial_hash=state_hash(initial_weights)
    plan=resolved_branch_plan(config);spec=deepcopy(plan[0]);spec["training_seed"]=seed
    for artifact in (state,checkpoint):
        artifact.update(protocol=str(config.one_shot.protocol),method=spec["method"],repeat=spec["repeat"],training_seed=seed,
            optimizer_state_initialization=spec["optimizer_state"],scheduler_state_initialization=spec["scheduler_state"],
            pre_bn_calibration_state_hash="pre_bn",initialization_state_hash=initial_hash,
            source_learned_mask_hash=selection["mask_hash"],
            bn_calibration={"requested_batches":200,"batches":200,"trainable_weights_unchanged":True})
        artifact["provenance"].update(recorded_provenance(config,seed))
        artifact["provenance"]["resolved_config_sha256"]=hashlib.sha256(OmegaConf.to_yaml(config,resolve=True).encode()).hexdigest()
    write_json(pair/"inherited/branch_state.json",state)
    torch.save(checkpoint,pair/"inherited/deployment.pt")
    torch.save({"model_state_dict":initial_weights,"model_state_hash":initial_hash},pair/"inherited/initial_state.pt")
    write_json(pair/"one_shot_state.json",{"branches":{"inherited":state}})
    monkeypatch.setattr(evaluation,"ablation_expectations",lambda *args:({"inherited":FrozenProbe()},
        {"inherited":{"pruning_mask":selection["pruning_mask"],"initialization_state_hash":"pre_bn"}}))
    return config,state


@pytest.mark.parametrize("seed",[43,44])
def test_prepare_branches_accepts_recorded_nondefault_recovery_seed_without_test_data(pair,monkeypatch,seed):
    make_override_pair(pair,monkeypatch,seed)
    monkeypatch.setattr(evaluation.frozen,"build_test_loader",lambda *a:pytest.fail("artifact check accessed test data"))
    hashes={p:evaluation.file_hash(p) for p in pair.rglob("*") if p.is_file()}
    prepared=evaluation.prepare_branches(pair)
    assert len(prepared)==1 and prepared[0][1]["training_seed"]==seed
    assert hashes=={p:evaluation.file_hash(p) for p in hashes}


def test_cached_test_predictions_reuse_nondefault_seed_without_training_or_re_evaluation(pair,monkeypatch):
    config,state=make_override_pair(pair,monkeypatch,43)
    data=TensorDataset(torch.zeros(10000,10),torch.zeros(10000,dtype=torch.long));data.targets=[0]*10000
    loader=DataLoader(data,batch_size=128)
    monkeypatch.setattr(evaluation.frozen,"build_test_loader",lambda *a:(loader,
        {"dataset":"CIFAR10","split":"official_test","example_count":10000}))
    profile=pair.parent.parent.name
    tester=DeploymentTests(pair/"frozen_test",[profile],"cpu",branches=("inherited",))
    model=evaluation.prepare_branches(pair)[0][0]
    tester.evaluate(model,state,pair,config);tester.finish()
    weights={p:evaluation.file_hash(p) for p in pair.rglob("*.pt")}
    monkeypatch.setattr(evaluation.frozen,"build_test_loader",lambda *a:pytest.fail("cached test reopened data"))
    monkeypatch.setattr(evaluation.frozen,"evaluate_fixed",lambda *a,**k:pytest.fail("cached test repeated inference"))
    cached=DeploymentTests(pair/"frozen_test",[profile],"cpu",branches=("inherited",))
    cached.existing(pair)
    assert cached.finish()["status"]=="completed"
    assert weights=={p:evaluation.file_hash(p) for p in weights}


def test_override_is_not_allowed_for_a_paired_protocol():
    cfg=compose_config()
    with pytest.raises(ValueError,match="recovery-only"):
        evaluation.artifact_branch_plan(cfg,recorded_provenance(cfg,43))


def test_recorded_override_still_rejects_mismatched_deployment_seed(pair,monkeypatch):
    make_override_pair(pair,monkeypatch,43)
    checkpoint=torch.load(pair/"inherited/deployment.pt",weights_only=True)
    checkpoint["training_seed"]=44
    torch.save(checkpoint,pair/"inherited/deployment.pt")
    with pytest.raises(ValueError,match="policy differs"):evaluation.prepare_branches(pair)

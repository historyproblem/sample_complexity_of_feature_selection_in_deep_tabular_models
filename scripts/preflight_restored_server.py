"""Server-only checks before overnight training; synthetic probes never enter a run."""
import argparse
import importlib
from importlib import metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"scripts"),str(ROOT/"src")]


def check_dependencies(ctx):
    subprocess.run([sys.executable,"-m","pip","check"],check=True)
    names=["torch","torchvision","torch_pruning","hydra","omegaconf","numpy","pandas","yaml",
           "mlflow","optuna","matplotlib","PIL","tqdm","plotly","nbformat","ipykernel",
           "run_stochastic_st_night_target4","stochastic_pruning_test",
           "net_complexity.training.one_shot_pruning"]
    for name in names:importlib.import_module(name)
    versions={name:metadata.version(name) for name in ("torch","torchvision","torch-pruning","numpy","pandas","mlflow")}
    if versions["torch"]!="2.6.0+cu126" or versions["torchvision"]!="0.21.0+cu126" or versions["torch-pruning"]!="1.6.1":
        raise ValueError(f"Install this worktree's requirements.txt first: {versions}")
    return {"versions":versions,"imported_modules":names,"python":sys.version}


def check_cuda(ctx):
    import torch
    import torchvision
    if not torch.cuda.is_available():raise RuntimeError("CUDA required; preflight never falls back to CPU/MPS")
    torch.set_num_threads(8)
    boxes=torch.tensor([[0.,0.,1.,1.],[0.,0.,2.,2.]],device="cuda:0")
    scores=torch.tensor([.9,.8],device="cuda:0")
    torchvision.ops.nms(boxes,scores,.5)
    torch.cuda.synchronize()
    return {"device":torch.cuda.get_device_name(0),"capability":list(torch.cuda.get_device_capability(0)),
            "cuda":torch.version.cuda,"cudnn":torch.backends.cudnn.version(),"torch_cpu_threads":torch.get_num_threads()}


def check_uploaded_data(ctx):
    import prepare_uploaded_tinyimagenet as tiny
    import prepare_mobilenet_reference as mobile
    shared=ctx["shared"]
    tiny_root=shared/"data/imagenet/tiny-imagenet-200"
    tiny.verify_tree(tiny_root,(100000,10000))
    from PIL import Image
    sample=next((tiny_root/"train").glob("*/images/*.JPEG"))
    with Image.open(sample) as image:image.load()
    mobile.validate_existing(shared/"outputs/baselines/mobilenet_validation_reference",mobile.EXPECTED_ARCHIVE_SHA256)
    if not ctx["archive"].is_file():raise FileNotFoundError(ctx["archive"])
    return {"tiny_train_images":100000,"tiny_validation_images":10000,"mobilenet_reference":"verified"}


def check_resnet_inputs(ctx):
    import run_stochastic_st_night_target4 as night
    from types import SimpleNamespace
    m=night.load_manifest(ctx["config"]);shared=ctx["shared"]
    candidates=[shared/m["reference_output"],shared/"outputs/baseline/one_shot_dense_reference_seed42",
                shared/"outputs/runs/epoch_split_dense_reference_seed42_fresh"]
    dense=next((p for p in candidates if night.fresh.matching_reference(p,m)),candidates[0])
    args=SimpleNamespace(output=ctx["output"]/"reference_cache",dense_source=dense,reference_archive=ctx["archive"])
    night.fresh.prepare_reference(m,args)
    configs=[night.configured(m,row,args.dense_source) for row in m["candidates"]]
    for cfg in configs:
        inputs=night.queue.validate_inputs(cfg)
        if inputs["sha256"]!=m["reference_sha256"] or inputs["initializer_model_state_hash"]!=m["initializer_model_state_hash"]:
            raise ValueError("Pinned ResNet reference/initializer changed")
    ctx.update(manifest=m,cfg=configs[0])
    return {"configurations_verified":len(configs),"reference":str(args.dense_source)}


def check_cifar_files(ctx):
    from hydra.utils import instantiate
    import evaluate_pruning_test as frozen
    from net_complexity.training.pruning_measurement import mask_hash
    cfg=ctx["cfg"]
    data=instantiate(cfg.dataloaders,include_test=False,loader_seed=int(cfg.seed))
    counts=[len(loader.dataset) for loader in (data.train_dataloader,data.valid_dataloader)]
    split=mask_hash({name:list(loader.dataset.indices) for name,loader in
                    (("train",data.train_dataloader),("valid",data.valid_dataloader))})
    if counts!=[45000,5000] or split!=ctx["manifest"]["split_indices_hash"]:raise ValueError("CIFAR train/validation split differs")
    for loader in (data.train_dataloader,data.valid_dataloader):
        x,y=next(iter(loader))
        if tuple(x.shape[1:])!=(3,32,32) or len(x)!=len(y):raise ValueError("CIFAR batch malformed")
    test_loader,test_info=frozen.build_test_loader(cfg.dataloaders.path_to_data,128,int(cfg.dataloaders.num_workers),"cuda:0",False)
    x,y=next(iter(test_loader))
    if tuple(x.shape[1:])!=(3,32,32) or test_info["example_count"]!=10000:raise ValueError("Official test files malformed")
    return {"train_examples":45000,"validation_examples":5000,"official_test_files":10000,
            "official_test_inference_performed":False,"split_indices_hash":split}


def check_cuda_model_and_export(ctx):
    import numpy as np
    import torch
    from hydra.utils import instantiate
    from torch.utils.data import DataLoader,TensorDataset
    import evaluate_pruning_test as frozen
    from net_complexity.models.pruning_budget import gates
    from net_complexity.training.engine import _build_optimizer,_build_scheduler
    from net_complexity.training.one_shot_pruning import materialize_physical_survivor_carrier
    from net_complexity.training.pruning_audit import build_structural
    from net_complexity.training.pruning_measurement import gated_export_equivalence,state_hash
    from net_complexity.training.randomness import set_random_seed
    cfg=ctx["cfg"];set_random_seed(int(cfg.seed))
    model=instantiate(cfg.model).cpu()
    payload=torch.load(cfg.accuracy_guided.initializer.path,map_location="cpu",weights_only=True)
    mismatch=model.load_state_dict(payload["model_state_dict"],strict=False)
    if mismatch.unexpected_keys or any("gumbel_layer" not in key for key in mismatch.missing_keys):raise ValueError("Initializer cannot load into ResNet")
    del payload
    mask={name:[0] for name in gates(model)}
    if len(mask)!=32:raise ValueError("Expected32internal ResNet boundaries")
    materialized=materialize_physical_survivor_carrier(model,mask)
    physical=build_structural(cfg,materialized,mask)
    if gates(physical):raise ValueError("Structural export still contains gates")
    batch=int(cfg.dataloaders.batch_size)
    x=torch.randn(batch,3,32,32);y=torch.arange(batch,dtype=torch.long)%10
    model.to("cuda:0").train()
    optimizer,_=_build_optimizer(cfg,model);scheduler=_build_scheduler(cfg,optimizer)
    optimizer.zero_grad(set_to_none=True)
    loss=model(x.to("cuda:0"),y.to("cuda:0")).loss
    loss.backward()
    if not torch.isfinite(loss) or not all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
        raise FloatingPointError("Synthetic CUDA forward/backward produced nonfinite values")
    # No optimizer step and no experiment checkpoint is produced.
    optimizer.zero_grad(set_to_none=True);model.cpu()
    del optimizer,scheduler,model,loss
    torch.cuda.empty_cache()
    equivalence=gated_export_equivalence(materialized,physical,(x[:2],y[:2]),device="cuda:0")
    with tempfile.TemporaryDirectory(prefix=".preflight_probe_",dir=ctx["output"]) as temporary:
        folder=Path(temporary);checkpoint=folder/"disposable.pt"
        before=state_hash(physical.state_dict())
        torch.save({"model_state_dict":physical.state_dict()},checkpoint)
        physical.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True)["model_state_dict"],strict=True)
        if state_hash(physical.state_dict())!=before:raise ValueError("Checkpoint roundtrip changed weights")
        loader=DataLoader(TensorDataset(x[:2],y[:2]),batch_size=2)
        metrics,arrays=frozen.evaluate_fixed(physical,loader,"cuda:0",job="preflight_synthetic_only",expected_examples=2,log_batches=False)
        np.savez_compressed(folder/"synthetic_predictions.npz",**arrays)
        with np.load(folder/"synthetic_predictions.npz") as saved:
            if not np.array_equal(saved["label"],y[:2].numpy()):raise ValueError("Prediction serialization failed")
        frozen.write_comparison(folder,[{"job":"preflight_synthetic_only","training_protocol":"preflight_only",
            "physical_parameters":sum(p.numel() for p in physical.parameters()),"test":metrics,
            "validation":{"accuracy":0.0},"conv_linear_macs_per_image":0,"checkpoint_sha256":"synthetic_only"}])
    return {"synthetic_batch_size":batch,"optimizer_steps":0,"synthetic_test_examples":2,
            "official_test_inference_performed":False,"physical_export_equivalence":equivalence["status"],
            "checkpoint_and_prediction_roundtrip":"passed","temporary_quality_metrics_retained":False}


CHECKS=[check_dependencies,check_cuda,check_uploaded_data,check_resnet_inputs,check_cifar_files,check_cuda_model_and_export]


def run(ctx,*,checks=None):
    output=ctx["output"];output.mkdir(parents=True,exist_ok=True)
    report={"status":"running","checks":[],"training_started":False,"official_test_inference_performed":False}
    path=output/"preflight_report.json"
    def save():
        temporary=path.with_suffix(".json.tmp");temporary.write_text(json.dumps(report,indent=2)+"\n");temporary.replace(path)
    save()
    for check in CHECKS if checks is None else checks:
        print(f"[preflight] {check.__name__}: starting",flush=True)
        started=time.monotonic()
        try:details=check(ctx)
        except Exception as exc:
            report.update(status="failed",failed_check=check.__name__,error=f"{type(exc).__name__}: {exc}")
            save();print(f"PREFLIGHT_FAILED: {path}",flush=True);raise
        report["checks"].append({"name":check.__name__,"status":"passed","seconds":time.monotonic()-started,"details":details})
        save()
    report["status"]="passed";save()
    print(f"PREFLIGHT_OK: {path}",flush=True)
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared-root",type=Path,default=Path.cwd())
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--config",type=Path,default=ROOT/"configs/experiment/pruning_v3/large_quality8_candidates.yaml")
    parser.add_argument("--reference-archive",type=Path,required=True)
    args=parser.parse_args()
    ctx={"shared":args.shared_root.resolve(),"output":args.output.resolve(),"config":args.config.resolve(),"archive":args.reference_archive.resolve()}
    os.chdir(ctx["shared"])
    run(ctx)

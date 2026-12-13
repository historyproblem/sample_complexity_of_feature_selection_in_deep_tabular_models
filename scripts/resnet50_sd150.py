"""Five independent CIFAR-10 SD fits, full validation and sampled test."""
from __future__ import annotations

import argparse
import csv
import fcntl
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch
from torch.nn import functional as F

from net_complexity.data import ClassicCVDataloaders
from net_complexity.evaluation.stochastic_depth import (
    evaluate_stochastic_depth,
    residual_parameter_count,
    state_digest,
    summarize_stochastic_repeats,
)
from net_complexity.models.stochastic_depth import (
    StochasticDepthResNet50,
    get_stochastic_depth_blocks,
)
from net_complexity.training.randomness import set_random_seed

# Historical August CIFAR-10 series, excluding the dense p_L=1 control.
EXPECTED = {0.9: 21862930, 0.8: 20178522, 0.7: 18494114, 0.5: 15125298, 0.3: 11756482}
EPOCHS = 150
SEED = 42
TEST_SEEDS = (42, 43, 44, 45, 46)
SGD = dict(lr=0.1, momentum=0.9, weight_decay=5e-4, nesterov=False)
STEM = dict(num_classes=10, stem_kernel_size=3, stem_stride=1, stem_padding=1, use_maxpool=False)


def build(p):
    set_random_seed(SEED)
    network = StochasticDepthResNet50(**STEM, final_survival_probability=p)
    blocks = list(get_stochastic_depth_blocks(network).values())
    total = sum(v.numel() for v in network.parameters())
    active = total - sum(
        residual_parameter_count(block) * (1 - block.survival_probability)
        for block in blocks
    )
    if len(blocks) != 16 or total != 23547338 or abs(active - EXPECTED[p]) > 1e-5:
        raise ValueError(f"Unexpected ResNet-50 profile: {len(blocks)}, {total}, {active}")
    return network


def save(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    if path.suffix == ".pt":
        torch.save(obj, tmp)
    elif path.suffix == ".csv":
        with tmp.open("w", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=list(obj[0]))
            writer.writeheader()
            writer.writerows(obj)
    else:
        tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


@torch.inference_mode()
def validate(net, loader, device):
    # All branches, with the original survival multipliers. No test data here.
    net.eval()
    if any(b.eval_mode != "expected" for b in get_stochastic_depth_blocks(net).values()):
        raise RuntimeError("Validation must use the full network")
    correct = seen = 0
    for x, y in loader:
        logits = net(x.to(device))
        if not torch.isfinite(logits).all():
            raise ValueError("Non-finite validation logits")
        correct += int((logits.argmax(1) == y.to(device)).sum().item())
        seen += y.numel()
    if seen != len(loader.dataset) or not seen:
        raise ValueError("Incomplete validation")
    return correct / seen


def fit(net, dl, device, folder, p):
    optimizer = torch.optim.SGD(net.parameters(), **SGD)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    latest = folder / "last.pt"
    best = folder / "best.pt"
    history = []
    best_acc = -1.0
    if latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if state["p_L"] != p or state["budget"] != EPOCHS:
            raise ValueError("Incompatible checkpoint")
        net.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        history = state["history"]
        best_acc = max(row["val_accuracy"] for row in history)
        torch.set_rng_state(state["cpu_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"], device)
        del state
        print(f"p_L={p} resuming after epoch {len(history)}", flush=True)
    for epoch in range(len(history) + 1, EPOCHS + 1):
        start = time.monotonic()
        net.train()
        train_loss = torch.zeros((), device=device)
        lr = optimizer.param_groups[0]["lr"]
        for x, y in dl.train_dataloader:
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(net(x.to(device)), y.to(device), label_smoothing=0.0)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite loss")
            loss.backward()
            optimizer.step()
            train_loss += loss.detach()
        schedule.step()
        acc = validate(net, dl.valid_dataloader, device)
        history.append(dict(epoch=epoch, lr=lr, val_accuracy=acc,
                            train_loss=float(train_loss) / len(dl.train_dataloader)))
        if acc > best_acc:
            best_acc = acc
            save(best, dict(epoch=epoch, p_L=p, val_accuracy=acc, model=net.state_dict()))
        save(latest, dict(p_L=p, budget=EPOCHS, history=history, model=net.state_dict(),
                          optimizer=optimizer.state_dict(), schedule=schedule.state_dict(),
                          cpu_rng=torch.get_rng_state(),
                          cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None))
        print(f"p_L={p} epoch={epoch}/{EPOCHS} val={acc:.2%} best={best_acc:.2%} "
              f"lr={lr:.6g} sec={time.monotonic()-start:.1f}", flush=True)
    save(folder / "history.csv", history)
    chosen = torch.load(best, map_location="cpu", weights_only=True)
    winner = max(history, key=lambda row: row["val_accuracy"])
    if (len(history) != EPOCHS or chosen["p_L"] != p or chosen["epoch"] != winner["epoch"]
            or chosen["val_accuracy"] != winner["val_accuracy"]):
        raise ValueError("Invalid validation-selected checkpoint")
    net.load_state_dict(chosen["model"])
    net.eval()
    return winner


def sampled_test(net, loader, device, p, winner, folder):
    digest = state_digest(net)
    repeats = []
    for seed in TEST_SEEDS:
        path = folder / f"test_seed{seed}.json"
        if path.exists():
            row = json.loads(path.read_text())
        else:
            row = evaluate_stochastic_depth(net, loader, device=str(device),
                                            mode="stochastic", seed=seed)
        if (row["mode"] != "stochastic" or row["seed"] != seed
                or row["model_state_sha256"] != digest or not row["parameters_and_bn_unchanged"]
                or row["example_count"] != 10000 or row["batches"] != 79
                or row["accuracy"] != row["correct_count"] / 10000
                or abs(row["expected_active_parameters"] - EXPECTED[p]) > 1e-5):
            raise ValueError(f"Invalid test result: {path}")
        save(path, row)
        repeats.append(row)
        print(f"p_L={p} test seed={seed} accuracy={row['accuracy']:.2%}", flush=True)
    save(folder / "per_repeat.csv", [
        {k: v for k, v in row.items() if not isinstance(v, dict)}
        for row in repeats
    ])
    stats = summarize_stochastic_repeats(repeats)
    return dict(p_L=p, epochs=EPOCHS, best_epoch=winner["epoch"],
                validation_accuracy=winner["val_accuracy"], repeats=len(repeats),
                test_accuracy_pct=100 * stats["accuracy_mean"],
                test_sd_pp=100 * stats["accuracy_std"],
                stored_parameters=repeats[0]["stored_parameters"],
                expected_active_parameters=EXPECTED[p],
                mean_active_parameters=stats["mean_active_parameters_mean"],
                mean_forward_flops_per_image=stats["mean_forward_flops_per_image_mean"],
                model_sha256=digest)


def run(output, data, device, revision):
    output.mkdir(parents=True, exist_ok=True)
    spec = dict(revision=revision, dataset="CIFAR10", train_seed=SEED, split_seed=SEED,
                batch_size=128, train_drop_last=True, p_L=list(EXPECTED),
                epochs=EPOCHS, schedule="linear survival", stem=STEM,
                optimizer=SGD, cosine_T_max=EPOCHS, label_smoothing=0.0,
                selection="full validation accuracy; earliest maximum",
                test="one sampled mask per batch; frozen BN; per-image accuracy",
                test_seeds=list(TEST_SEEDS), torch_version=str(torch.__version__))
    manifest = output / "protocol.json"
    if manifest.exists() and json.loads(manifest.read_text()) != spec:
        raise ValueError("Output belongs to a different training protocol")
    save(manifest, spec)
    rows = []
    for p in EXPECTED:
        folder = output / f"pL{round(p * 10):02d}"
        folder.mkdir(exist_ok=True)
        result = folder / "result.json"
        if result.exists():
            row = json.loads(result.read_text())
            if row["p_L"] != p or row["epochs"] != EPOCHS or row["repeats"] != len(TEST_SEEDS):
                raise ValueError(f"Unexpected result: {result}")
            print(f"p_L={p} already complete", flush=True)
        else:
            print(f"p_L={p} preparing CIFAR-10", flush=True)
            net = build(p).to(device)
            dl = ClassicCVDataloaders(path_to_data=str(data), taskname="CIFAR10",
                                      train_val_ratio=(0.9, 0.1), batch_size=128,
                                      num_workers=2, seed=SEED)
            sizes = [len(d.dataset) for d in (dl.train_dataloader, dl.valid_dataloader,
                                              dl.test_dataloader)]
            if sizes != [45000, 5000, 10000]:
                raise ValueError(f"Unexpected CIFAR-10 split: {sizes}")
            winner = fit(net, dl, device, folder, p)
            row = sampled_test(net, dl.test_dataloader, device, p, winner, folder)
            save(result, row)
            del net, dl
        rows.append(row)
        save(output / "summary.csv", rows)
        print(f"p_L={p} test mean={row['test_accuracy_pct']:.3f}% "
              f"SD={row['test_sd_pp']:.3f} pp", flush=True)
    print(f"All five models complete: {output / 'summary.csv'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    torch.set_num_threads(8)
    if args.inspect:
        for p, count in EXPECTED.items():
            build(p)
            print(f"p_L={p} epochs={EPOCHS} expected_active={count} tests={TEST_SEEDS}")
    else:
        if not args.output or not torch.cuda.is_available():
            parser.error("Training requires --output and a CUDA device")
        args.output.mkdir(parents=True, exist_ok=True)
        with (args.output / "run.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                parser.error("This series is already running")
            print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
            run(args.output, args.data, torch.device("cuda:0"), args.revision)

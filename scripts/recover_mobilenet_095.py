"""Reselect channels from the frozen s04_h08_fixed search. No search entry point."""
from __future__ import annotations

import argparse
import csv
from copy import deepcopy
import json
from pathlib import Path

from omegaconf import OmegaConf

from prepare_mobilenet_reference import sha256_file
from run_mobilenet_six import (digest, environment_preflight, exclusive_output,
                               require, write_json)
from net_complexity.training import cyclic_channel_pruning as cp
from net_complexity.models.channel_pruning import build_structurally_pruned_model_from_config
from net_complexity.models.feature_selection import get_gumbel_modules

SOURCE = "mobile_steps_64c251cbf1b4"
SEARCH = "s04_h08_fixed"
RECORD_SHA = "c06586cc0c083acbb2abc5fb13b5d379f0da793051a2ec068058cff46843dd02"
CONFIG_SHA = "545419786016f54be4aa15da7a1779b00e157e207ec78bd053fc586c971fd4d0"
CHECKPOINT_SHA = "af1f1c545e41b7bb4f4e0ce73f57a03010ed88bfba515132dbbf90d813baabfa"
# Independently computed from epoch-30 gate_history.jsonl.gz in the original export.
EXPECTED = {
    10: (1010, 2235514, "e52923014278e5adfe0a2396c64c46cdf083a9bb218f1750b80b3f339a24ab31"),
    20: (1821, 2011053, "b65f92701675a270ed1449718f032e0be199a56652f68747050260e235567eb3"),
    30: (2583, 1810909, "930a2b964ae02a57ef38d6d019eed49d8f26f898e31393a88ffeaac68e4ff9d1"),
}


def checked(path, expected):
    require(path.is_file(), f"Missing original artifact: {path}. Restore the existing run; no refit.")
    require(sha256_file(path) == expected, f"Changed artifact: {path}")
    return path


def read_source(root):
    source = root / "outputs/runs" / SOURCE
    search = source / "searches" / SEARCH
    record = json.loads(checked(search / "single_pass_search.json", RECORD_SHA).read_text())
    config = checked(source / "resolved_configs" / f"recovery_{SEARCH}.yaml", CONFIG_SHA)
    base = OmegaConf.load(config)
    search_cfg = OmegaConf.create(record["search_config"])
    require(record["status"] == "completed" and record["selection"]["epoch"] == 30
            and record["selection"]["checkpoint_sha256"] == CHECKPOINT_SHA
            and record["search_fingerprint"] == cp.channel_search_fingerprint(search_cfg),
            "Wrong search snapshot")
    checkpoint = search / record["run_dir_relative"] / "checkpoints/last.pt"
    return record, search_cfg, base, checkpoint


def selections(search_cfg, probs, old_mask):
    require(cp._channels_to_drop(probs, .90, {}, include_threshold=True) == old_mask,
            "Original .90 mask no longer matches the search")
    cfg = deepcopy(search_cfg)
    cfg.model.backbone.pretrained_weights = None
    probe = cp.hydra_instantiate(cfg.model)
    total = sum(p.numel() for p in probe.parameters())
    require(total == 2495864, "Unexpected gated parameter count")
    candidates = cp._channels_to_drop(probs, .95, {}, include_threshold=True)
    masks = {}
    for cap, (channels, count, sha) in EXPECTED.items():
        mask = cp._cap_channels_to_drop_by_param_budget(probe, candidates, probs, total, cap / 100)
        require(digest(mask) == sha and sum(map(len, mask.values())) == channels,
                f"Mask differs at cap {cap}%")
        masks[cap] = mask
    return masks


def prepare(root):
    record, cfg, base, checkpoint = read_source(root)
    checked(checkpoint, CHECKPOINT_SHA)
    environment_preflight(dict(device=base.device, data=base.dataloaders.path_to_data))
    # Every source tensor comes from last.pt, so the probe needs no ImageNet download.
    cfg.model.backbone.pretrained_weights = None
    probs, selection, initializer = cp._checkpoint_handoff(cfg, record["search_result"], checkpoint)
    require(selection["epoch"] == 30 and selection["checkpoint_sha256"] == CHECKPOINT_SHA,
            "Checkpoint identity mismatch")
    masks = selections(cfg, probs, record["selection"]["pruning_mask"])
    for cap, mask in masks.items():
        compact = deepcopy(cfg)
        compact.model.lambda_coef = 0.0
        cp._set_disabled_channels_structural(compact, mask)
        model = build_structurally_pruned_model_from_config(compact, compact.channel_pruning)
        initializer(model)
        count = sum(p.numel() for p in model.parameters())
        require(count == EXPECTED[cap][1] and not get_gumbel_modules(model), "Wrong physical topology")
        print(f"Verified cap {cap}%: {count:,} physical parameters, transferred epoch 30 weights", flush=True)
    return base, selection, initializer, masks


def recover(base, selection, initializer, mask, cap, target):
    cfg = deepcopy(base)
    cfg.run_history.run_name = cfg.mlflow.run_name = f"{SEARCH}_thr095_cap{cap}"
    cfg.cyclic_channel_pruning.g_prob_threshold = .95
    cfg.cyclic_channel_pruning.threshold_max_param_fraction = cap / 100
    receipt = dict(selection, pruning_mask=mask)
    write_json(target / "selection.json", {k: v for k, v in receipt.items() if k != "held_adaptive_lambda_state"})
    result = cp._run_recovery_pass(cfg, mask, target, cycle_idx=0, is_final=True,
                                   progress_context=None, model_initializer=initializer,
                                   search_handoff=receipt)
    score = float(result["test_metrics"]["test_accuracy"])
    val = float(result["best_metric_value"])
    require(result["num_epochs_executed"] == 15 and result["best_metric_name"] == "valid_accuracy"
            and 1 <= result["best_epoch"] <= 15 and result["model_parameters"]["total"] == EXPECTED[cap][1]
            and 0 <= val <= 1 and 0 <= score <= 1, "Invalid recovery or frozen test result")
    return dict(validation_pct=round(val*100, 6), selected_epoch=result["best_epoch"],
                test_pct=round(score*100, 6), delta_vs_090_pp=round((score-.7042)*100, 6),
                delta_vs_dense_pp=round((score-.716)*100, 6))


def run(output, prepared, *, inspect=False):
    base, selection, initializer, masks = prepared
    rows = []
    for cap, (removed, params, sha) in EXPECTED.items():
        target = output / f"cap{cap}"
        row = dict(cap_pct=cap, threshold=.95, removed_channels=removed, parameters=params,
                   removed_pct=round(100*(1-params/2480072), 4), checkpoint_sha256=CHECKPOINT_SHA,
                   mask_sha256=sha)
        if target.exists():
            receipt = target / "result.json"
            require(receipt.is_file(), f"Incomplete stage: {target}. Refusing to train over it.")
            saved = json.loads(receipt.read_text())
            require(all(saved.get(k) == v for k, v in row.items()) and saved.get("status") == "completed"
                    and 0 <= saved["test_pct"] <= 100, f"Invalid saved result: {receipt}")
            row = saved
        rows.append(row)
    if inspect:
        print("Ready: 0 new searches, 15 epochs per unfinished cap.", flush=True)
        return
    for row in rows:
        cap = row["cap_pct"]
        if row.get("status") != "completed":
            target = output / f"cap{cap}"
            target.mkdir()
            print(f"Start cap {cap}%: 15 recovery epochs", flush=True)
            row.update(recover(base, selection, initializer, masks[cap], cap, target))
            row["status"] = "completed"
            write_json(target / "result.json", row)
        print(f"cap={cap}% | test={row['test_pct']:.2f}% | params={row['parameters']:,}", flush=True)
        tmp = output / "comparison.csv.tmp"
        with tmp.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(output / "comparison.csv")
    print(f"Finished 3/3: {output / 'comparison.csv'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--inspect", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    output = root / "outputs/runs/mobile_s04_h08_thr095_caps_20261219"
    with exclusive_output(output):
        run(output, prepare(root), inspect=args.inspect)


if __name__ == "__main__":
    main()

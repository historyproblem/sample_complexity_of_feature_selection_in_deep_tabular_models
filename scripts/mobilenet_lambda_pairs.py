"""Paired log-step experiments. Both modes use validation-driven lambda."""
import csv
import math
from pathlib import Path


def expand_pairs(data):
    common = data["common"]
    if data["experiment"] != "mobilenetv2_single_pass_weight_handoff":
        raise ValueError("Expected the MobileNet handoff profile")
    if set(data) != {"version", "experiment", "output", "data", "reference_archive", "common", "bands_pp"}:
        raise ValueError("Unexpected paired experiment fields")
    if common != dict(seed=42, gate_threshold=0.5, mask_threshold=0.9, bn_batches=200,
                      lambda_max=100, lambda_init=1e-4, log_step_init=math.log(1.25),
                      warmup_epochs=3, search_epochs=30, recovery_epochs=15):
        raise ValueError("Unexpected common settings for paired MobileNet runs")
    bands = data["bands_pp"]
    if not bands or any(len(band) != 2 or not all(type(v) is int for v in band)
                        or not 0 <= band[0] < band[1] <= 100 for band in bands):
        raise ValueError("Expected integer [soft, hard] percentage points")
    if len(set(map(tuple, bands))) != len(bands):
        raise ValueError("Duplicate thresholds")
    searches, runs = [], []
    for soft, hard in bands:
        for mode in ("fixed", "accelerated"):
            name = f"s{soft:02}_h{hard:02}_{mode}"
            params = {k: common[k] for k in ("lambda_init", "search_epochs", "recovery_epochs", "warmup_epochs")}
            searches.append(dict(id=name, mode=mode, soft_drop=soft / 100, hard_drop=hard / 100, **params))
            runs.append(dict(id=name, search=name, bn=False))
    return dict(data, searches=searches, runs=runs)


def verify_pair_configs(plan, configs):
    from omegaconf import OmegaConf

    for kind, group in configs.items():
        first = None
        for spec in plan["manifest"]["searches"]:
            name = spec["id"]
            cfg = OmegaConf.to_container(group[name], resolve=True)
            training = cfg["training_arguments"]
            a = training["adaptive_lambda"]
            expected = dict(enabled=True, warmup_epochs=3, update_every_epochs=1, acc_window=3,
                            lambda_min=1e-8, lambda_max=100, log_step_init=math.log(1.25),
                            log_step_min=math.log(1.05), adaptive_log_step_enabled=spec["mode"] == "accelerated",
                            prune_rate_low_per_epoch=.02, prune_rate_high_per_epoch=.07,
                            log_step_boost_factor=2, log_step_max_boost_level=2,
                            adaptive_log_step_max_epoch=None, soft_drop=spec["soft_drop"],
                            hard_drop=spec["hard_drop"], allow_baseline_generation=False,
                            baseline_history_dir=str(Path(plan["output"]) / "reference"))
            for key, value in expected.items():
                if key not in a or a[key] != value:
                    raise ValueError(f"{kind}/{name}: unexpected {key}={a.get(key)}")
            if (cfg["model"]["lambda_coef"] != .0001 or a["recovery"]["enabled"]
                    or training["batchnorm_recalibration"]["enabled"] or training["lambda_warmup"]["enabled"]):
                raise ValueError(f"{kind}/{name}: unexpected start or warmup")
            for section in ("mlflow", "run_history"):
                cfg[section].pop("run_name")
            for key in ("adaptive_log_step_enabled", "soft_drop", "hard_drop"):
                a.pop(key)
            if first is not None and cfg != first:
                raise ValueError(f"Unpaired settings for {kind}/{name}")
            first = cfg


def step_summary(path, spec):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if [int(r["epoch"]) for r in rows] != list(range(1, spec["search_epochs"] + 1)):
        raise ValueError(f"Missing search epochs in {path}")
    levels = []
    for row in rows:
        k = int(row["adaptive_lambda_log_step_boost_level"])
        step = float(row["adaptive_lambda_effective_log_step"])
        if k not in (0, 1, 2) or (spec["mode"] == "fixed" and k) or not math.isclose(
                step, math.log(1.25) * 2**k, rel_tol=1e-6):
            raise ValueError(f"Unexpected log step in {path}, epoch {row['epoch']}")
        levels.append(k)
    return dict(boosted_epochs=sum(k > 0 for k in levels), max_boost_level=max(levels))


def write_pairs(output, models):
    rows = []
    for fixed, accelerated in zip(models[::2], models[1::2]):
        done = fixed["status"] == accelerated["status"] == "completed"
        row = dict(soft_pp=round(100*fixed["soft_drop"]), hard_pp=round(100*fixed["hard_drop"]),
                   fixed_status=fixed["status"], accelerated_status=accelerated["status"],
                   boosted_epochs=accelerated["boosted_epochs"], max_boost_level=accelerated["max_boost_level"])
        for item in (fixed, accelerated):
            score = item["test_accuracy"]
            row[item["mode"] + "_test_pct"] = None if score is None else round(100 * score, 6)
            row[item["mode"] + "_params"] = item["physical_parameters"]
        row["accelerated_minus_fixed_test_pp"] = round(
            100 * (accelerated["test_accuracy"] - fixed["test_accuracy"]), 6) if done else None
        row["accelerated_minus_fixed_params"] = (
            accelerated["physical_parameters"] - fixed["physical_parameters"]) if done else None
        rows.append(row)
    path = Path(output) / "pairs.csv"
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)

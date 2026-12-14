"""Reproduce the two adaptive ResNet comparisons and Table 2 panels."""
import csv
import json
from pathlib import Path
from statistics import mean, stdev
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

root = Path(__file__).resolve().parents[1]
data = json.loads((root / "scripts" / "resnet_results.json").read_text())
series, colors = data["series"], data["colors"]
out = root / "manuscript" / "figures"
generated = out.parent / "generated"
ours = series["Ours"]
assert len(ours) == 7 and len(series["Fixed λ"]) == 6
dense = series["Baseline"][0]["parameters"]
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": .65, "axes.axisbelow": True})


def plot(ax, key, label, size):
    pts = sorted(series[key], key=lambda r: r["parameters"])
    x = [r["parameters"] / 1e6 for r in pts]
    y = [r["test_pct"] for r in pts]
    if len(pts) > 1:
        ax.plot(x, y, color=colors[key], alpha=.1, lw=.9)
    ax.scatter(x, y, color=colors[key], marker="o", s=size, linewidths=.32,
               edgecolors="white", zorder=3, label=label)


def save(fig, name):
    fig.savefig(out / (name + ".pdf"), metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


for channel_only in [True, False]:
    fig, ax = plt.subplots(figsize=(7.1, 3.9), layout="constrained")
    for key in series:
        if key == "Fixed λ" or (channel_only and key == "Iterative layers"):
            continue
        plot(ax, key, data["labels"].get(key, key), 17)
    ax.set(xlabel="Parameters (millions)", ylabel="Test accuracy (%)", xticks=[5,10,15,20],
           title="ResNet-50 / CIFAR-10")
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=1))
    ax.grid(alpha=.27, linestyle="--", lw=.5)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1),
              fontsize=7.5, handletextpad=.4, borderaxespad=0)
    save(fig, "resnet50_cifar10_" + ("channel_only" if channel_only else "selected"))

fig, ax = plt.subplots(figsize=(3.35, 2.4))
fig.subplots_adjust(left=.165, right=.97, bottom=.182, top=.88)
plot(ax, "Ours", r"Adaptive $\lambda$", 17)
plot(ax, "Fixed λ", r"Fixed $\lambda$", 17)
ax.set(xlabel="Physical parameters (M)", ylabel="Test top-1 accuracy (%)",
       xlim=(4.35,25.15), ylim=(92.68,94.27), xticks=[5,10,15,20,25],
       yticks=[92.8,93.0,93.2,93.4,93.6,93.8,94.0,94.2])
ax.tick_params(labelsize=7.25, length=2.5)
ax.grid(color="#dbdfe4", alpha=.65, lw=.45)
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(.5, 1.01),
          borderaxespad=0, ncol=2, fontsize=7.4, handletextpad=.15, columnspacing=1.5)
assert [p["parameters"] for p in ours] == sorted(p["parameters"] for p in ours)
for i, r in enumerate(ours, 1):
    p, score = r["parameters"] / 1e6, r["test_pct"]
    label = f"A{i}"
    if "repeats" in r:
        label += f" · {score:.2f}%\n{p:.3f}M"
    dx, dy = {1:(9,0), 2:(-5,6), 3:(-4,6), 4:(4,6),
              5:(-13,9), 6:(1,9), 7:(7,5)}[i]
    ax.annotate(label, (p, score), xytext=(dx, dy), textcoords="offset points",
                ha="center", va="bottom", linespacing=1.1, fontsize=6.25,
                fontweight="semibold", color="#b51319",
                arrowprops=dict(arrowstyle="-", lw=.55, color="#b51319",
                                shrinkA=1.5, shrinkB=3) if "repeats" in r else None)
for r in series["Fixed λ"]:
    c = r["coefficient"]
    offset = {.01:(-6,-8), .1:(-3,-8), .25:(0,-8), .5:(7,-11), 1:(-9,-8), 2:(0,-8)}[c]
    ax.annotate(r"$\lambda="+f"{c:g}$", (r["parameters"]/1e6, r["test_pct"]),
                xytext=offset, textcoords="offset points", ha="center", va="top",
                color=colors["Fixed λ"], fontsize=6.7)
save(fig, "adaptive_vs_fixed_lambda_ge_0p01")

def write_panel(name, lines):
    (generated / (name + ".tex")).write_text("\n".join(lines)+"\n")

with (root / "scripts/measurements/cifar10-costs.csv").open() as f:
    costs = {row["model"]:row for row in csv.DictReader(f)}
rows, repeats = [], []
for i, r in enumerate(ours, 1):
    p, score = r["parameters"], r["test_pct"]
    record = costs[f"A{i}"]
    assert int(record["parameters"]) == p and r["id"] in record["source"]
    gflops = float(record["GFLOPs"])
    delta = score - 93.93
    rows.append(f"A{i}  ${r['soft_pp']:g}/{r['hard_pp']:g}$ & {p/1e6:.3f} & {100*p/dense:.1f} & {gflops:.3f} & {score:.2f} & ${delta:+.2f}$ " + r"\\")
    if "repeats" in r:
        by_seed = {v["seed"]: v["test_pct"] for v in r["repeats"]}
        assert by_seed[r["recovery_seed"]] == score
        scores = list(by_seed.values())
        cells = [f"A{i} ({p/1e6:.3f}M)"] + [f"{by_seed[s]:.2f}" if s in by_seed else "--" for s in (42,43,44,45)]
        cells += [f"{mean(scores):.2f}", f"{stdev(scores):.2f}"]
        repeats.append(" & ".join(cells) + r" \\")
write_panel("resnet_st_rows", [r"\newcommand{\ResNetAdaptiveRows}{%", *rows, "}",
                               r"\newcommand{\ResNetRepeatRows}{%", *repeats, "}"])

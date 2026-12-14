"""Reproduce the ResNet-50/CIFAR-10 search analysis in Section 6.2.

The CSVs contain the eight complete searches in night_results_gahq8ek4.
Only search data are used. The C_10m recovery stopped early. 'closed'
counts scores <= 0.5 before the minimum-width constraint. gap_pp is the
paired validation gap averaged over up to three epochs. Times are one-based.
"""
import csv
from math import isclose
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
GATES = 7552
EXAMPLE = "A_5m"


def read(name):
    with (ROOT / "scripts" / "measurements" / name).open() as stream:
        return list(csv.DictReader(stream))


def peak_epochs(rows):
    # Break ties conservatively: last peak of the coefficient, first of the count.
    peak = max(float(r["lambda_used"]) for r in rows)
    last = max(int(r["epoch"]) for r in rows if float(r["lambda_used"]) == peak)
    first = int(max(rows, key=lambda r: int(r["closed"]))["epoch"])
    return last, first


def verify(settings, rows):
    assert [int(r["epoch"]) for r in rows] == list(range(1, 61))
    soft, hard = float(settings["soft_pp"]), float(settings["hard_pp"])
    factor, weight = float(settings["factor"]), float(settings["lambda_init"])
    for r in rows:
        assert 0 <= int(r["closed"]) <= GATES
        assert isclose(weight, float(r["lambda_used"]), rel_tol=1e-7)
        if int(r["epoch"]) <= 10:
            continue
        gap = float(r["gap_pp"])
        if gap <= soft:
            weight = min(80, weight * factor)
        elif gap > hard:
            weight = max(1e-8, weight / factor)
    candidates = rows[30:]
    threshold = float(settings["threshold_pct"])
    feasible = [r for r in candidates if float(r["validation_compact_pct"]) >= threshold]
    if feasible:
        chosen = min(feasible, key=lambda r: int(r["params"]))
    else:
        chosen = max(candidates, key=lambda r: float(r["validation_compact_pct"]))
    assert chosen["epoch"] == settings["selected_epoch"]
    if settings["run"] == EXAMPLE:
        smallest = min(candidates, key=lambda r: int(r["params"]))
        assert float(smallest["validation_compact_pct"]) < threshold <= float(chosen["validation_compact_pct"])
        assert int(chosen["physical_removed"]) < int(smallest["physical_removed"])
        assert peak_epochs(rows) == (24, 30)
        assert [round(100 * int(rows[i]["closed"]) / GATES) for i in [23,29]] == [58,81]
        assert float(rows[22]["gap_pp"]) <= soft and float(rows[23]["gap_pp"]) > hard


def plot(rows, cfg):
    a, b = peak_epochs(rows)
    epochs = [int(r["epoch"]) for r in rows]
    values = [[float(r["lambda_used"]) for r in rows],
              [float(r["gap_pp"]) for r in rows],
              [100 * int(r["closed"]) / GATES for r in rows]]
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":7.5,
                         "axes.spines.top":False, "axes.spines.right":False,
                         "axes.linewidth":.55, "axes.edgecolor":"#65717c",
                         "pdf.fonttype":42, "xtick.labelsize":7, "ytick.labelsize":7})
    fig, axes = plt.subplots(3, 1, figsize=(3.34, 2.93), sharex=True)
    fig.subplots_adjust(left=.146, right=.965, bottom=.143, top=.904, hspace=.70)
    colors = ["#155a98","#007963","#b44520"]
    labels = [r"(a) Sparsity coefficient $\lambda$ (log scale)",
              "(b) Validation accuracy gap (pp)", "(c) Closed gates (%)"]
    for ax, title, vs, color in zip(axes, labels, values, colors):
        ax.set_title(title, fontsize=7.6, loc="left", pad=3)
        ax.axvspan(a,b,color="#f7e6bf",lw=0,zorder=0)
        ax.set_xlim(1,60)
        ax.tick_params(length=2, width=.5, pad=2)
        ax.grid(axis="y",color="#dee4e9",lw=.45,zorder=1)
        ax.plot(epochs, vs, lw=1.15, color=color,zorder=3)
    axes[0].set_yscale("log")
    axes[0].set_ylim(.00005,200)
    axes[0].set_yticks([1e-4,1e-1,1e2])
    axes[0].minorticks_off()
    axes[1].set_ylim(-3,20)
    axes[1].set_yticks([0,10,20])
    for key in ["soft_pp","hard_pp"]:
        axes[1].axhline(float(cfg[key]),color="#556573",ls=(0,(3,2)),lw=.58,zorder=2)
    axes[2].set_ylim(-5,94)
    axes[2].set_yticks([0,40,80])
    axes[2].set_xticks([1,10,20,30,40,50,60])
    axes[2].set_xlabel("Search epoch",labelpad=2)
    for idx, peak, shift in [(0,a,(10,-4)), (2,b,(8,-13))]:
        xy = (peak,values[idx][peak-1])
        axes[idx].scatter(*xy,s=15,color=colors[idx],edgecolor="white",lw=.55,zorder=4)
        axes[idx].annotate(f"Epoch {peak}",xy,xytext=shift,textcoords="offset points",
                           fontsize=7,color=colors[idx],fontweight="bold")
    fig.savefig(ROOT/"manuscript/figures/adaptive_search_dynamics.pdf",
                metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)


if __name__ == "__main__":
    settings = {r["run"]: r for r in read("adaptive_search_settings.csv")}
    data = read("adaptive_search_epochs.csv")
    assert len(settings) == 8 and len(data) == 480
    series = {key:[r for r in data if r["run"] == key] for key in settings}
    delays = []
    for key, rows in series.items():
        verify(settings[key],rows)
        a,b = peak_epochs(rows)
        print(key,a,b,b-a)
        delays.append(b-a)
    assert (min(delays),max(delays)) == (5,12)
    plot(series[EXAMPLE],settings[EXAMPLE])

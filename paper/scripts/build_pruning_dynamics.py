"""Build beta-by-group profiles and audited per-cycle physical channel dynamics.

Reads ZIP metadata, masks and search gate snapshots without loading checkpoints.
Does not modify existing benchmark measurements or manuscript prose.
"""
import csv
import gzip
import json
import re
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from build_beta_ablation import load_run, group_order, COLORS

ROOT = Path(__file__).resolve().parents[2]
FIGURES = ROOT / "paper/manuscript/figures"
DATA = ROOT / "paper/data"


def write_csv(name, rows):
    with (DATA / name).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def save(fig, name):
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight",
                metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(FIGURES / f"{name}.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def labels(names):
    return [f"F{group_order(n)[0]:02d} " + ("hidden" if group_order(n)[1] == 0 else "output") for n in names]


def beta_profiles():
    runs = sorted([load_run(p) for p in (ROOT / "ablation_data").glob("*.zip")], key=lambda r: r["beta"])
    assert [r["beta"] for r in runs] == [0, .5, 1, 2]
    names = sorted(runs[0]["widths"], key=group_order)
    original = np.array([runs[0]["widths"][n] for n in names])
    kept = np.array([[r["widths"][n] - len(r["mask"].get(n, [])) for n in names] for r in runs]).T
    assert all(r["widths"] == runs[0]["widths"] for r in runs)
    ratios = 100 * kept / original[:, None]
    rows = [dict(beta=r["beta"], group=n, original=int(original[j]), retained=int(kept[j,i]),
                 retention_percent=float(ratios[j,i])) for i,r in enumerate(runs) for j,n in enumerate(names)]
    write_csv("beta_group_profiles.csv", rows)
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 8), gridspec_kw={"width_ratios": [1.65, 1]}, layout="constrained")
    y = np.arange(len(names)); h = .18
    for i, r in enumerate(runs):
        yi = y + (i-1.5)*.2
        axes[0].barh(yi, original, height=h, color="#E5E5E5")
        axes[0].barh(yi, kept[:,i], height=h, color=COLORS[r["beta"]], label=rf"$\beta={r['beta']:g}$")
    axes[0].set(yticks=y, yticklabels=labels(names), ylim=(len(names)-.5,-.5),
                xlabel="Channels (gray: removed)", title="(a) Original and retained widths")
    axes[0].legend(frameon=False, ncol=4, loc="lower left", bbox_to_anchor=(0,1.015))
    axes[0].set_axisbelow(True); axes[0].grid(axis="x", alpha=.2)
    axes[0].spines[["top","right"]].set_visible(False)
    im = axes[1].imshow(ratios, aspect="auto", cmap="YlGnBu", vmin=0, vmax=100)
    axes[1].set(xticks=range(4), xticklabels=[rf"$\beta={r['beta']:g}$" for r in runs], yticks=[],
                title="(b) Retained channels (%)")
    axes[1].xaxis.tick_top()
    for j in range(len(names)):
        for i in range(4):
            axes[1].text(i,j,f"{ratios[j,i]:.1f}",ha="center",va="center",fontsize=7.4,
                         color="white" if ratios[j,i]>65 else "black")
    fig.colorbar(im,ax=axes[1],fraction=.045,pad=.03,label="Retained (%)")
    save(fig,"beta_group_profiles")
    totals = []
    for i,r in enumerate(runs):
        row = dict(beta=r["beta"])
        for kind in [0,1]:
            idx = [j for j,n in enumerate(names) if group_order(n)[1]==kind]
            row["hidden" if kind==0 else "output"] = float(100*kept[idx,i].sum()/original[idx].sum())
        totals.append(row)
    write_csv("beta_group_totals.csv", totals)
    print("Beta aggregate retention:",json.dumps(totals))


def iterative_dynamics():
    archive_path = DATA / "20261009_223555_iterative_channels_pretrained_mobilenetv2_tinyimagenet200_thr0.95.zip"
    with zipfile.ZipFile(archive_path) as z:
        def read(suffix, stage=None):
            matches = [n for n in z.namelist() if n.endswith(suffix) and (stage is None or stage in n)]
            assert len(matches)==1, matches
            return z.read(matches[0])
        cyclic = json.loads(read("cyclic_summary.json"))
        assert cyclic["num_cycles_completed"]==10
        previous = {}; all_kept=[]; group_rows=[]; cycle_rows=[]; widths=None
        for k in range(10):
            scfg = yaml.safe_load(read("config_resolved.yaml",f"/cycle_{k}/"))
            stage=f"/cycle_{k}_recovery/" if k<9 else "/final/"
            rcfg = yaml.safe_load(read("config_resolved.yaml",stage))
            summary = json.loads(read("summary.json",stage))
            current = rcfg["channel_pruning"]["mask"]
            assert scfg["channel_pruning"]["mask"]==previous
            for n, ids in previous.items(): assert set(ids)<=set(current.get(n,[]))
            # Validate the final search snapshot for every cycle, streamed to bound memory.
            gate_path = next(n for n in z.namelist() if f"/cycle_{k}/" in n and n.endswith("gate_history.jsonl.gz"))
            final={}; epoch=0
            with z.open(gate_path) as f, gzip.GzipFile(fileobj=f) as gz:
                for line in gz:
                    g=json.loads(line)
                    if g["epoch"]>epoch: epoch=g["epoch"];final={}
                    if g["epoch"]==epoch:
                        assert g["layer_name"] not in final
                        final[g["layer_name"]]=g
            assert epoch==30 and len(final)==26
            w={n:g["num_channels"] for n,g in final.items()}
            if widths is None: widths=w
            assert w==widths
            for n, ids in current.items():
                assert n in widths and len(set(ids))==len(ids) and len(ids)<widths[n]
                assert all(0<=c<widths[n] for c in ids)
            # Cross-check masks recorded in the aggregate result's corresponding recovery path.
            assert summary["test"]==cyclic["recovery_results"][k]["test_metrics"]
            kept={n:widths[n]-len(current.get(n,[])) for n in widths}
            for n in sorted(widths,key=group_order):
                group_rows.append(dict(cycle=k+1,group=n,original=widths[n],retained=kept[n],
                                       newly_removed=len(current.get(n,[]))-len(previous.get(n,[])),
                                       retained_percent=100*kept[n]/widths[n]))
            row=dict(cycle=k+1,retained_channels=sum(kept.values()),
                     new_removals=sum(map(len,current.values()))-sum(map(len,previous.values())),
                     test_accuracy=summary["test"]["test_accuracy"])
            for kind in [0,1]:
                ns=[n for n in widths if group_order(n)[1]==kind]
                row["hidden_retention" if kind==0 else "output_retention"]=100*sum(kept[n] for n in ns)/sum(widths[n] for n in ns)
            cycle_rows.append(row);all_kept.append(kept);previous=current
        assert previous==cyclic["final_disabled_channels"]
    write_csv("iterative_group_dynamics.csv",group_rows)
    write_csv("iterative_cycle_dynamics.csv",cycle_rows)
    table = ["% Generated by paper/scripts/build_pruning_dynamics.py.",
             r"\begin{table*}[t]\centering\small",
             r"\caption{Ten-cycle MobileNetV2 channel dynamics for the benchmark run ($\beta=0$, threshold 0.95, cap 0.10). Retained fractions use original channel counts, separately pooled by gate type. Test accuracy is measured at each recovery phase's validation-selected checkpoint. The same run supplies the iterative benchmark trajectory in Table~\ref{tab:mbv2-tin-all}.}",
             r"\label{tab:iterative-channel-dynamics}",
             r"\begin{tabular}{@{}rrrrrr@{}}\toprule",
             r"Cycle & Retained channels & Newly removed & Hidden retained (\%) & Output retained (\%) & Test (\%) \\\midrule"]
    for row in cycle_rows:
        table.append(f"{row['cycle']} & {row['retained_channels']} & {row['new_removals']} & "
                     f"{row['hidden_retention']:.1f} & {row['output_retention']:.1f} & "
                     f"{100*row['test_accuracy']:.2f}" + r" \\")
    table += [r"\bottomrule\end{tabular}\end{table*}"]
    (ROOT / "paper/manuscript/generated/iterative_channel_dynamics_table.tex").write_text("\n".join(table)+"\n")
    names=sorted(widths,key=group_order)
    matrix=np.array([[100]+[100*kept[n]/widths[n] for kept in all_kept] for n in names])
    assert np.all(np.diff(matrix,axis=1)<=0)
    fig=plt.figure(figsize=(10.3,7.3),layout="constrained")
    grid=fig.add_gridspec(2,2,width_ratios=[1.6,1])
    ax=fig.add_subplot(grid[:,0]);im=ax.imshow(matrix,aspect="auto",cmap="YlGnBu",vmin=0,vmax=100)
    ax.set(yticks=range(len(names)),yticklabels=labels(names),xticks=range(11),
           xlabel="Pruning cycle (0: dense)",title="(a) Retained channels per group (%)")
    fig.colorbar(im,ax=ax,fraction=.04,pad=.025)
    ax=fig.add_subplot(grid[0,1]);x=np.arange(11)
    for key,label,color in [("hidden_retention","Hidden","#0072B2"),("output_retention","Output","#009E73")]:
        ax.plot(x,[100]+[r[key] for r in cycle_rows],"o-",color=color,label=label,markersize=3)
    ax.set(xlim=(0,10),ylim=(0,105),xlabel="Pruning cycle",ylabel="Retained (%)",title="(b) Retention by gate type")
    ax.legend(frameon=False);ax.grid(alpha=.2)
    ax=fig.add_subplot(grid[1,1]);ax.bar(np.arange(1,11),[r["new_removals"] for r in cycle_rows],color="#0072B2")
    ax.set(xticks=range(1,11),xlabel="Pruning cycle",ylabel="Newly removed channels",title="(c) Additional removals per cycle")
    ax.set_axisbelow(True);ax.grid(axis="y",alpha=.2)
    save(fig,"iterative_channel_dynamics")
    print("Iterative cycle dynamics:",json.dumps(cycle_rows))


if __name__=="__main__":
    plt.rcParams.update({"font.size":9,"pdf.fonttype":42,"font.family":"DejaVu Sans"})
    beta_profiles()
    iterative_dynamics()

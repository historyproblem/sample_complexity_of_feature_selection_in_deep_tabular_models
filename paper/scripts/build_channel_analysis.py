"""Build a physical per-group pruning profile and a channel-only comparator PDF.

Reads the beta=0 archive directly. Does not retrain models or overwrite the
original comparator PDF; all non-block-pruning PDF elements are preserved.
"""
import csv
import json
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
import fitz
from pypdf import PdfReader, PdfWriter
from pypdf.generic import ContentStream, ArrayObject, TextStringObject

ROOT = Path(__file__).resolve().parents[2]
FIGURES = ROOT / "paper/manuscript/figures"


def pruning_profile():
    paths = list((ROOT / "ablation_data").glob("*coef0.0.zip"))
    assert len(paths) == 1
    with zipfile.ZipFile(paths[0]) as z:
        summary = json.loads(z.read(next(n for n in z.namelist() if n.endswith("cyclic_summary.json"))))
        import gzip
        gates = [json.loads(l) for l in gzip.decompress(z.read(next(n for n in z.namelist()
                 if "/cycle_0/" in n and n.endswith("gate_history.jsonl.gz")))).splitlines()]
        cfg = yaml.safe_load(z.read(next(n for n in z.namelist() if "/final/" in n and n.endswith("config_resolved.yaml"))))
    mask = summary["final_disabled_channels"]
    assert mask == cfg["channel_pruning"]["mask"]
    last_epoch = max(g["epoch"] for g in gates)
    rows = []
    for g in gates:
        if g["epoch"] != last_epoch:
            continue
        name = g["layer_name"]
        index = int(name.split("features.")[1].split(".")[0])
        kind = "hidden" if "mid_gumbel" in name else "output"
        n = g["num_channels"]
        removed = len(set(mask.get(name, [])))
        assert 0 <= removed < n
        rows.append(dict(group=name, feature=index, kind=kind, original=n,
                         retained=n-removed, removed=removed, retention=(n-removed)/n))
    rows.sort(key=lambda r: (r["feature"], r["kind"] != "hidden"))
    assert sum(r["original"] for r in rows) == 7896
    assert sum(r["retained"] for r in rows) == 5319
    dest = ROOT / "paper/data/channel_pruning_profile.csv"
    with dest.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(9, 6.7), gridspec_kw={"width_ratios": [1.5, 1]}, sharey=True)
    y = np.arange(len(rows))
    kept = np.array([r["retained"] for r in rows])
    removed = np.array([r["removed"] for r in rows])
    axes[0].barh(y, kept, color="#0072B2", label="Retained")
    axes[0].barh(y, removed, left=kept, color="#D9D9D9", label="Removed")
    axes[0].set_yticks(y, [f"F{r['feature']:02d} {r['kind']}" for r in rows])
    axes[0].invert_yaxis(); axes[0].set_xlabel("Number of channels")
    axes[0].set_title("(a) Original widths split by selection")
    axes[0].legend(frameon=False, loc="lower right")
    ratios = 100 * kept / (kept + removed)
    axes[1].barh(y, ratios, color=["#0072B2" if r["kind"] == "hidden" else "#009E73" for r in rows])
    for i, v in enumerate(ratios): axes[1].text(v+1, i, f"{v:.1f}", va="center", fontsize=7)
    axes[1].set(xlim=(0, 115), xlabel="Retained channels (%)", title="(b) Retention relative to original width")
    for ax in axes:
        ax.set_axisbelow(True); ax.grid(axis="x", alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "channel_pruning_profile.pdf", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(FIGURES / "channel_pruning_profile.png", dpi=160)
    plt.close(fig)


def channel_only_comparison():
    source = FIGURES / "resnet50_cifar10_selected.pdf"
    reader = PdfReader(source)
    writer = PdfWriter(clone_from=reader); page = writer.pages[0]
    stream = ContentStream(page.get_contents(), writer)
    # Unique RGB of the historical iterative-layers series in this supplied PDF.
    brown = np.array([.6509803922, .337254902, .1568627451])
    state = ((0., 0., 0.), (0., 0., 0.)); stack = []; result = []; hidden = 0; labels = 0
    for operands, op in stream.operations:
        fill, stroke = state
        if op == b"q": stack.append(state)
        elif op == b"Q": state = stack.pop()
        elif op == b"rg": state = (tuple(map(float, operands)), stroke)
        elif op == b"RG": state = (fill, tuple(map(float, operands)))
        elif op == b"g": state = ((float(operands[0]),)*3, stroke)
        elif op == b"G": state = (fill, (float(operands[0]),)*3)
        if op in {b"S", b"s", b"f", b"f*", b"F", b"B", b"B*", b"b", b"b*", b"Do"}:
            if any(np.allclose(c, brown, atol=1e-8) for c in state):
                hidden += 1
                if op != b"Do": result.append(([], b"n"))
                continue
        if op in {b"TJ", b"Tj"}:
            strings = operands[0] if op == b"TJ" else operands
            text = "".join(v.decode("utf-16-be") if isinstance(v, bytes) else str(v)
                           for v in strings if isinstance(v, (str, bytes)))
            if "Ours: iterative layers" in text:
                operands = [ArrayObject()] if op == b"TJ" else [TextStringObject("")]
                labels += 1
        result.append((operands, op))
    assert hidden > 1 and labels == 1
    stream.operations = result; page.replace_contents(stream)
    dest = FIGURES / "resnet50_cifar10_channel_only.pdf"
    with dest.open("wb") as f: writer.write(f)
    a = fitz.open(source); b = fitz.open(dest)
    expected = a[0].get_text().replace("Ours: iterative layers\n", "")
    assert b[0].get_text() == expected
    assert not any(d["fill"] and np.allclose(d["fill"], brown, atol=1e-7) for d in b[0].get_drawings())
    print(f"Channel-only PDF: removed {hidden} paint operations and one legend entry; other text preserved.")


if __name__ == "__main__":
    pruning_profile()
    channel_only_comparison()

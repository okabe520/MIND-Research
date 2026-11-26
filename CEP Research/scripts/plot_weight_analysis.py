"""Draw CEP sensitivity, ablation, and mechanism figures from the result tables."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PANELS = {"small": ("MIND-small Dev", "#215A96"), "large": ("MIND-large panel", "#B35C22")}
STRATA = ("Empty", "1-5", "6-10", "11-20", "21-50", ">50")


def read(path):
    with path.open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def save(fig, root, name):
    for ext in ("png", "svg"):
        path = root / f"{name}.{ext}"
        fig.savefig(path, dpi=180, bbox_inches="tight", metadata={"Date": None} if ext == "svg" else None)
        if ext == "svg":
            source = path.read_text(encoding="utf8")
            path.write_text("\n".join(line.rstrip() for line in source.splitlines()) + "\n", encoding="utf8")
    plt.close(fig)


def sensitivity(root, out):
    ce = read(root / "category_entity_surface.csv")
    pop = sorted(read(root / "popularity_surface.csv"), key=lambda r: float(r["popularity"]))
    freeze = json.loads((root / "candidate_freeze.json").read_text(encoding="utf8"))
    decision = json.loads((root / "decision.json").read_text(encoding="utf8"))
    axis = sorted({float(r["category"]) for r in ce if float(r["category"]) <= .30})
    grades = {(float(r["category"]), float(r["entity"])): float(r["branch_ndcg10_delta_pp"]) for r in ce}
    heat = np.array([[grades[c, e] for c in axis] for e in axis])
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.8, 4.2), layout="constrained")
    im = left.pcolormesh(axis, axis, heat, cmap="viridis", shading="nearest")
    fig.colorbar(im, ax=left, label="nDCG@10 gain (pp), non-empty histories")
    left.set(xlabel="Category weight", ylabel="Entity weight", title="Category × Entity")
    p, gain = np.array([(float(r["popularity"]), float(r["branch_ndcg10_delta_pp"])) for r in pop]).T
    right.plot(p, gain, color="#215A96", linewidth=2)
    right.axhline(0, color="#77818A", linewidth=.8)
    right.set_xscale("symlog", linthresh=.25)
    right.set_xticks([0, .1, .25, .5, 1, 2, 4, 8], ["0", "0.1", "0.25", "0.5", "1", "2", "4", "8"])
    right.set(xlabel="Popularity weight", ylabel="nDCG@10 gain (pp), eligible empty histories",
              title="Cold-start popularity")
    elected = tuple(decision["weights"])
    candidates = [(freeze["A"], "A · final" if elected == tuple(freeze["A"]) else "A", "o", "#DC6532")]
    if freeze["B"] is not None:
        candidates.append((freeze["B"], "B · final" if elected == tuple(freeze["B"]) else "B", "X", "white"))
    for (c, e, w), label, marker, color in candidates:
        left.scatter(c, e, color=color, marker=marker, edgecolor="#162233", s=68, label=label, zorder=4)
    for w in sorted({item[0][2] for item in candidates}):
        labels = " / ".join(item[1] for item in candidates if item[0][2] == w)
        right.scatter(w, gain[np.flatnonzero(p == w)[0]], color="#DC6532", edgecolor="#162233",
                      s=62, label=labels, zorder=4)
    for ax in (left, right):
        ax.legend(frameon=True)
    fig.suptitle("UniTRec-CEP weight sensitivity on the Train holdout", fontweight="bold")
    save(fig, out, "weight_sensitivity")


def series(ax, labels, lookups, xlabel="nDCG@10 difference (pp)", title=""):
    positions = np.arange(len(labels))
    for i, (panel, lookup) in enumerate(lookups.items()):
        name, color = PANELS[panel]
        rows = [lookup(label) for label in labels]
        present = np.array([r is not None for r in rows])
        x, lo, hi = np.array([[float(r[k]) for k in ("delta_pp", "ci95_low_pp", "ci95_high_pp")]
                             for r in rows if r is not None]).T
        ax.errorbar(x, positions[present] + (i - .5) * .23, xerr=[x - lo, hi - x], fmt="o", markersize=4,
                    color=color, capsize=2, linewidth=1.2, label=name)
    ax.axvline(0, linewidth=.8, color="#77818A")
    ax.set(yticks=positions, yticklabels=labels, xlabel=xlabel, title=title)
    ax.invert_yaxis()
    ax.grid(alpha=.18, axis="x")


def factorial(root, out):
    lookup = {}
    for panel in PANELS:
        rows = read(root / f"{panel}_factorial_paired.csv")
        lookup[panel] = {(r["stratum"], r["contrast"]): r for r in rows if r["metric"] == "nDCG@10"}

    def models(group, selection):
        return {p: (lambda label, p=p: lookup[p].get((group, selection(label)))) for p in PANELS}

    fig, (left, right) = plt.subplots(1, 2, figsize=(10.4, 4.7), layout="constrained")
    series(left, ("C", "E", "P", "CE", "CP", "EP", "CEP"), models("All", lambda label: f"{label}-U"),
           title="Eight combinations · UniTRec at zero")
    keys = ("C alone", "C given E + P", "E alone", "E given C + P", "P alone", "P given C + E")
    mapped = dict(zip(keys, ("C-U", "C|EP", "E-U", "E|CP", "P-U", "P|CE")))
    series(right, keys, models("All", mapped.get), title="Independent and incremental contributions")
    handles, names = left.get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncol=2, frameon=False)
    fig.suptitle("Factorial ablation of the final CEP weights", fontweight="bold")
    save(fig, out, "factorial_ablation")

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.0), layout="constrained")
    for ax, (group, keys) in zip((left, right), (("Empty", ("P-U",)), ("Non-empty", ("C-U", "E-U", "CE-U", "C x E")))):
        counts = [int(lookup[p][(group, keys[0])]["impressions"]) for p in PANELS]
        series(ax, keys, models(group, lambda label: label),
               title=f"{group} history · {counts[0]:,} Small / {counts[1]:,} Large")
    left.set_ylim(.5, -.5)
    handles, names = left.get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncol=2, frameon=False)
    fig.suptitle("Cold-start gains and Category × Entity interaction", fontweight="bold")
    save(fig, out, "branch_and_interaction")

    fig, axes = plt.subplots(2, 3, figsize=(12.6, 6.6), layout="constrained")
    for ax, (key, title) in zip(axes.flat, (("C-U", "Category alone"), ("E-U", "Entity alone"),
            ("CE-U", "Category + Entity"), ("C|E", "Category given Entity"), ("E|C", "Entity given Category"),
            ("C x E", "Category × Entity interaction"))):
        keys = STRATA[1:]
        series(ax, keys, {p: (lambda label, p=p: lookup[p].get((label, key))) for p in PANELS}, title=title)
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncol=2, frameon=False)
    fig.suptitle("History length and ranking contributions · supplied history before the 50-item cap",
                 fontweight="bold")
    save(fig, out, "history_length")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titleweight": "bold", "svg.fonttype": "none", "svg.hashsalt": "cep-weight-analysis"})
    sensitivity(args.results, args.output)
    factorial(args.results, args.output)


if __name__ == "__main__":
    main()

"""Factorial ablation of the selected CEP weights."""

import argparse
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from weight_analysis import MET, as_metrics, evaluate, evaluation_inputs, read_json, write_csv


def inference(deltas, users, draws, seed):
    """Use shared cluster resamples for all contrasts in one stratum."""
    rng = np.random.default_rng(seed)
    _, cluster = np.unique(users, return_inverse=True)
    counts = np.bincount(cluster)
    flattened = deltas.transpose(1, 0, 2).reshape(len(users), -1)
    totals = np.column_stack([np.bincount(cluster, weights=v) for v in flattened.T])
    observed = totals.sum(axis=0)
    sampled = np.empty((draws, len(observed)))
    exceeded = np.zeros(len(observed), dtype=int)
    for j in range(0, draws, 32):
        size = min(32, draws - j)
        ids = rng.integers(len(counts), size=(size, len(counts)))
        multiplicity = np.array([np.bincount(row, minlength=len(counts)) for row in ids], dtype=float)
        sampled[j:j + size] = (multiplicity @ totals) / (multiplicity @ counts)[:, None]
        signs = rng.integers(2, size=(size, len(counts)), dtype=np.int8).astype(float) * 2 - 1
        exceeded += (np.abs(signs @ totals) >= np.maximum(0, np.abs(observed) - 1e-10)).sum(axis=0)
    ci = np.quantile(sampled, [.025, .975], axis=0).reshape(2, -1, 4)
    p = ((exceeded + 1) / (draws + 1)).reshape(-1, 4)
    corrected = p.copy()
    for i, row in enumerate(p):
        order = np.argsort(row[:3], kind="stable")
        corrected[i, order] = np.minimum(1, np.maximum.accumulate(row[order] * np.arange(3, 0, -1)))
    return (observed / len(users)).reshape(-1, 4), ci, p, corrected, len(counts)


def contrasts():
    models = ("U", "C", "E", "P", "CE", "CP", "EP", "CEP")
    pairs = {f"{m}-U": {m: 1, "U": -1} for m in models if m != "U"}
    pairs.update({f"{m}-CEP": {m: 1, "CEP": -1} for m in models if m != "CEP"})
    for label, m, base in (("C|E", "CE", "E"), ("E|C", "CE", "C"),
                           ("P|CE", "CEP", "CE"), ("C|EP", "CEP", "EP"), ("E|CP", "CEP", "CP")):
        pairs[label] = {m: 1, base: -1}
    pairs["C x E"] = {"CE": 1, "C": -1, "E": -1, "U": 1}
    return pairs


def run(panel, mind, output):
    freeze = read_json(output / "candidate_freeze.json")
    decision = read_json(output / "decision.json")
    data = evaluation_inputs(mind, panel)
    weights = {name: tuple(w if key in name else 0. for key, w in zip("CEP", decision["weights"]))
               for name in ("U", "C", "E", "P", "CE", "CP", "EP", "CEP")}
    values = evaluate(data, weights | {"A": tuple(freeze["A"])})
    del values["A"]
    h = data["history"]
    empty = h == 0
    for a, b in (("U", "C"), ("U", "E"), ("U", "CE"), ("P", "CEP"), ("P", "EP"), ("P", "CP")):
        np.testing.assert_array_equal(values[a][empty], values[b][empty])
    for a, b in (("U", "P"), ("C", "CP"), ("E", "EP"), ("CE", "CEP")):
        np.testing.assert_array_equal(values[a][~empty], values[b][~empty])
    if np.any(empty) and np.any(~empty):
        d = values["CEP"].astype(float) - values["U"]
        np.testing.assert_allclose(d.mean(axis=0),
            (empty.sum() * d[empty].mean(axis=0) + (~empty).sum() * d[~empty].mean(axis=0)) / len(h),
            atol=1e-12, rtol=0)
    masks = {"All": h >= 0, "Empty": empty, "Non-empty": ~empty,
             "1-5": (h > 0) & (h <= 5), "6-10": (h > 5) & (h <= 10),
             "11-20": (h > 10) & (h <= 20), "21-50": (h > 20) & (h <= 50), ">50": h > 50}
    # Empty and H=0 are the same group; the CSV records it once.
    models, comparisons = [], []
    pairs = contrasts()
    history_pairs = ("C-U", "E-U", "CE-U", "C|E", "E|C", "C x E")
    for stratum, mask in masks.items():
        count = int(mask.sum())
        users = data["cluster"][mask]
        group = dict(panel=panel, stratum=stratum, impressions=count, share=count / len(h),
                     users=int(np.unique(users).size))
        for variant, v in values.items():
            models.append(group | {"variant": variant} | as_metrics(v[mask]))
        keys = list(pairs) if stratum in ("All", "Empty", "Non-empty") else list(history_pairs)
        deltas = np.stack([sum(m * values[k][mask].astype(float) for k, m in pairs[label].items()) for label in keys]) * 100
        delta, ci, p, adjusted, _ = inference(deltas, users, freeze["draws"], freeze["seed"])
        for i, label in enumerate(keys):
            for j, metric in enumerate(MET):
                comparisons.append(group | dict(contrast=label, metric=metric, delta_pp=delta[i, j],
                    ci95_low_pp=ci[0, i, j], ci95_high_pp=ci[1, i, j], p_value=p[i, j], adjusted_p=adjusted[i, j]))
        print(f"{panel} {stratum}: {count} impressions", flush=True)
    write_csv(output / f"{panel}_factorial_metrics.csv", models)
    write_csv(output / f"{panel}_factorial_paired.csv", comparisons)
    np.savez_compressed(output / f"{panel}_factorial_evidence.npz", history=h.astype(np.uint16),
                        clusters=data["cluster"].astype(np.uint32), **values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mind-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--panel", choices=("small", "large", "both"), default="both")
    args = parser.parse_args()
    with threadpool_limits(4):
        for panel in ("small", "large") if args.panel == "both" else (args.panel,):
            run(panel, args.mind_dir, args.output)


if __name__ == "__main__":
    main()

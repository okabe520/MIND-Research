"""Evaluate history-dependent population mixtures and the empty-history fallback."""

from shrink_common import *


def key(kind, k):
    return f'{kind}_k{str(k).replace(".","p")}'


def main():
    start = time.perf_counter()
    p = read(O / "protocol.json")
    assert sha(O / "protocol.json") == read(O / "protocol.sha.json")["sha256"]
    assert not (O / "selection.json").exists(), "Selection frozen; do not retune"
    # This is recorded BEFORE any shrinkage result is evaluated; primary protocol stays immutable.
    addendum = dict(
        before_first_new_scoring=True,
        arithmetic=(
            "Float64 mixing and normalization, then FP32 ranking scores to match the "
            "original predictions dtype and NumPy tie-sort implementation."
        ),
        kappa0="Return exact original prediction array, no normalization or division.",
        ties=(
            "Official NumPy argsort on FP32 scores for all model/blend/popularity "
            "methods; random expectation separately identified."
        ),
    )
    save("numerical_definition_before_scoring.json", addendum)
    save(
        "numerical_definition.sha.json",
        dict(sha256=sha(O / "numerical_definition_before_scoring.json")),
    )
    data = read(D / "full_data.json")
    ev = data["events"]["validation"]
    v = np.load(S / "coverage_scores.npz")
    orig = np.load(R / "validation_epoch5.npz")
    s = v["full"]
    f = v["population500"]
    off = v["offsets"]
    assert np.array_equal(s, orig["scores"]) and np.array_equal(off, orig["offsets"])
    H = np.array([sum(h != 0 for h in e["h"]) for e in ev])
    assert H.max() <= 50
    names = ["original", "empty_fallback"] + [
        key(kind, k) for kind in p["variants"] for k in p["kappa_grid"] if k > 0
    ]
    spec = {"original": ("original", 0), "empty_fallback": ("empty_fallback", 0)}
    for kind in p["variants"]:
        for k in p["kappa_grid"]:
            if k > 0:
                spec[key(kind, k)] = (kind, k)
    metrics = {name: np.empty((len(ev), 4), float) for name in names}
    ranking = {name: np.zeros((len(ev), 3), float) for name in names}
    scale = []
    for i, e in enumerate(ev):
        ss = s[off[i] : off[i + 1]]
        ff = f[off[i] : off[i + 1]]
        y = e["labels"]
        base_order = np.argsort(ss)[::-1]
        base_rank = np.empty(len(ss), int)
        base_rank[base_order] = np.arange(1, len(ss) + 1)
        # Each method scores the same complete candidate list before computing metrics.
        for name, (kind, k) in spec.items():
            out = (
                ss
                if kind == "original"
                else (ff if H[i] == 0 else ss)
                if kind == "empty_fallback"
                else mix(ss, ff, int(H[i]), k, kind)
            )
            metrics[name][i] = metric(y, out)
            order = np.argsort(out)[::-1]
            ranks = np.empty(len(ss), int)
            ranks[order] = np.arange(1, len(ss) + 1)
            positive = np.array(y, dtype=bool)
            ranking[name][i] = [
                order[0] != base_order[0],
                np.mean(ranks != base_rank),
                float((ranks[positive] - base_rank[positive]).mean()),
            ]
        stds = float(ss.astype(float).std())
        stdf = float(ff.astype(float).std())
        scale.append(
            dict(
                index=i,
                H=int(H[i]),
                candidates=len(ss),
                s_mean=float(ss.astype(float).mean()),
                f_mean=float(ff.astype(float).mean()),
                s_std=stds,
                f_std=stdf,
                std_ratio=stdf / stds if stds else None,
                s_zero_variance=stds == 0,
                f_zero_variance=stdf == 0,
            )
        )
        if (i + 1) % 5000 == 0:
            print("GRID", i + 1, round(time.perf_counter() - start, 1), flush=True)
    assert np.max(abs(metrics["original"] - orig["metrics"])) < 1e-12
    means = {name: val.mean(0).tolist() for name, val in metrics.items()}
    best = {}
    for kind in p["variants"]:
        candidates = [("original", 0)] + [(key(kind, k), k) for k in p["kappa_grid"] if k > 0]
        winner = max(candidates, key=lambda pair: (means[pair[0]][3], -pair[1]))
        best[kind] = dict(name=winner[0], kappa=winner[1], metrics=means[winner[0]])
    # Selection happens once before bootstrap and BEFORE the independent minority-interest diagnostic.
    finalists = ["original", "empty_fallback", best["raw"]["name"], best["normalized"]["name"]]
    priority = {
        "original": 0,
        "empty_fallback": 1,
        best["raw"]["name"]: 2,
        best["normalized"]["name"]: 3,
    }
    priority["original"] = 0
    priority["empty_fallback"] = 1
    winner = max(finalists, key=lambda n: (means[n][3], -priority[n]))
    selection = dict(
        objective=p["selection"],
        per_variant=best,
        overall=dict(name=winner, metrics=means[winner]),
        all_point_estimates=means,
        frozen_after_single_grid=True,
        no_later_tuning=True,
        selection_before_bootstrap_and_minority=True,
    )
    save("selection.json", selection)
    save("selection.sha.json", dict(sha256=sha(O / "selection.json")))
    np.savez_compressed(O / "grid_metrics.npz", **metrics)
    np.savez_compressed(O / "ranking_changes.npz", **ranking)
    save("method_specifications.json", spec)
    save("score_scale_rows.json", scale)
    selected_names = list(
        dict.fromkeys(["empty_fallback", best["raw"]["name"], best["normalized"]["name"], winner])
    )
    outs = {name: np.empty_like(s) for name in selected_names}
    for i, e in enumerate(ev):
        a, b = off[i : i + 2]
        ss = s[a:b]
        ff = f[a:b]
        for name in selected_names:
            kind, k = spec[name]
            outs[name][a:b] = (
                ss
                if kind == "original"
                else (ff if H[i] == 0 else ss)
                if kind == "empty_fallback"
                else mix(ss, ff, int(H[i]), k, kind)
            )
    np.savez_compressed(O / "selected_scores.npz", **outs, offsets=off, H=H)
    s64 = s.astype(float)
    f64 = f.astype(float)
    summary = dict(
        pooled_candidate_score_quantiles={
            name: np.quantile(x, [0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1]).tolist()
            for name, x in [("s", s64), ("f", f64)]
        },
        pooled_candidate_means=dict(s=float(s64.mean()), f=float(f64.mean())),
        pooled_candidate_stds=dict(s=float(s64.std()), f=float(f64.std())),
        nonempty_within_std_quantiles={
            name: np.quantile(
                [r[name] for r in scale if r["H"] > 0], [0, 0.25, 0.5, 0.75, 1]
            ).tolist()
            for name in ["s_std", "f_std", "std_ratio"]
        },
        zero_variance_counts=dict(
            s=sum(r["s_zero_variance"] for r in scale), f=sum(r["f_zero_variance"] for r in scale)
        ),
    )
    save("score_scale_summary.json", summary)
    save(
        "grid_execution.json",
        dict(
            seconds=time.perf_counter() - start,
            impressions=len(ev),
            empty=int((H == 0).sum()),
            candidate_occurrences=len(s),
            method_count=len(names),
            original_metric_max_error=float(np.max(abs(metrics["original"] - orig["metrics"]))),
            new_model_inferences=0,
            trained_updates=0,
            official_dev_read=False,
        ),
    )
    print("SELECTED", json.dumps(selection["overall"]), flush=True)


if __name__ == "__main__":
    main()

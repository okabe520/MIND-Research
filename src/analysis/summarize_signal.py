"""Aggregate sampled ranking-signal and interest-head diagnostics."""

from signal_common import *


def main():
    p = read(O / "protocol.json")
    rows = read(O / "attribution_rows.json")
    mm = np.load(O / "per_impression_metrics.npz")
    variants = mm.files
    users = np.array([r["user"] for r in rows])
    H = np.array([r["H"] for r in rows])
    DC = np.array([r["D"] for r in rows])
    N = len(rows)

    def group(label, mask):
        mask = np.asarray(mask)
        n = int(mask.sum())
        if n == 0:
            return dict(group=label, n=0)
        names = variants
        values = np.concatenate([mm[k][mask] for k in names], 1)
        deltas = np.concatenate([mm[k][mask] - mm["full"][mask] for k in names], 1)
        intervals = bootstrap(
            np.concatenate([values, deltas], 1), users[mask], reps=p["bootstrap_reps"]
        )
        result = dict(
            group=label,
            n=n,
            users=len(np.unique(users[mask])),
            mean_candidates=float(np.mean([r["C"] for r, m in zip(rows, mask) if m])),
            variants={},
        )
        for j, k in enumerate(names):
            result["variants"][k] = dict(
                metrics=mm[k][mask].mean(0),
                CI=intervals[j * 4 : j * 4 + 4],
                delta_vs_full=(mm[k][mask] - mm["full"][mask]).mean(0),
                delta_CI=intervals[len(names) * 4 + j * 4 : len(names) * 4 + j * 4 + 4],
                within_variance_mean=float(
                    np.mean([r["variance"][k] for r, m in zip(rows, mask) if m])
                ),
                positive_negative_margin_mean=float(
                    np.mean([r["margin"][k] for r, m in zip(rows, mask) if m])
                ),
                spearman_to_full_mean=float(
                    np.mean(
                        [
                            r["spearman_to_full"][k]
                            for r, m in zip(rows, mask)
                            if m and r["spearman_to_full"][k] is not None
                        ]
                    )
                )
                if any(r["spearman_to_full"][k] is not None for r, m in zip(rows, mask) if m)
                else None,
                top1_changed=float(
                    np.mean([r["top1_changed"][k] for r, m in zip(rows, mask) if m])
                ),
                rank_changed_fraction=float(
                    np.mean([r["rank_changed_fraction"][k] for r, m in zip(rows, mask) if m])
                ),
            )
        return result

    masks = [
        ("All", np.ones(N, bool)),
        ("Nonempty", H > 0),
        ("H=0", H == 0),
        ("H=1-5", (H >= 1) & (H <= 5)),
        ("H=6-10", (H >= 6) & (H <= 10)),
        ("H=11-20", (H >= 11) & (H <= 20)),
        ("H=21-49", (H >= 21) & (H < 50)),
        ("H=50", H == 50),
        ("D=0", DC == 0),
        ("D=1", DC == 1),
        ("D=2-3", (DC >= 2) & (DC <= 3)),
        ("D=4-6", (DC >= 4) & (DC <= 6)),
        ("D>=7", DC >= 7),
    ]
    groups = [group(label, mask) for label, mask in masks]
    save("ranking_summary.json", groups)
    # Explicit contrasts in desired direction, paired user resampling.
    contrasts = [
        ("full-minus-population", "full", "population500"),
        ("full-minus-uniform", "full", "uniform"),
        ("category-minus-uniform", "category", "uniform"),
        ("full-minus-category", "full", "category"),
        ("population500-minus-200", "population500", "population200"),
        ("full-minus-mean-interest", "full", "mean_interest"),
    ]
    cc = []
    for label, mask in masks[:3]:
        for name, a, b in contrasts:
            vals = mm[a][mask] - mm[b][mask]
            cc.append(
                dict(
                    group=label,
                    contrast=name,
                    n=int(mask.sum()),
                    delta=vals.mean(0),
                    CI=bootstrap(vals, users[mask], reps=p["bootstrap_reps"]),
                )
            )
    save("paired_contrasts.json", cc)
    # A3 moments and covariance; averages preserve the variance identity.
    moments = []
    for label, mask in masks[:3]:
        rr = [r for r, m in zip(rows, mask) if m]
        moments.append(
            dict(
                group=label,
                n=len(rr),
                uniform_variance=np.mean([r["variance"]["uniform"] for r in rr]),
                attention_variance=np.mean([r["variance"]["attention_residual"] for r in rr]),
                uniform_attention_covariance=np.mean([r["cov_uniform_attention"] for r in rr]),
                full_variance=np.mean([r["variance"]["full"] for r in rr]),
                max_variance_identity_error=max(r["variance_decomposition_error"] for r in rr),
                uniform_margin=np.mean([r["margin"]["uniform"] for r in rr]),
                attention_margin=np.mean([r["margin"]["attention_residual"] for r in rr]),
                full_margin=np.mean([r["margin"]["full"] for r in rr]),
                population_variance=np.mean([r["variance"]["population500"] for r in rr]),
                personal_residual_variance=np.mean(
                    [r["variance"]["personal_residual"] for r in rr]
                ),
                population_personal_covariance=np.mean([r["cov_population_personal"] for r in rr]),
                population_margin=np.mean([r["margin"]["population500"] for r in rr]),
                personal_residual_margin=np.mean([r["margin"]["personal_residual"] for r in rr]),
            )
        )
    save("score_moments.json", moments)
    stab = [
        r["population_stability_spearman"]
        for r in rows
        if r["population_stability_spearman"] is not None
    ]
    pop = np.load(O / "population_scores.npz")
    stability = dict(
        defined_impressions=len(stab),
        within_spearman_mean=float(np.mean(stab)),
        within_spearman_quantiles=np.quantile(stab, [0, 0.05, 0.5, 0.95, 1]),
        absolute_score_difference_quantiles=np.quantile(
            abs(pop["scores200"] - pop["scores500"]), [0.5, 0.95, 1]
        ),
        pool_mean_difference=float(np.mean(pop["scores200"] - pop["scores500"])),
        candidate_pearson=float(np.corrcoef(pop["scores200"], pop["scores500"])[0, 1]),
    )
    save("population_stability.json", stability)
    br = read(O / "logit_rows_final.json")
    keys = [
        k
        for k, v in br[0].items()
        if isinstance(v, (float, int))
        and k not in ["H", "D", "index", "candidate_position"]
        and not isinstance(v, bool)
    ]

    def summaries(rr):
        result = {}
        for k in keys:
            vals = [r[k] for r in rr if r.get(k) is not None]
            result[k] = (
                dict(
                    n=len(vals),
                    mean=float(np.mean(vals)),
                    median=float(np.median(vals)),
                    q25=float(np.quantile(vals, 0.25)),
                    q75=float(np.quantile(vals, 0.75)),
                )
                if vals
                else dict(n=0, mean=None, median=None)
            )
        return result

    bsummary = dict(
        n=len(br),
        H_gt1=summaries([r for r in br if r["H"] > 1]),
        nonempty=summaries(br),
        by_distinct_categories=[
            dict(group=label, statistics=summaries(rr))
            for label, rr in [
                ("D=1", [r for r in br if r["D"] == 1]),
                ("D=2-3", [r for r in br if 2 <= r["D"] <= 3]),
                ("D=4-6", [r for r in br if 4 <= r["D"] <= 6]),
                ("D>=7", [r for r in br if r["D"] >= 7]),
            ]
        ],
    )
    save("logit_summary.json", bsummary)
    if not (O / "trajectory_rows.json").exists():
        print("C_PENDING", flush=True)
        return
    tr = read(O / "trajectory_rows.json")
    ctx = read(O / "trajectory_context.json")
    ts = []
    for epoch in range(6):
        rr = [r for r in tr if r["epoch"] == epoch and not r["empty"]]
        ts.append(dict(epoch=epoch, n=len(rr), context=ctx[epoch], statistics=summaries(rr)))
    save("trajectory_summary.json", ts)
    initial = {r["index"]: r for r in tr if r["epoch"] == 0 and not r["empty"]}
    last = {r["index"]: r for r in tr if r["epoch"] == 5 and not r["empty"]}
    changes = []
    for k in [
        "attention_JS",
        "attention_TV",
        "interest_pair_cosine",
        "centered_interest_cosine",
        "gate_effective_count",
        "effective_history_entropy",
        "interest_score_std",
    ]:
        ii = [i for i in initial if initial[i].get(k) is not None and last[i].get(k) is not None]
        vals = np.array([last[i][k] - initial[i][k] for i in ii])
        changes.append(
            dict(
                measure=k,
                n=len(ii),
                mean_delta=float(vals.mean()),
                CI=bootstrap(vals, [initial[i]["user"] for i in ii], reps=p["bootstrap_reps"])[0],
            )
        )
    save("trajectory_changes.json", changes)
    print("SUMMARIES_DONE", flush=True)


if __name__ == "__main__":
    main()

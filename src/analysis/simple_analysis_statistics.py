"""Compare trained encoders, attention distributions and per-history ranking quality."""

from simple_analysis_common import *


def main():
    start = time.perf_counter()
    assert (O / "prediction_reconstruction.json").exists()
    from scipy.stats import spearmanr

    data = read(D / "full_data.json")
    ev = data["events"]["validation"]
    users = np.array([e["user"] for e in ev])
    H = np.array([len(e["h"]) for e in ev])
    cv = np.load(SIGNAL / "coverage_metrics.npz")
    new = np.load(O / "new_metrics.npz")
    simple = np.load(NEW / "validation_epoch5.npz")
    methods = {
        "original_full": cv["full"],
        "original_category": cv["category"],
        "simplified_learned": simple["metrics"],
        "simplified_lambda0": new["simplified_lambda0"],
        "original_category_simple_lambda": new["original_category_simple_lambda"],
    }
    pairs = [
        ("full_minus_simplified", "original_full", "simplified_learned"),
        ("full_minus_original_category", "original_full", "original_category"),
        ("original_category_minus_simplified", "original_category", "simplified_learned"),
        ("learned_minus_lambda0", "simplified_learned", "simplified_lambda0"),
        (
            "common_matcher_representation_difference",
            "original_category_simple_lambda",
            "simplified_learned",
        ),
        (
            "original_lambda_operator_difference",
            "original_category",
            "original_category_simple_lambda",
        ),
    ]
    contrasts = np.concatenate([methods[a] - methods[b] for _, a, b in pairs], 1)
    cis = boot(contrasts, users)
    results = {}
    for j, (name, a, b) in enumerate(pairs):
        results[name] = dict(
            a=a, b=b, delta=(methods[a] - methods[b]).mean(0), CI95=cis[4 * j : 4 * j + 4]
        )
    total = results["full_minus_simplified"]["delta"][3]
    part = results["common_matcher_representation_difference"]["delta"][3]
    results["arithmetic_decomposition"] = dict(
        total_ndcg_gap=total,
        final_scoring_removal=results["full_minus_original_category"]["delta"][3],
        lambda_plus_operator_roundoff=results["original_lambda_operator_difference"]["delta"][3],
        common_matcher_BERT_association=part,
        association_fraction_point_only=part / total,
        not_causal_and_not_variance_explained=True,
    )
    for k in methods:
        assert methods[k].shape == (30270, 4)
    save(
        "main_results.json",
        dict(
            metric_order=["AUC", "MRR", "nDCG5", "nDCG10"],
            methods={k: v.mean(0) for k, v in methods.items()},
            contrasts=results,
            impressions=len(ev),
            users=len(set(users)),
            bootstrap_reps=1500,
            bootstrap_seed=7402026,
        ),
    )
    curves = read(O / "training_curves.json")
    epochgaps = []
    ec = []
    for i in range(1, 6):
        old = np.load(OLD / f"validation_epoch{i}.npz")["metrics"]
        sim = np.load(NEW / f"validation_epoch{i}.npz")["metrics"]
        delta = old - sim
        ec.append(delta[:, [0, 3]])
        epochgaps.append(
            dict(epoch=i, original=old.mean(0), simplified=sim.mean(0), gap=delta.mean(0))
        )
    ci = boot(np.concatenate(ec, 1), users)
    for j, row in enumerate(epochgaps):
        row["gap_AUC_ndcg_CI95"] = ci[j * 2 : j * 2 + 2]
    save("epoch_comparison.json", epochgaps)
    # Candidate-occurrence weighted summaries of historical attention.
    att = np.load(O / "attention_rows.npz")["rows"]
    cat = np.load(D / "news_category.npy")
    Dcount = np.array([len(set(cat[e["h"]])) for e in ev])
    quantiles = [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]
    summaries = {}
    for name, mask in [
        ("all_nonempty", att[:, 2] > 0),
        ("H1", att[:, 2] == 1),
        ("history_multiple_categories", Dcount[att[:, 0].astype(int)] > 1),
    ]:
        a = att[mask]
        counts = a[:, 3].astype(int)
        means = {}
        quant = {}
        for j, label in enumerate(
            [
                "entropy",
                "effective_H_ratio",
                "TV_uniform",
                "max_weight_over_uniform",
                "same_category_mass",
                "uniform_same_category_mass",
            ],
            4,
        ):
            means[label] = float(np.average(a[:, j], weights=counts))
            quant[label] = np.quantile(np.repeat(a[:, j], counts), quantiles).tolist()
        summaries[name] = dict(
            candidate_occurrences=int(counts.sum()),
            impressions=int(len(np.unique(a[:, 0]))),
            weighted_means=means,
            quantile_levels=quantiles,
            weighted_quantiles=quant,
            same_category_mass_lift=float(np.average(a[:, 8] - a[:, 9], weights=counts)),
        )
    hist = read(O / "attention_weight_histograms.json")
    hist["relative_fractions"] = (
        np.array(hist["relative_counts"]) / sum(hist["relative_counts"])
    ).tolist()
    hist["absolute_fractions"] = (
        np.array(hist["absolute_counts"]) / sum(hist["absolute_counts"])
    ).tolist()
    save(
        "attention_summary.json",
        dict(
            groups=summaries,
            historical_pair_histogram=hist,
            H_empty=int((H == 0).sum()),
            note=(
                "All_nonempty summaries weighted by candidate occurrence. H1 and "
                "single-category histories give exactly uniform attention irrespective of "
                "lambda."
            ),
        ),
    )
    # Fixed512 article geometry, with invariant centered linear CKA and paired-neighbor comparisons.
    r = np.load(O / "representation_sample.npz")
    X = r["original"].astype(float)
    Y = r["simplified"].astype(float)
    normx = np.linalg.norm(X, axis=1)
    normy = np.linalg.norm(Y, axis=1)
    xn = X / normx[:, None]
    yn = Y / normy[:, None]
    K = xn @ xn.T
    L = yn @ yn.T
    tri = np.triu_indices(len(X), 1)

    def centered(M):
        return M - M.mean(0)[None, :] - M.mean(1)[:, None] + M.mean()

    a = centered(X @ X.T)
    b = centered(Y @ Y.T)
    cka = float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))
    np.fill_diagonal(K, -np.inf)
    np.fill_diagonal(L, -np.inf)
    ix = np.argsort(K, axis=1)[:, -10:]
    iy = np.argsort(L, axis=1)[:, -10:]
    jaccard = np.array([len(set(a) & set(b)) / len(set(a) | set(b)) for a, b in zip(ix, iy)])
    geometry = dict(
        news=512,
        sample_seed=20261026,
        within_article_cross_encoder_cosine_quantiles=np.quantile((xn * yn).sum(1), quantiles),
        quantile_levels=quantiles,
        original_norm_quantiles=np.quantile(normx, quantiles),
        simplified_norm_quantiles=np.quantile(normy, quantiles),
        centered_linear_CKA=cka,
        pairwise_cosine_structure_Pearson=float(np.corrcoef(K[tri], L[tri])[0, 1]),
        pairwise_cosine_structure_Spearman=float(spearmanr(K[tri], L[tri]).statistic),
        pairwise_dot_structure_Pearson=float(np.corrcoef((X @ X.T)[tri], (Y @ Y.T)[tri])[0, 1]),
        mean_neighbor10_Jaccard=float(jaccard.mean()),
        neighbor10_Jaccard_quantiles=np.quantile(jaccard, quantiles),
        interpretation=(
            "Geometry difference describes features, not standalone proof of which "
            "geometry is better or a causal training-component attribution."
        ),
    )
    save("representation_geometry.json", geometry)
    # Per-impression tables are preserved for independent pairing and recalculation.
    np.savez_compressed(O / "analysis_metric_arrays.npz", **methods, users=users, H=H)
    assert sha(O / "protocol.json") == read(O / "protocol.sha.json")["sha256"]
    save(
        "statistics_execution.json",
        dict(
            seconds=time.perf_counter() - start,
            bootstrap_unit="paired user cluster, impression macro estimates",
            conditional_on_fixed_checkpoints=True,
            no_training=True,
            no_tuning=True,
        ),
    )
    print("STATISTICS_COMPLETE", results["arithmetic_decomposition"], flush=True)


if __name__ == "__main__":
    main()

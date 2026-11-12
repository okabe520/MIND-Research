"""History/category error associations, clustered intervals and scoring comparisons."""

from project_paths import resolve as _project_path
import os
import sys
import json
from pathlib import Path

O = Path(_project_path("assets/audit"))
sys.path.insert(0, _project_path("assets/frozen/deps"))
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))


def save(n, x):
    (O / n).write_text(
        json.dumps(
            x,
            ensure_ascii=False,
            indent=2,
            default=lambda v: v.item() if isinstance(v, np.generic) else v.tolist(),
        ),
        encoding="utf-8",
    )


def fit_cluster(X, y, u, names, logistic=False):
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    _, ix = np.unique(u, return_inverse=True)
    if logistic:

        def fun(b):
            z = X @ b
            return np.sum(np.logaddexp(0, z) - y * z), X.T @ (expit(z) - y)

        f = minimize(
            fun,
            np.zeros(X.shape[1]),
            jac=True,
            method="BFGS",
            options={"maxiter": 250, "gtol": 1e-5},
        )
        b = f.x
        p = expit(X @ b)
        bread = np.linalg.pinv(X.T @ (p[:, None] * (1 - p[:, None]) * X))
        res = y - p
        converged = bool(f.success or np.linalg.norm(f.jac) < 1e-3)
    else:
        b = np.linalg.lstsq(X, y, rcond=None)[0]
        res = y - X @ b
        bread = np.linalg.pinv(X.T @ X)
        converged = True
    scores = np.zeros((ix.max() + 1, X.shape[1]))
    np.add.at(scores, ix, X * res[:, None])
    cov = bread @ (scores.T @ scores) @ bread
    cov *= len(scores) / (len(scores) - 1) * (len(y) - 1) / (len(y) - len(b))
    se = np.sqrt(np.maximum(0, np.diag(cov)))
    return dict(
        n=len(y),
        user_clusters=len(scores),
        converged=converged,
        terms=[
            dict(
                term=k,
                coef=float(bb),
                se=float(s),
                CI=[float(bb - 1.96 * s), float(bb + 1.96 * s)],
                odds_ratio=float(np.exp(bb)) if logistic else None,
                OR_CI=np.exp([bb - 1.96 * s, bb + 1.96 * s]).tolist() if logistic else None,
            )
            for k, bb, s in zip(names, b, se)
        ],
    )


def boot_delta(vals, users, B=1200):
    _, ix = np.unique(users, return_inverse=True)
    rng = np.random.default_rng(35025)
    su = np.bincount(ix, weights=vals)
    nu = np.bincount(ix)
    dr = rng.integers(len(su), size=(B, len(su)))
    return np.quantile(su[dr].sum(1) / nu[dr].sum(1), [0.025, 0.975]).tolist()


def main():
    pos = read(O / "positive_diagnostics.json")
    imp = read(O / "impression_diagnostics.json")
    cats = sorted({p["category"] for p in pos})
    catbase = "news"
    cats.remove(catbase)
    pp = [p for p in pos if p["H"] > 0]
    names = [
        "intercept",
        "category_seen",
        "dominant_category",
        "log_candidates",
        "log_positives",
        "log_history",
    ] + [f"category_{c}" for c in cats]
    X = [
        [
            1,
            int(p["history_category_seen"]),
            int(p["dominant_category"]),
            np.log(p["C"]),
            np.log(p["P"]),
            np.log(p["H"]),
        ]
        + [int(p["category"] == c) for c in cats]
        for p in pp
    ]
    logits = fit_cluster(X, [p["rank"] <= 10 for p in pp], [p["user"] for p in pp], names, True)
    rows = [r for r in imp if r["H"] > 0]
    X = []
    for r in rows:
        X.append(
            [
                1,
                int(1 <= r["H"] <= 5),
                int(11 <= r["H"] <= 20),
                int(21 <= r["H"] <= 49),
                int(r["H"] == 50),
                np.log(r["C"]),
                np.log(r["P"]),
            ]
        )
    ols = fit_cluster(
        X,
        [r["ndcg10"] for r in rows],
        [r["user"] for r in rows],
        ["intercept_H6_10", "H1_5", "H11_20", "H21_49", "H50", "log_candidates", "log_positives"],
    )
    save(
        "adjusted_associations.json",
        dict(
            clicked_candidate_recall_logistic=logits,
            impression_ndcg_OLS=ols,
            interpretation=(
                "Exploratory conditional associations only; user-cluster sandwich CIs, not "
                "causal effects; no multiple-testing correction"
            ),
        ),
    )
    # Same internal validation, same complete candidate layout; recompute frozen score metrics under current official tie convention.
    from miner_post_audit import metric

    data = read(_project_path("assets/frozen/full_data.json"))
    events = data["events"]["validation"]
    from project_paths import best_predictions
    current = np.load(best_predictions(Path(_project_path("assets/fullbert_run"))))["metrics"]
    frozen = []
    for seed in [20261023, 20261024, 20261025]:
        path = Path(_project_path("assets/frozen/runs")) / f"32_pair_s{seed}_validation.npz"
        if not path.exists():
            continue
        p = np.load(path)
        print("FROZEN_NPZ", seed, p.files, flush=True)
        scores = p["flat_scores"]
        offset = p["offsets"]
        assert np.array_equal(np.diff(offset), [len(e["c"]) for e in events])
        vals = np.array(
            [metric(e["labels"], scores[a:b]) for e, a, b in zip(events, offset[:-1], offset[1:])]
        )
        frozen.append(vals)
        print("FROZEN", seed, vals.mean(0), flush=True)
    if frozen:
        fm = np.mean(frozen, axis=0)
        delta = current[:, 3] - fm[:, 3]
        save(
            "frozen_comparison.json",
            dict(
                full_metrics=current.mean(0),
                frozen_per_seed=[f.mean(0) for f in frozen],
                frozen_mean=fm.mean(0),
                paired_ndcg10_difference=float(delta.mean()),
                user_cluster_95CI=boot_delta(delta, [e["user"] for e in events]),
                tie_handling=(
                    "All frozen scores rescored with current official argsort convention; "
                    "preexisting reported frozen tie-expectation metrics retained separately"
                ),
                protocol_confounders=[
                    "BERT frozen vs tuned",
                    "pair vs paper regularization",
                    "learning_rate 2e-4 vs 2e-5",
                    "early_stopping vs exactly five epochs",
                    "three frozen seeds vs one full seed",
                ],
            ),
        )
    else:
        save("frozen_comparison.json", dict(available=False, reason="Run the optional frozen Dynamic K matrix for a frozen-versus-tuned comparison."))
    if not (O / "mechanism_rows.json").exists():
        print("MECHANISM_PENDING")
        return
    mr = read(O / "mechanism_rows.json")
    mm = read(O / "mechanism_metrics.json")
    clicked = [r for r in mr if r["clicked"]]

    def summaries(rr):
        keys = [
            "offdiag_cosine",
            "direction_participation_rank",
            "attention_JS",
            "gate_effective",
            "max_gate",
            "score_std_heads",
            "max_score_head_gate",
            "gate_score_correlation",
            "max_history_cosine",
            "best_cosine_history_attention",
            "head_range",
        ]
        return {
            k: dict(
                median=float(np.median([r[k] for r in rr if r[k] is not None])),
                q25=float(np.quantile([r[k] for r in rr if r[k] is not None], 0.25)),
                q75=float(np.quantile([r[k] for r in rr if r[k] is not None], 0.75)),
            )
            for k in keys
        }

    allsummary = dict(
        clicked=summaries(clicked),
        missed=summaries([r for r in clicked if r["rank"] > 10]),
        hit=summaries([r for r in clicked if r["rank"] <= 10]),
    )
    allsummary["clicked_count"] = len(clicked)
    allsummary["missed_count"] = sum(r["rank"] > 10 for r in clicked)
    for key in ["mean_diagnostic", "max_diagnostic"]:
        delta = np.array([r[key][3] - r["actual"][3] for r in mm])
        allsummary[key] = dict(
            ndcg10=np.mean([r[key][3] for r in mm]),
            actual=np.mean([r["actual"][3] for r in mm]),
            delta=float(delta.mean()),
            CI=boot_delta(delta, [r["user"] for r in mm]),
        )
    allsummary["norm_correlation_median"] = float(
        np.median(
            [r["score_norm_correlation"] for r in mm if r["score_norm_correlation"] is not None]
        )
    )
    # High history-cosine is only a semantic proxy; define top quartile before looking at ranks.
    cutoff = np.quantile([r["max_history_cosine"] for r in clicked], 0.75)
    high = [r for r in clicked if r["max_history_cosine"] >= cutoff]
    allsummary["high_similarity"] = dict(
        cutoff=float(cutoff),
        count=len(high),
        missed_count=sum(r["rank"] > 10 for r in high),
        missed_fraction=float(np.mean([r["rank"] > 10 for r in high])),
        median_best_history_attention=float(
            np.median([r["best_cosine_history_attention"] for r in high])
        ),
        median_uniform_attention=float(np.median([1 / r["H"] for r in high])),
    )
    allsummary["history_mechanisms"] = [
        dict(group=label, n=len(rr), **summaries(rr))
        for label, rr in [
            ("H1_5", [r for r in clicked if r["H"] <= 5]),
            ("H6_20", [r for r in clicked if 6 <= r["H"] <= 20]),
            ("H21_50", [r for r in clicked if r["H"] >= 21]),
        ]
    ]
    # A representable high individual score being downweighted is not proof gate should select max.
    allsummary["positive_gate_gap"] = dict(
        median=float(np.median([r["max_interest_score"] - r["score"] for r in clicked])),
        fraction_gate_on_best_score_head_below_uniform=float(
            np.mean([r["max_score_head_gate"] < 1 / 32 for r in clicked])
        ),
    )
    save("mechanism_summary.json", allsummary)
    print("STATS_DONE", flush=True)


if __name__ == "__main__":
    main()

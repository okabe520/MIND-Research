"""Compare allocation policies with paired seed and user-cluster statistics."""

import json
import time
import hashlib
import csv
import collections
import zipfile
import sys
import math
from pathlib import Path
from structural_core import *

sys.stdout.reconfigure(encoding="utf-8")
REPORT = Path(__file__).resolve().parent


def load():
    cfg = json.loads((NEW / "configuration.json").read_text())
    rr = json.loads((NEW / "summary.json").read_text())
    assert len(rr) == len(cfg["schedule"]), (len(rr), len(cfg["schedule"]))
    return cfg, rr


def grouped_ci(d, users, level=0.95, repeats=2000):
    """Paired impressions, resample users and independently seeds; preserve macro-impression target."""
    d = np.asarray(d)
    valid = np.isfinite(d).all(0)
    d = d[:, valid]
    u = np.asarray(users)[valid]
    ids, ui = np.unique(u, return_inverse=True)
    n = len(ids)
    ss = np.stack([np.bincount(ui, weights=row, minlength=n) for row in d])
    cc = np.bincount(ui, minlength=n)
    rng = np.random.default_rng(91261024)
    boot = []
    cluster = []
    for _ in range(repeats):
        si = rng.integers(len(d), size=len(d))
        uu = rng.integers(n, size=n)
        boot.append(ss[si].mean(0)[uu].sum() / cc[uu].sum())
        cluster.append(ss.mean(0)[uu].sum() / cc[uu].sum())
    a = (1 - level) / 2
    return dict(
        hierarchical=np.quantile(boot, [a, 1 - a]).tolist(),
        user_cluster=np.quantile(cluster, [a, 1 - a]).tolist(),
        users=n,
        impressions=int(valid.sum()),
        bootstrap_repeats=repeats,
    )


def analyze():
    cfg, rr = load()
    data = json.loads((OLD / "full_data.json").read_text())
    ev = data["events"]["validation"]
    users = [e["user"] for e in ev]
    lookup = {(r["architecture"], str(r["mode"]), r["regularization"], r["seed"]): r for r in rr}
    arrays = {
        r["name"]: np.load(NEW / "runs" / (r["name"] + "_validation.npz"))["metrics"] for r in rr
    }
    models = []
    for arch, mode, reg in sorted(
        {(r["architecture"], str(r["mode"]), r["regularization"]) for r in rr}
    ):
        rows = [
            r
            for r in rr
            if (r["architecture"], str(r["mode"]), r["regularization"]) == (arch, mode, reg)
        ]
        mm = np.array([r["metrics"] for r in rows])
        models.append(
            dict(
                architecture=arch,
                mode=mode,
                regularization=reg,
                seeds=[r["seed"] for r in rows],
                metrics_mean=mm.mean(0).tolist(),
                metrics_seed_sd=mm.std(0, ddof=1).tolist() if len(mm) > 1 else None,
                mean_k=rows[0]["mean_k"],
                training_seconds=[r["training_seconds"] for r in rows],
                inference_seconds=[r["inference_median_seconds"] for r in rows],
                best_epochs=[r["best_epoch"] for r in rows],
                last_epoch_still_improving=[
                    r.get("last_epoch_still_improving", r["best_epoch"] == 5) for r in rows
                ],
                reused_runs=sum(r.get("reused", False) for r in rows),
            )
        )
    fixed = [
        m
        for m in models
        if m["architecture"] == "reconstruct"
        and m["regularization"] == "pair"
        and m["mode"].isdigit()
    ]
    best = max(fixed, key=lambda x: (x["metrics_mean"][3], -int(x["mode"])))["mode"]
    original = max(
        [m for m in models if m["architecture"] == "original"],
        key=lambda x: (x["metrics_mean"][3], -int(x["mode"])),
    )["mode"]
    near = str(
        math.floor(
            json.loads((NEW / "allocation_record.json").read_text())["train"]["policies"]["090"][
                "mean_k"
            ]
        )
    )
    if (NEW / "REFERENCE_SELECTION_LOCK.json").exists():
        chosen = json.loads((NEW / "REFERENCE_SELECTION_LOCK.json").read_text())
        assert (
            best == chosen["best_reconstruction_fixed_K"]
            and original == chosen["best_original_fixed_K"]
            and near == chosen["near_mean_K"]
        )
    comparisons = [
        (
            "Claim2: adaptive - best fixed",
            ("reconstruct", "adaptive090", "pair"),
            ("reconstruct", best, "pair"),
            True,
        ),
        (
            "Claim3: adaptive - matched shuffle",
            ("reconstruct", "adaptive090", "pair"),
            ("reconstruct", "shuffle090", "pair"),
            True,
        ),
        (
            "Architecture reference only: best reconstruct fixed - best original",
            ("reconstruct", best, "pair"),
            ("original", original, "pair"),
            False,
        ),
        (
            "Overall reference: adaptive - best original",
            ("reconstruct", "adaptive090", "pair"),
            ("original", original, "pair"),
            False,
        ),
        (
            "adaptive - length",
            ("reconstruct", "adaptive090", "pair"),
            ("reconstruct", "length", "pair"),
            False,
        ),
        (
            "adaptive - floor mean",
            ("reconstruct", "adaptive090", "pair"),
            ("reconstruct", near, "pair"),
            False,
        ),
        (
            "none: adaptive - floor mean",
            ("reconstruct", "adaptive090", "none"),
            ("reconstruct", near, "none"),
            False,
        ),
        (
            "none: adaptive - shuffle",
            ("reconstruct", "adaptive090", "none"),
            ("reconstruct", "shuffle090", "none"),
            False,
        ),
    ]
    pairs = []
    grouped = []
    H = np.array([len(e["h"]) for e in ev])
    masks = {
        "empty": H == 0,
        "H1_5": (H >= 1) & (H <= 5),
        "H6_20": (H >= 6) & (H <= 20),
        "H21_50": H >= 21,
    }
    for title, a, b, primary in comparisons:
        aa = [lookup[(*a, s)] for s in cfg["seeds"]]
        bb = [lookup[(*b, s)] for s in cfg["seeds"]]
        diff = np.array([arrays[x["name"]][:, 3] - arrays[y["name"]][:, 3] for x, y in zip(aa, bb)])
        per = np.nanmean(diff, axis=1)
        ci = grouped_ci(diff, users)
        fam = grouped_ci(diff, users, 0.975) if primary else None
        pairs.append(
            dict(
                comparison=title,
                a=a,
                b=b,
                primary=primary,
                mean_delta=float(np.nanmean(diff)),
                seed_deltas=per.tolist(),
                seed_delta_sd=float(per.std(ddof=1)),
                ci95=ci,
                family_ci975=fam,
                positive_in_all_seeds=bool(np.all(per > 0)),
                practical_threshold=0.001,
                exceeds_practical_threshold=float(np.nanmean(diff)) >= 0.001,
                metric_deltas=(
                    np.nanmean(
                        np.array([arrays[x["name"]] - arrays[y["name"]] for x, y in zip(aa, bb)]),
                        axis=(0, 1),
                    )
                ).tolist(),
            )
        )
        for name, mask in masks.items():
            grouped.append(
                dict(
                    comparison=title,
                    group=name,
                    n=int(mask.sum()),
                    seed_deltas=np.nanmean(diff[:, mask], axis=1).tolist(),
                )
            )
    interactions = []
    for control in ["shuffle090", near]:
        per_reg = {}
        for reg in ["pair", "none"]:
            per_reg[reg] = np.array(
                [
                    arrays[lookup[("reconstruct", "adaptive090", reg, s)]["name"]][:, 3]
                    - arrays[lookup[("reconstruct", control, reg, s)]["name"]][:, 3]
                    for s in cfg["seeds"]
                ]
            )
        dd = per_reg["none"] - per_reg["pair"]
        interactions.append(
            dict(
                control=control,
                definition="(adaptive-control)_none - (adaptive-control)_pair",
                mean_delta=float(np.nanmean(dd)),
                seed_deltas=np.nanmean(dd, axis=1).tolist(),
                ci95=grouped_ci(dd, users),
                scope=(
                    "Exploratory trained-model regularization interaction; not a primary "
                    "comparison or independent effect of the cosine formula"
                ),
            )
        )
    allocation = json.loads((NEW / "allocation_record.json").read_text())
    ka = np.load(NEW / "validation_allocations.npz")
    k = ka["adaptive090"]
    sh = ka["shuffle090"]
    hl = ka["length"]
    byh = {h: k[H == h].mean() for h in np.unique(H)}
    residual = k - np.array([byh[h] for h in H])
    relspread = float(np.std(residual))
    allocdiag = dict(
        mean_abs_shuffle_change=float(np.mean(np.abs(k - sh))),
        mean_abs_length_difference=float(np.mean(np.abs(k - hl))),
        within_H_K_sd=relspread,
        H_K_correlation=float(np.corrcoef(H, k)[0, 1]),
        validation_shuffle_change_fraction=float(np.mean(k != sh)),
        shuffle_exceeds_selector_numerical_rank_nonempty_fraction=float(
            np.mean((sh > (ka["singular_values"] > 0).sum(1))[H > 0])
        ),
        note=(
            "Null preserves H and candidate-count conditioning; cannot isolate H-mediated"
            " capacity effects."
        ),
    )
    result = dict(
        best_reconstruction_fixed_K=best,
        best_original_fixed_K=original,
        near_mean_K=near,
        models=models,
        comparisons=pairs,
        allocation_diagnostics=allocdiag,
        history_groups=grouped,
        regularization_interactions=interactions,
        statistical_limit=(
            "All comparisons use previously available internal validation; no independent"
            " untouched evaluation set. CIs conditional on selected configurations; do "
            "not account for fixed-catalogue selection or repeated research on these "
            "data."
        ),
    )
    (NEW / "analysis.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    # Freeze all run identities before diagnostics; diagnostics never select training policies.
    lock = {
        r["name"]: hashlib.sha256((NEW / "runs" / (r["name"] + ".pt")).read_bytes()).hexdigest()
        for r in rr
    }
    lp = NEW / "TRAINING_COMPLETE_LOCK.json"
    if lp.exists():
        previous = json.loads(lp.read_text())
        assert previous["checkpoints"] == lock
        assert (
            previous["configuration_sha256"]
            == hashlib.sha256((NEW / "configuration.json").read_bytes()).hexdigest()
        )
    else:
        lp.write_text(
            json.dumps(
                dict(
                    checkpoints=lock,
                    configuration_sha256=hashlib.sha256(
                        (NEW / "configuration.json").read_bytes()
                    ).hexdigest(),
                    note="All predefined training runs finished. No official dev opened for this experiment.",
                ),
                indent=2,
            )
        )
    print(
        "ANALYSIS_COMPLETE",
        best,
        original,
        [(p["comparison"], p["mean_delta"]) for p in pairs],
        flush=True,
    )
    return result


if __name__ == "__main__":
    analyze()

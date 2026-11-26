"""Train-only weight search and fixed-protocol evaluation for UniTRec-CEP."""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from cep import check_archive, configuration, metadata, popularity, read_rows, signals
from evaluation import MET, blocks, metrics, paired_stats, ranked, z

A = (0.05, 0.05, 0.15)
GRID_CE = sorted(set(np.arange(41).round().astype(int) / 100) | {.025, .075, .45, .5, .6, .75, 1., 1.5, 2., 4., 8.})
GRID_P = sorted(set(np.arange(101).round().astype(int) / 100) | {.025, .075, 1.25, 1.5, 2., 3., 4., 8.})


def load(path):
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive.items())


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def write_json(path, value):
    with path.open("x", encoding="utf8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def write_csv(path, rows):
    with path.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def validation_inputs(train, predictions):
    cfg = configuration()
    check_archive(train, cfg)
    news = metadata(train)
    holdout, daily = [], {}
    for i, row in enumerate(read_rows(train)):
        _, _, time, _, candidates = row
        if i % 100 > 95 and len(holdout) < 2500:
            holdout.append(row)
        else:
            day = time // 86400 + 1
            daily.setdefault(day, Counter()).update(item for item, label in candidates if label == "1")
    assert len(holdout) == 2500
    counters = {}
    for day in sorted({row[2] // 86400 + 1 for row in holdout}):
        eligible = [d for d in daily if d <= day - 2]
        counters[day] = sum((daily[d] for d in sorted(eligible)), Counter()), bool(eligible)
    ys, branch, ordinal, feature, history, days, users, available, offset = [], [], [], [], [], [], [], [], [0]
    with predictions.open(encoding="utf8") as stream:
        for j, (row, line) in enumerate(zip(holdout, stream, strict=True), 1):
            _, user, time, clicks, pairs = row
            observed = json.loads(line)
            labels = [int(y) for _, y in pairs]
            assert (observed["impression_id"], observed["user_id"], observed["candidates"], observed["labels"]) == (
                j, user, [item for item, _ in pairs], labels)
            day = time // 86400 + 1
            counts, legal = counters[day]
            feature.append(signals(row, news, counts, cfg["history_limit"]))
            ys.extend(labels)
            branch.append(np.asarray([observed["ppl"], observed["discriminative"]], dtype=np.float32))
            ordinal.extend(observed["ranks"])
            history.append(len(clicks))
            days.append(day)
            users.append(user)
            available.append(legal)
            offset.append(offset[-1] + len(labels))
    _, clusters = np.unique(users, return_inverse=True)
    return dict(offset=np.asarray(offset), y=np.asarray(ys, np.uint8), scores=np.concatenate(branch, axis=1),
                ordinal=np.asarray(ordinal, np.uint16), signals=np.concatenate(feature, axis=1),
                history=np.asarray(history), days=np.asarray(days), cluster=clusters, available=np.asarray(available))


def standardized(data, ix, mask, ii):
    return z(data["scores"][:, ii].sum(axis=0), mask), tuple(z(s, mask) for s in data["signals"][:, ii])


def score_grid(data, grid, branch):
    out = np.empty((len(grid), len(data["history"]), 4), dtype=np.float32)
    for ix, mask, ii in blocks(data):
        base, (category, entity, pop) = standardized(data, ix, mask, ii)
        original = data["ordinal"][ii]
        labels = data["y"][ii].astype(bool) & mask
        for j, (c, e, p) in enumerate(grid):
            use = (data["history"][ix] != 0) if branch == "CE" else (
                (data["history"][ix] == 0) & data["available"][ix])
            if (c or e or p) and np.any(use):
                score = base.copy()
                if branch == "CE":
                    score += c * category
                    score += e * entity
                else:
                    score += p * pop
                rank = np.where(use[:, None], ranked(score, mask), original)
            else:
                rank = original
            out[j, ix] = metrics(labels, rank, mask)
    return out


def best(s, indices):
    return int(np.argmax(s[:, indices, 3].mean(axis=1, dtype=float)))


def as_metrics(v):
    return dict(zip(MET, (v.mean(axis=0, dtype=float) * 100).tolist()))


def search(data, output):
    historical = load(PROJECT / "experiments/selection/per_impression_metrics_gapfull.npz")
    for k, value in (("days", data["days"]), ("users", data["cluster"])):
        np.testing.assert_array_equal(historical[k], value)
    grid = [
        sorted([(float(c), float(e), 0.) for c, e in product(GRID_CE, repeat=2)],
               key=lambda w: ((w[0] - A[0])**2 + (w[1] - A[1])**2, w)),
        sorted([(0., 0., float(p)) for p in GRID_P], key=lambda w: (abs(w[2] - A[2]), w)),
    ]
    hot, cold = [score_grid(data, g, b) for g, b in zip(grid, ("CE", "P"))]
    a = hot[0].copy()
    empty = data["history"] == 0
    a[empty] = cold[0, empty]
    old = np.flatnonzero(historical["trial_ids"] == "combo_category_entity_1.0__locked_H0_original_popularity")
    assert len(old) == 1
    np.testing.assert_array_equal(a, historical["values"][old[0]])
    base = hot[grid[0].index((0., 0., 0.))]
    np.testing.assert_array_equal(base, cold[grid[1].index((0., 0., 0.))])
    b_indices = [best(v, np.ones(len(a), dtype=bool)) for v in (hot, cold)]

    def combine(i, j):
        result = hot[i].copy()
        result[empty] = cold[j, empty]
        return result

    bi, bj = b_indices
    b = combine(bi, bj)
    weights = (*grid[0][bi][:2], grid[1][bj][2])
    days, users = data["days"], data["cluster"]
    outer_preds = np.empty_like(a)
    folds = []
    for day in np.unique(days):
        outer = days == day
        inner = ~outer & ~np.isin(users, users[outer])
        i, j = (best(v, inner) for v in (hot, cold))
        outer_preds[outer] = combine(i, j)[outer]
        folds.append(dict(day=int(day), outer_impressions=int(outer.sum()), inner_impressions=int(inner.sum()),
                          empty_eligible_inner=int((empty & data["available"] & inner).sum()),
                          category=grid[0][i][0], entity=grid[0][i][1], popularity=grid[1][j][2],
                          **{f"outer_{k}": v for k, v in as_metrics(outer_preds[outer]).items()},
                          delta_vs_a_ndcg10_pp=float((outer_preds[outer, 3].astype(float) - a[outer, 3]).mean() * 100)))
    for name, g, v, branch in (("category_entity", grid[0], hot, ~empty),
                                ("popularity", grid[1], cold, empty & data["available"])):
        rows = []
        baseline = as_metrics(base[branch])
        for x, values in zip(g, v):
            metrics_all = as_metrics(values)
            metrics_branch = as_metrics(values[branch])
            rows.append(dict(category=x[0], entity=x[1], popularity=x[2],
                             **{f"all_{k}": q for k, q in metrics_all.items()},
                             **{f"branch_{k}": q for k, q in metrics_branch.items()},
                             all_ndcg10_delta_pp=metrics_all["nDCG@10"] - as_metrics(base)["nDCG@10"],
                             branch_ndcg10_delta_pp=metrics_branch["nDCG@10"] - baseline["nDCG@10"]))
        write_csv(output / f"{name}_surface.csv", rows)
    write_csv(output / "date_outer.csv", folds)
    availability = dict(nonempty=int((~empty).sum()), empty=int(empty.sum()),
                        eligible_empty=int((empty & data["available"]).sum()))
    score = dict(a=as_metrics(a), b=as_metrics(b), date_outer=as_metrics(outer_preds), unitrec=as_metrics(base),
                 impressions=len(a), users=int(np.unique(users).size), grid_sizes=list(map(len, grid)),
                 availability=availability, historical_a_exact=True)
    write_json(output / "train_summary.json", score)
    frozen = dict(created_utc=datetime.now(timezone.utc).isoformat(), A=A,
                  B=weights if score["b"]["nDCG@10"] > score["a"]["nDCG@10"] else None,
                  selection="Maximum fixed impression-macro nDCG@10 on all 2500 Train holdout rows. Date-outer calibration excludes all outer-date users. Exact ties prefer the closest weights to A within each branch, then lexical order.",
                  scoring="Per-impression float32 z-scores, existing CEP branch formula, chronological d-2 count cutoff and original ranks for inactive branches.",
                  primary="nDCG@10", comparisons="B versus A is the primary contrast in each panel. A and B versus UniTRec give context.",
                  draws=10000, seed=740432, alpha=.05,
                  tests="Paired user-cluster percentile bootstrap and two-sided cluster sign flip. Holm correction across AUC, MRR and nDCG@5 within contrast.",
                  gate="Advance B to Large only if Small B-A nDCG@10 is positive with CI strictly above zero and p < .05. Adopt B only if both panels pass.",
                  ablation="After decision, evaluate all eight fixed-weight subsets on both panels; report paired gains versus original and full, marginal gains, C x E, and supplied-history strata.")
    write_json(output / "candidate_freeze.json", frozen)
    print(json.dumps(dict(summary=score, freeze=frozen), indent=2), flush=True)


def evaluation_inputs(mind, panel):
    cfg = configuration()
    train = mind / "MINDsmall_train.zip"
    target = mind / ("MINDsmall_dev.zip" if panel == "small" else "MINDlarge_dev.zip")
    for path in (train, target):
        check_archive(path, cfg)
    news, clicks = metadata(train, target), popularity(train)
    indices = None if panel == "small" else set(load(PROJECT / "data/independent_indices.npz")["indices"])
    cache = load(PROJECT / "results" / panel / "unitrec_scores.npz")
    evidence = load(PROJECT / "results" / panel / "rank_evidence.npz")
    users, history, labels, feature, offset = [], [], [], [], [0]
    for row in read_rows(target, indices):
        _, user, _, h, pairs = row
        users.append(user)
        history.append(len(h))
        labels.extend(int(y) for _, y in pairs)
        offset.append(len(labels))
        feature.append(signals(row, news, clicks, cfg["history_limit"]))
    _, cluster = np.unique(users, return_inverse=True)
    assert len(users) == 73152
    np.testing.assert_array_equal(cluster, evidence["cluster"])
    np.testing.assert_array_equal(offset, cache["offset"])
    y = np.asarray(labels, np.uint8)
    np.testing.assert_array_equal(cache["ordinal"][y.astype(bool)], evidence["positive_ranks"][0])
    return cache | dict(y=y, history=np.asarray(history), signals=np.concatenate(feature, axis=1),
                        cluster=cluster, evidence=evidence)


def evaluate(data, variants):
    result = {name: np.empty((len(data["history"]), 4), np.float32) for name in variants}
    archived_a = np.empty(len(data["evidence"]["positive_ranks"][1]), np.uint16)
    at = 0
    for ix, mask, ii in blocks(data):
        labels = data["y"][ii].astype(bool) & mask
        original = data["ordinal"][ii]
        empty = data["history"][ix] == 0
        base, (cat, ent, pop) = standardized(data, ix, mask, ii)
        for name, (c, e, p) in variants.items():
            hot = base.copy()
            hot += c * cat
            hot += e * ent
            cold = base + p * pop
            score = np.where(empty[:, None], cold, hot)
            active = np.where(empty, p != 0, c != 0 or e != 0)
            ranks = np.where(active[:, None], ranked(score, mask), original)
            result[name][ix] = metrics(labels, ranks, mask)
            if name == "A" or (name == "CEP" and tuple(variants[name]) == A):
                positive = ranks[labels]
                archived_a[at:at + len(positive)] = positive
        at += labels.sum()
    if "A" in variants or tuple(variants.get("CEP", ())) == A:
        assert at == len(archived_a)
        np.testing.assert_array_equal(archived_a, data["evidence"]["positive_ranks"][1])
    return result


def compare(mind, panel, output):
    frozen = read_json(output / "candidate_freeze.json")
    if frozen["B"] is None:
        raise ValueError("No new candidate was frozen.")
    path = output / f"{panel}_comparison.json"
    if path.exists():
        return read_json(path)
    if panel == "large" and not read_json(output / "small_comparison.json")["passed"]:
        raise ValueError("Small evaluation did not pass the adoption gate.")
    data = evaluation_inputs(mind, panel)
    values = evaluate(data, {"UniTRec": (0., 0., 0.), "A": frozen["A"], "B": frozen["B"]})
    paired = {}
    for test, control in (("B", "A"), ("A", "UniTRec"), ("B", "UniTRec")):
        paired[f"{test}-{control}"] = paired_stats(
            (values[test].astype(float) - values[control]) * 100, data["cluster"],
            draws=frozen["draws"], seed=frozen["seed"])
    primary = paired["B-A"][3]
    passed = primary["delta_pp"] > 0 and primary["ci95_low_pp"] > 0 and primary["p_value"] < frozen["alpha"]
    result = dict(panel=panel, impressions=len(data["history"]), users=int(np.unique(data["cluster"]).size),
                  metrics={k: as_metrics(v) for k, v in values.items()}, paired=paired, passed=passed)
    write_json(path, result)
    print(json.dumps(result, indent=2), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build-validation", "search", "confirm"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mind-dir", type=Path)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--validation-inputs", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(4):
        if args.action == "build-validation":
            if not args.mind_dir or not args.predictions:
                parser.error("build-validation needs --mind-dir and --predictions")
            data = validation_inputs(args.mind_dir / "MINDsmall_train.zip", args.predictions)
            np.savez_compressed(args.output / "validation_inputs.npz", **data)
        elif args.action == "search":
            if not args.validation_inputs:
                parser.error("search needs --validation-inputs")
            search(load(args.validation_inputs), args.output)
        elif not args.mind_dir:
            parser.error("confirm needs --mind-dir")
        else:
            freeze = read_json(args.output / "candidate_freeze.json")
            adopted = (freeze["B"] is not None and compare(args.mind_dir, "small", args.output)["passed"]
                       and compare(args.mind_dir, "large", args.output)["passed"])
            write_json(args.output / "decision.json", dict(adopted="B" if adopted else "A",
                                                           weights=freeze["B"] if adopted else freeze["A"]))


if __name__ == "__main__":
    main()

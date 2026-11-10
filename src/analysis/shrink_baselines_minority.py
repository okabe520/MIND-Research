"""Compare empty-history baselines and minority-category candidate ranks."""

from shrink_common import *
from collections import Counter


def main():
    start = time.perf_counter()
    p = read(O / "protocol.json")
    selection_sha = sha(O / "selection.json")
    assert selection_sha == read(O / "selection.sha.json")["sha256"]
    data = read(D / "full_data.json")
    ev = data["events"]["validation"]
    train = data["events"]["train"]
    cats = np.load(D / "news_category.npy")
    H = np.array([sum(x != 0 for x in e["h"]) for e in ev])
    users = np.array([e["user"] for e in ev])
    v = np.load(S / "coverage_scores.npz")
    s = v["full"]
    f = v["population500"]
    off = v["offsets"]
    shared = np.load(S / "coverage_shared.npz")
    assert np.array_equal(off, shared["offsets"])
    assert all(cats[c] > 0 for e in ev for c in e["c"])
    exposure = Counter()
    clicked = Counter()
    for e in train:
        exposure.update(e["c"])
        clicked.update(c for c, y in zip(e["c"], e["labels"]) if y)
    length = len(cats)
    counts = np.array([clicked[i] for i in range(length)], np.int64)
    expos = np.array([exposure[i] for i in range(length)], np.int64)
    known = expos > 0
    pop = np.log1p(counts).astype(np.float32)
    np.savez_compressed(
        O / "training_popularity.npz",
        click_count=counts,
        exposure_count=expos,
        observed=known,
        ranking_score=pop,
    )
    empty = np.flatnonzero(H == 0)
    rng = np.random.default_rng(p["random_empty"]["seeded_supplement"])
    base_names = [
        "original",
        "population500",
        "popularity_official",
        "popularity_expected_ties",
        "random_expected",
        "random_seeded",
    ]
    empty_metrics = {k: [] for k in base_names}
    coverage = Counter()
    poscoverage = Counter()
    allunknown = 0
    constant = 0
    for i in empty:
        e = ev[i]
        ci = np.array(e["c"])
        y = np.array(e["labels"])
        ss = s[off[i] : off[i + 1]]
        ff = f[off[i] : off[i + 1]]
        pp = pop[ci]
        rand = rng.permutation(len(ci)).astype(np.float32)
        zero = np.zeros(len(ci), np.float32)
        empty_metrics["original"].append(metric(y, ss))
        empty_metrics["population500"].append(metric(y, ff))
        empty_metrics["popularity_official"].append(metric(y, pp))
        empty_metrics["popularity_expected_ties"].append(metric(y, pp, True))
        empty_metrics["random_expected"].append(metric(y, zero, True))
        empty_metrics["random_seeded"].append(metric(y, rand))
        status = np.where(
            ~known[ci], "missing", np.where(counts[ci] == 0, "observed_zero", "observed_positive")
        )
        coverage.update(status)
        poscoverage.update(status[y == 1])
        allunknown += bool((~known[ci]).all())
        constant += bool(np.ptp(pp) == 0)
    em = {k: np.array(vv) for k, vv in empty_metrics.items()}
    np.savez_compressed(O / "empty_baseline_metrics.npz", **em, impression_indices=empty)
    bm = []
    for k, a in em.items():
        bm.append(
            dict(
                method=k,
                n=len(empty),
                users=len(np.unique(users[empty])),
                metrics=a.mean(0),
                CI=boot(a, users[empty]),
                delta_vs_original=(a - em["original"]).mean(0),
                delta_CI=boot(a - em["original"], users[empty]),
            )
        )
    ec = []
    for k in ["random_expected", "popularity_official", "popularity_expected_ties"]:
        d = em["population500"] - em[k]
        ec.append(
            dict(comparison="population-minus-" + k, delta=d.mean(0), CI=boot(d, users[empty]))
        )
    save(
        "empty_baselines.json",
        dict(
            methods=bm,
            contrasts=ec,
            popularity_coverage=dict(
                candidate_occurrences=dict(coverage),
                clicked_occurrences=dict(poscoverage),
                empty_impressions_all_popularity_missing=allunknown,
                constant_popularity_impressions=constant,
                unique_empty_candidates=len({c for i in empty for c in ev[i]["c"]}),
                training_seen_news=len(exposure),
                training_clicked_news=len(clicked),
                missing_numeric_fallback=0,
            ),
            interpretation=(
                "Random expected is exact expectation over all permutations; "
                "popularity_expected_ties averages all tie permutations, other metrics use "
                "official argsort. Missing popularity is not observed zero."
            ),
        ),
    )
    print("EMPTY_BASELINES_DONE", flush=True)
    # Independent diagnostic; original clicked labels stay unchanged. No shrinkage score used below.
    full_metrics = np.load(R / "validation_epoch5.npz")["metrics"]
    shared_metrics = shared["metrics"]
    shared_scores = shared["scores"]
    records = []
    imasks = {
        k: np.zeros(len(ev), bool) for k in ["minority01", "count0", "count1", "majority2plus"]
    }
    for i, e in enumerate(ev):
        if H[i] == 0:
            continue
        hist = [x for x in e["h"] if x != 0]
        ccount = np.bincount(cats[hist], minlength=19)
        a, b = off[i : i + 2]
        orderfull = np.argsort(s[a:b])[::-1]
        ordersh = np.argsort(shared_scores[a:b])[::-1]
        rf = np.empty(len(e["c"]), int)
        rs = np.empty_like(rf)
        rf[orderfull] = np.arange(1, len(rf) + 1)
        rs[ordersh] = np.arange(1, len(rs) + 1)
        for j, y in enumerate(e["labels"]):
            if not y:
                continue
            freq = int(ccount[cats[e["c"][j]]])
            key = "count0" if freq == 0 else "count1" if freq == 1 else "majority2plus"
            imasks[key][i] = True
            if freq <= 1:
                imasks["minority01"][i] = True
            records.append((i, j, freq, int(rf[j]), int(rs[j])))
    rec = np.array(records, int)
    ri = rec[:, 0]
    rc = users[ri]
    dRR = 1 / rec[:, 3] - 1 / rec[:, 4]
    dHit = (rec[:, 3] <= 10).astype(float) - (rec[:, 4] <= 10).astype(float)
    dRank = rec[:, 3] - rec[:, 4]
    ds = np.stack([dRR, dHit, dRank], 1)
    np.savez_compressed(
        O / "minority_click_records.npz",
        impression=rec[:, 0],
        position=rec[:, 1],
        historical_category_frequency=rec[:, 2],
        full_rank=rec[:, 3],
        shared_rank=rec[:, 4],
    )
    result = []
    for name, mask in [
        ("minority01", rec[:, 2] <= 1),
        ("count0", rec[:, 2] == 0),
        ("count1", rec[:, 2] == 1),
        ("majority2plus", rec[:, 2] >= 2),
    ]:
        imask = imasks[name]
        delta = full_metrics[imask] - shared_metrics[imask]
        result.append(
            dict(
                group=name,
                clicks=int(mask.sum()),
                impressions=int(imask.sum()),
                users=len(np.unique(rc[mask])),
                full_click_RR=float(np.mean(1 / rec[mask, 3])),
                shared_click_RR=float(np.mean(1 / rec[mask, 4])),
                full_click_hit10=float(np.mean(rec[mask, 3] <= 10)),
                shared_click_hit10=float(np.mean(rec[mask, 4] <= 10)),
                candidate_delta_mean=ds[mask].mean(0),
                candidate_delta_CI=boot(ds[mask], rc[mask]),
                candidate_delta_order=["RR", "Hit10", "mean_rank; negative better"],
                rank_up=int(np.sum(rec[mask, 3] < rec[mask, 4])),
                rank_down=int(np.sum(rec[mask, 3] > rec[mask, 4])),
                rank_unchanged=int(np.sum(rec[mask, 3] == rec[mask, 4])),
                full_impression_metrics=full_metrics[imask].mean(0),
                shared_impression_metrics=shared_metrics[imask].mean(0),
                impression_metric_delta=delta.mean(0),
                impression_metric_delta_CI=boot(delta, users[imask]),
            )
        )
    # Same user draws for minority vs majority concentration contrast; clicked candidate grain.
    uu, ui = np.unique(rc, return_inverse=True)
    sums = np.zeros((len(uu), 2, 3))
    nums = np.zeros((len(uu), 2))
    which = (rec[:, 2] >= 2).astype(int)
    np.add.at(sums, (ui, which), ds)
    np.add.at(nums, (ui, which), 1)
    rng = np.random.default_rng(p["bootstrap"]["seed"])
    contrast = []
    for _ in range(p["bootstrap"]["replicates"]):
        idx = rng.integers(len(uu), size=len(uu))
        sm = sums[idx].sum(0)
        nn = nums[idx].sum(0)
        contrast.append(sm[0] / nn[0] - sm[1] / nn[1])
    diff = sums.sum(0) / nums.sum(0)[:, None]
    save(
        "minority_interest.json",
        dict(
            groups=result,
            concentration=dict(
                contrast="delta minority01 minus delta majority2plus",
                estimate=diff[0] - diff[1],
                CI=np.quantile(contrast, [0.025, 0.975], axis=0).T,
                order=["RR", "Hit10", "mean_rank"],
            ),
            empty_excluded=int((H == 0).sum()),
            source=(
                "Previously defined full and shared-content cached scoring only; not "
                "shrinkage; candidate lists and all positive labels retained."
            ),
            selection_used=False,
        ),
    )
    assert sha(O / "selection.json") == selection_sha
    save(
        "baseline_minority_execution.json",
        dict(
            seconds=time.perf_counter() - start,
            selection_sha_unchanged=True,
            selection_sha256=selection_sha,
            new_inferences=0,
            trained_updates=0,
            official_dev_used=False,
        ),
    )
    print("MINORITY_DONE", time.perf_counter() - start, flush=True)


if __name__ == "__main__":
    main()

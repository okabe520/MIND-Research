"""Select population-mixture settings and calculate paired exploratory intervals."""

from shrink_common import *


def main():
    start = time.perf_counter()
    p = read(O / "protocol.json")
    before = sha(O / "selection.json")
    assert before == read(O / "selection.sha.json")["sha256"]
    data = read(D / "full_data.json")
    ev = data["events"]["validation"]
    H = np.array([sum(x != 0 for x in e["h"]) for e in ev])
    users = np.array([e["user"] for e in ev])
    mm = np.load(O / "grid_metrics.npz")
    rr = np.load(O / "ranking_changes.npz")
    names = mm.files
    N = len(ev)
    rows = []
    masks = [
        ("All", H >= 0),
        ("Nonempty", H > 0),
        ("H=0", H == 0),
        ("H=1-5", (H >= 1) & (H <= 5)),
        ("H=6-10", (H >= 6) & (H <= 10)),
        ("H=11-20", (H >= 11) & (H <= 20)),
        ("H=21-49", (H >= 21) & (H < 50)),
        ("H=50", H == 50),
    ]
    for label, mask in masks:
        points = np.concatenate([mm[k][mask][:, [0, 3]] for k in names], 1)
        dif = np.concatenate([(mm[k][mask] - mm["original"][mask])[:, [0, 3]] for k in names], 1)
        difb = np.concatenate(
            [(mm[k][mask] - mm["empty_fallback"][mask])[:, [0, 3]] for k in names], 1
        )
        ci = boot(
            np.concatenate([points, dif, difb], 1),
            users[mask],
            reps=p["bootstrap"]["replicates"],
            seed=p["bootstrap"]["seed"],
        )
        L = len(names) * 2
        res = {}
        for j, name in enumerate(names):
            res[name] = dict(
                metrics=mm[name][mask].mean(0),
                CI_AUC_nDCG10=ci[2 * j : 2 * j + 2],
                delta_vs_original=(mm[name][mask] - mm["original"][mask]).mean(0),
                delta_CI_AUC_nDCG10=ci[L + 2 * j : L + 2 * j + 2],
                delta_vs_fallback=(mm[name][mask] - mm["empty_fallback"][mask]).mean(0),
                delta_fallback_CI_AUC_nDCG10=ci[2 * L + 2 * j : 2 * L + 2 * j + 2],
                ranking=dict(
                    top1_changed=int(rr[name][mask, 0].sum()),
                    top1_changed_fraction=float(rr[name][mask, 0].mean()),
                    candidate_rank_changed_fraction=float(rr[name][mask, 1].mean()),
                    positive_mean_rank_delta=float(rr[name][mask, 2].mean()),
                ),
            )
        rows.append(
            dict(group=label, n=int(mask.sum()), users=len(np.unique(users[mask])), methods=res)
        )
        print("BOOTSTRAP", label, round(time.perf_counter() - start, 1), flush=True)
    save("main_summary.json", rows)
    # Paired raw-v-normalized at the same predetermined positive kappa, no new tuning.
    compare = []
    for k in p["kappa_grid"]:
        if k == 0:
            continue
        suffix = str(k).replace(".", "p")
        d = mm["normalized_k" + suffix] - mm["raw_k" + suffix]
        compare.append(
            dict(
                kappa=k,
                normalized_minus_raw=d.mean(0),
                CI=boot(d, users, reps=p["bootstrap"]["replicates"], seed=p["bootstrap"]["seed"]),
            )
        )
    save("normalization_comparison.json", compare)
    assert sha(O / "selection.json") == before
    save(
        "statistics_execution.json",
        dict(
            seconds=time.perf_counter() - start,
            selection_unchanged=True,
            new_tuning_after_selection=False,
        ),
    )
    print("STATISTICS_DONE", flush=True)


if __name__ == "__main__":
    main()

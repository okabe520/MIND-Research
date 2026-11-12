"""Training curves and ranking-error diagnostics from saved predictions."""

from project_paths import resolve as _project_path
import os
import sys
import json
import time
import collections
from pathlib import Path

OUT = Path(_project_path("assets/audit"))
OUT.mkdir(exist_ok=True)
os.environ.update(
    PYTHONDONTWRITEBYTECODE="1",
    TEMP=str(OUT / "temp"),
    TMP=str(OUT / "temp"),
    MPLCONFIGDIR=str(OUT / "mpl"),
)
(OUT / "temp").mkdir(exist_ok=True)
sys.path.insert(0, _project_path("assets/frozen/deps"))
import numpy as np
import torch

torch.set_num_threads(1)
RUN = Path(_project_path("assets/fullbert_run"))
BASE = Path(_project_path("assets/frozen"))


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))


def save(n, o):
    (OUT / n).write_text(
        json.dumps(
            o,
            ensure_ascii=False,
            indent=2,
            default=lambda x: x.item() if isinstance(x, np.generic) else x.tolist(),
        ),
        encoding="utf-8",
    )


def lines(p):
    with Path(p).open(encoding="utf-8-sig") as f:
        for l in f:
            if l.strip():
                yield json.loads(l)


def metric(y, s):
    y = np.asarray(y)
    s = np.asarray(s)
    P = y.sum()
    N = len(y) - P
    # Pairwise ranking through rankdata gives tie-half AUC independently of sklearn.
    from scipy.stats import rankdata

    auc = (rankdata(s)[y == 1].sum() - P * (P + 1) / 2) / (P * N)
    yy = y[np.argsort(s)[::-1]]
    rr = np.sum(yy / np.arange(1, len(y) + 1)) / P
    nd = []
    for k in [5, 10]:
        n = min(k, len(y))
        disc = 1 / np.log2(np.arange(n) + 2)
        nd.append((yy[:n] * disc).sum() / (np.sort(y)[::-1][:n] * disc).sum())
    return np.array([auc, rr, *nd])


def main():
    t0 = time.perf_counter()
    data = read(BASE / "full_data.json")
    ev = data["events"]["validation"]
    train = data["events"]["train"]
    cats = np.load(BASE / "news_category.npy")
    ids = {v: k for k, v in data["ids"].items()}
    catnames = {v: k for k, v in data["catids"].items()}
    status = read(RUN / "status.json")
    events = list(lines(RUN / "events.jsonl"))
    loss = []
    lr = []
    dur = []
    ep = []
    cursor = []
    gn = []
    groups = []
    gcounts = []
    finite = True
    names = None
    nonzero = None
    maxlogdiff = 0
    # Validate every stored epoch sampling index against the seeded permutation and group data.
    perms = [np.random.default_rng(20261024 + i).permutation(189519) for i in range(5)]
    expected_step = 1
    sampling_ok = True
    gradient_keys_ok = True
    for row in lines(RUN / "steps.jsonl"):
        e = row["epoch"]
        ix = np.asarray(row["group_indices"])
        c = row["cursor"]
        sampling_ok &= row["step"] == expected_step and np.array_equal(
            ix, perms[e][c - len(ix) : c]
        )
        expected_step += 1
        vals = np.array(list(row["gradient_norms"].values()))
        keys = list(row["gradient_norms"])
        if names is None:
            names = keys
            nonzero = np.zeros(len(keys), int)
        gradient_keys_ok &= names == keys
        nonzero += vals > 0
        finite &= bool(np.isfinite(vals).all() and np.isfinite(row["loss"]))
        s = row["step"] - 1
        expected_lr = 2e-5 * ((s + 1) / 740 if s < 740 else (7405 - s) / 6665)
        maxlogdiff = max(maxlogdiff, abs(row["lr"] - expected_lr))
        loss.append(row["loss"])
        lr.append(row["lr"])
        dur.append(row["seconds"])
        ep.append(e)
        cursor.append(c)
        gn.append(row.get("global_gradient_norm", np.linalg.norm(vals)))
        groups.append(row["group_count"])
        gcounts.append(len(keys))
    logs = dict(
        updates=len(loss),
        steps_contiguous=(expected_step == 7406),
        sampling_order_exact=bool(sampling_ok),
        gradient_key_order_consistent=bool(gradient_keys_ok),
        parameter_tensors=len(names),
        all_gradients_and_loss_finite=finite,
        zero_gradient_all_run=[n for n, k in zip(names, nonzero) if k == 0],
        lr_max_abs_error=maxlogdiff,
        lr_min=min(lr),
        lr_max=max(lr),
        epoch_records=[],
    )
    for e in range(5):
        ii = np.flatnonzero(np.array(ep) == e)
        ls = np.array(loss)[ii]
        dd = np.array(dur)[ii]
        logs["epoch_records"].append(
            dict(
                epoch=e + 1,
                updates=len(ii),
                groups=int(np.array(groups)[ii].sum()),
                loss_mean=float(ls.mean()),
                loss_median=float(np.median(ls)),
                loss_first100=float(ls[:100].mean()),
                loss_last100=float(ls[-100:].mean()),
                gradient_median=float(np.median(np.array(gn)[ii])),
                step_mean=float(dd.mean()),
                step_p95=float(np.quantile(dd, 0.95)),
            )
        )
    monitors = list(lines(RUN / "monitor.jsonl"))
    rr = [x["resources"] for x in monitors if "resources" in x]
    logs["resources"] = dict(
        observations=len(monitors),
        peak_allocated=max(x["peak_cuda_allocated_MiB"] for x in rr),
        max_reserved=max(x["cuda_reserved_MiB"] for x in rr),
        min_RAM=min(x["available_RAM_MiB"] for x in rr),
        min_commit=min(x["commit_headroom_MiB"] for x in rr),
        slow_gt8s=sum(x > 8 for x in dur),
        step_mean=np.mean(dur),
        step_p95=np.quantile(dur, 0.95),
        compute_hours=sum(dur) / 3600,
        checkpoint_seconds=sum(
            x.get("wall_seconds", 0) for x in events if x["event"] == "verified_checkpoint"
        ),
    )
    logs["events"] = dict(collections.Counter(x["event"] for x in events))
    logs["anomalies"] = [x for x in events if x["event"] not in ["verified_checkpoint"]]
    logs["total_hours"] = status["elapsed_seconds"] / 3600
    save("training_audit.json", logs)
    print("LOG_AUDIT", logs["updates"], logs["sampling_order_exact"], flush=True)
    # Aggregate saved predictions for each completed epoch.
    predchecks = []
    for epoch in range(1, 6):
        p = np.load(RUN / f"validation_epoch{epoch}.npz")
        off = p["offsets"]
        scores = p["scores"]
        assert len(off) == len(ev) + 1
        assert np.array_equal(np.diff(off), [len(x["c"]) for x in ev])
        assert np.isfinite(scores).all()
        mm = np.array([metric(e["labels"], scores[a:b]) for e, a, b in zip(ev, off[:-1], off[1:])])
        err = float(np.abs(mm - p["metrics"]).max())
        predchecks.append(
            dict(
                epoch=epoch,
                metrics=mm.mean(0).tolist(),
                max_row_metric_error=err,
                max_status_error=float(
                    np.max(np.abs(mm.mean(0) - status["validation_metrics"][epoch - 1]["metrics"]))
                ),
                impressions=len(ev),
                candidates=len(scores),
            )
        )
        if epoch == read(RUN / "best.json")["epoch"]:
            finalscores = scores.copy()
            finaloff = off.copy()
            finalmetrics = mm.copy()
    save("prediction_audit.json", predchecks)
    print("METRICS_OK", predchecks[-1]["metrics"], flush=True)
    # Internal only; never load official dev labels/artifacts.
    users = np.array([e["user"] for e in ev])
    u, ui = np.unique(users, return_inverse=True)
    rng = np.random.default_rng(92025)

    def ci(vals, mask=None, B=700):
        vals = np.asarray(vals)
        mask = np.ones(len(vals), bool) if mask is None else np.asarray(mask)
        sums = np.bincount(ui[mask], weights=vals[mask], minlength=len(u))
        cnt = np.bincount(ui[mask], minlength=len(u))
        act = cnt > 0
        sums = sums[act]
        cnt = cnt[act]
        if not len(cnt):
            return [None, None]
        draws = rng.integers(len(cnt), size=(B, len(cnt)))
        means = sums[draws].sum(1) / cnt[draws].sum(1)
        return np.quantile(means, [0.025, 0.975]).tolist()

    H = np.array([len(e["h"]) for e in ev])
    C = np.array([len(e["c"]) for e in ev])
    P = np.array([sum(e["labels"]) for e in ev])
    rows = []
    positive = []
    tie = 0
    for i, e in enumerate(ev):
        ss = finalscores[finaloff[i] : finaloff[i + 1]]
        y = np.asarray(e["labels"])
        order = np.argsort(ss)[::-1]
        ranks = np.empty(len(y), int)
        ranks[order] = np.arange(1, len(y) + 1)
        hc = cats[e["h"]]
        counts = np.bincount(hc, minlength=19)
        pref = counts.argmax() if len(hc) else -1
        freq = counts[cats[e["c"]]] / max(1, len(hc))
        r = ranks[y == 1]
        top = order[0]
        tie += len(np.unique(ss)) < len(ss)
        rows.append(
            dict(
                index=i,
                id=e["id"],
                user=e["user"],
                H=int(H[i]),
                C=int(C[i]),
                P=int(P[i]),
                auc=finalmetrics[i, 0],
                mrr=finalmetrics[i, 1],
                ndcg5=finalmetrics[i, 2],
                ndcg10=finalmetrics[i, 3],
                positive_recall10=float(np.mean(r <= 10)),
                best_positive_rank=int(r.min()),
                all_positive_missed10=bool(np.all(r > 10)),
                positive_has_history_category=float(
                    np.mean(counts[cats[np.array(e["c"])[y == 1]]] > 0)
                ),
                mean_positive_history_frequency=float(freq[y == 1].mean()),
                top_negative=bool(y[top] == 0),
            )
        )
        for j in np.flatnonzero(y):
            positive.append(
                dict(
                    impression=i,
                    user=e["user"],
                    H=int(H[i]),
                    C=int(C[i]),
                    P=int(P[i]),
                    category=catnames.get(int(cats[e["c"][j]]), "PAD"),
                    rank=int(ranks[j]),
                    score=float(ss[j]),
                    history_frequency=float(freq[j]),
                    history_category_seen=bool(counts[cats[e["c"][j]]] > 0),
                    dominant_category=bool(cats[e["c"][j]] == pref),
                    max_negative=float(ss[y == 0].max()),
                )
            )
    save("impression_diagnostics.json", rows)
    save("positive_diagnostics.json", positive)

    def group(label, mask):
        mask = np.asarray(mask)
        return dict(
            group=label,
            n=int(mask.sum()),
            users=len(np.unique(users[mask])),
            C_mean=float(C[mask].mean()) if mask.any() else None,
            metrics=finalmetrics[mask].mean(0).tolist() if mask.any() else None,
            ndcg10_CI=ci(finalmetrics[:, 3], mask),
            recall10=float(np.mean([r["positive_recall10"] for r, m in zip(rows, mask) if m]))
            if mask.any()
            else None,
        )

    history = [
        group("H=0", H == 0),
        group("H=1-5", (H >= 1) & (H <= 5)),
        group("H=6-10", (H >= 6) & (H <= 10)),
        group("H=11-20", (H >= 11) & (H <= 20)),
        group("H=21-49", (H >= 21) & (H < 50)),
        group("H=50", H == 50),
    ]
    scorepos = []
    scoreneg = []
    for i, e in enumerate(ev):
        ss = finalscores[finaloff[i] : finaloff[i + 1]]
        y = np.asarray(e["labels"])
        scorepos.extend(ss[y == 1])
        scoreneg.extend(ss[y == 0])
    # A diagnostic on positions, NOT a popularity baseline optimized with validation labels.
    empty = np.flatnonzero(H == 0)
    tie_expected = []
    for i in empty:
        n = C[i]
        p = P[i]
        tie_expected.append(
            [
                0.5,
                float(np.mean(1 / np.arange(1, n + 1))),
                *(
                    (p / n * np.sum(1 / np.log2(np.arange(min(k, n)) + 2)))
                    / np.sum(1 / np.log2(np.arange(min(k, p)) + 2))
                    for k in [5, 10]
                ),
            ]
        )
    frozen = read(BASE / "summary.json") if (BASE / "summary.json").exists() else []
    comparison = []
    for f in frozen:
        if not f.get("pilot") and f["mode"] == "32":
            comparison.append(
                dict(name=f["name"], seed=f["seed"], reg=f["regularization"], metrics=f["metrics"])
            )
    stats = dict(
        history=history,
        all_ndcg10_CI=ci(finalmetrics[:, 3]),
        unique_users=len(u),
        impressions=len(ev),
        positive_candidates=len(positive),
        candidate_count_quantiles=np.quantile(C, [0, 0.25, 0.5, 0.75, 0.95, 1]).tolist(),
        history_quantiles=np.quantile(H, [0, 0.25, 0.5, 0.75, 0.95, 1]).tolist(),
        top1_hit=float(np.mean([not r["top_negative"] for r in rows])),
        all_positive_missed10=float(np.mean([r["all_positive_missed10"] for r in rows])),
        tied_impressions=tie,
        empty_history=dict(
            n=len(empty),
            score_all_zero=bool(
                all(np.all(finalscores[finaloff[i] : finaloff[i + 1]] == 0) for i in empty)
            ),
            saved_metrics=finalmetrics[empty].mean(0).tolist() if len(empty) else None,
            uniform_tie_expected=np.mean(tie_expected, 0).tolist() if len(empty) else None,
        ),
        score_quantiles=dict(
            positive=np.quantile(scorepos, [0.05, 0.25, 0.5, 0.75, 0.95]).tolist(),
            negative=np.quantile(scoreneg, [0.05, 0.25, 0.5, 0.75, 0.95]).tolist(),
        ),
        frozen_internal_K32=comparison,
    )
    # Category and preference statistics at clicked candidate grain, with impression-linked user bootstrap.
    category = []
    for cat in sorted(set(p["category"] for p in positive)):
        pp = [p for p in positive if p["category"] == cat]
        idx = np.array([p["impression"] for p in pp])
        hit = np.array([p["rank"] <= 10 for p in pp])
        sums = np.bincount(idx, weights=hit, minlength=len(ev))
        cnt = np.bincount(idx, minlength=len(ev))
        vals = np.divide(sums, cnt, out=np.zeros_like(sums), where=cnt > 0)
        category.append(
            dict(
                category=cat,
                positives=len(pp),
                impressions=len(set(idx)),
                recall10=float(hit.mean()),
                median_rank=float(np.median([p["rank"] for p in pp])),
                seen=float(np.mean([p["history_category_seen"] for p in pp])),
                mean_C=float(C[idx].mean()),
            )
        )
    stats["category"] = category
    pref = []
    for label, key in [
        ("seen", lambda p: p["history_category_seen"]),
        ("unseen", lambda p: not p["history_category_seen"]),
        ("dominant", lambda p: p["dominant_category"]),
        ("nondominant", lambda p: not p["dominant_category"]),
    ]:
        pp = [p for p in positive if p["H"] > 0 and key(p)]
        pref.append(
            dict(
                group=label,
                n=len(pp),
                recall10=float(np.mean([p["rank"] <= 10 for p in pp])),
                median_rank=float(np.median([p["rank"] for p in pp])),
                C_mean=float(np.mean([p["C"] for p in pp])),
            )
        )
    stats["preference"] = pref
    save("error_summary.json", stats)
    save(
        "curve_data.json",
        dict(
            loss=loss, lr=lr, seconds=dur, global_gradient_norm=gn, epoch=ep, validation=predchecks
        ),
    )
    # Structural data checks: complete candidates, strict temporal split, no multi-positive false negatives.
    false_neg = 0
    unknown = 0
    hzero = 0
    invalid_labels = 0
    dup = 0
    for e in ev:
        invalid_labels += not (0 < sum(e["labels"]) < len(e["c"]))
        dup += len(e["c"]) != len(set(e["c"]))
        unknown += sum(c == 0 for c in e["c"])
        hzero += sum(h == 0 for h in e["h"])
    for k in range(5):
        g = np.load(BASE / f"groups_epoch{k}.npy")
        for row in g:
            event = train[int(row[0])]
            pos = {c for c, y in zip(event["c"], event["labels"]) if y}
            false_neg += bool(any(int(n) in pos for n in row[2:]))
            false_neg += int(row[1]) not in pos
    save(
        "data_audit.json",
        dict(
            train_impressions=len(train),
            validation_impressions=len(ev),
            train_time_min=min(e["time"] for e in train),
            train_time_max=max(e["time"] for e in train),
            validation_time_min=min(e["time"] for e in ev),
            validation_time_max=max(e["time"] for e in ev),
            false_negative_or_wrong_positive_groups=false_neg,
            invalid_validation_labels=invalid_labels,
            zero_candidate_ids=unknown,
            zero_history_ids=hzero,
            duplicate_candidate_impressions=dup,
            train_validation_impression_id_overlap=len(
                set(e["id"] for e in train) & set(e["id"] for e in ev)
            ),
        ),
    )
    save(
        "execution.json",
        dict(
            seconds=time.perf_counter() - t0, mode="read_only_no_training", official_dev_read=False
        ),
    )
    print("AUDIT_DONE", time.perf_counter() - t0, flush=True)


if __name__ == "__main__":
    main()

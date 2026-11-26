"""Freeze and evaluate the independent test of the cold-start simplification."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import blake2b
import json
from heapq import nsmallest
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from cep import check_archive, configuration, metadata, popularity, read_rows, sha256, signals
from evaluation import MET, blocks, metrics, ranked, z
from check_panel import semantic
from cep_factorial import inference

SAMPLE_SIZE = 73152
SEED = 2026112601
WEIGHTS = {"UniTRec": (0, 0, 0), "UniTRec-CEP": (.05, .05, .15), "UniTRec-CE": (.05, .05, 0)}


def write_json(path, content):
    with path.open("x", encoding="utf8") as stream:
        json.dump(content, stream, indent=2, allow_nan=False)
        stream.write("\n")


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def get_indices(path):
    with np.load(path, allow_pickle=False) as archive:
        return set(archive["indices"])


def archives(mind):
    cfg = configuration()
    paths = tuple(mind / f"MIND{size}_{split}.zip" for size, split in (
        ("small", "train"), ("small", "dev"), ("large", "dev")))
    for path in paths:
        check_archive(path, cfg)
    return paths


def freeze(mind, out):
    train, dev, large = archives(mind)
    old_panels = [PROJECT / "data/independent_indices.npz"]
    old_indices = set().union(*(get_indices(path) for path in old_panels))
    old_users = {row[1] for row in read_rows(large, old_indices)}
    small_users = {row[1] for source in (train, dev) for row in read_rows(source)}
    stats, dates = Counter(), Counter()
    eligible_users, seen = set(), set()

    def draws():
        for index, row in enumerate(read_rows(large)):
            _, user, time, _, _ = row
            stats["raw_impressions"] += 1
            if user in small_users:
                stats["excluded_small_user_impressions"] += 1
                continue
            if user in old_users:
                stats["excluded_prior_panel_user_impressions"] += 1
                continue
            if time // 86400 < 14:
                stats["excluded_before_cutoff_impressions"] += 1
                continue
            key = semantic(row)
            if key in seen:
                stats["duplicate_records"] += 1
                continue
            seen.add(key)
            eligible_users.add(user)
            stats["eligible_impressions"] += 1
            digest = blake2b(key, digest_size=16, person=SEED.to_bytes(8, "little")).digest()
            yield digest, index

    selected = sorted(index for _, index in nsmallest(SAMPLE_SIZE, draws()))
    if len(selected) != SAMPLE_SIZE:
        raise ValueError("Too few eligible impressions for the independent panel.")
    sample_users = set()
    for row in read_rows(large, set(selected)):
        _, user, time, history, pairs = row
        sample_users.add(user)
        dates[str(time // 86400 + 1)] += 1
        stats["sample_candidates"] += len(pairs)
        stats["sample_empty"] += not history
    assert len(sample_users) > 0 and not sample_users & (small_users | old_users)
    index_path = out / "indices.npz"
    if index_path.exists():
        raise FileExistsError(index_path)
    np.savez_compressed(index_path, indices=np.asarray(selected, dtype=np.int32))
    result = dict(
        frozen_utc=datetime.now(timezone.utc).isoformat(), seed=SEED, sample_size=SAMPLE_SIZE,
        design="First 73152 distinct eligible impressions by seeded BLAKE2b-128 priority, then restore raw archive order. Apply the original semantic-duplicate rule and two-day cutoff. No selection by histories, outcomes, or model scores.",
        exclusions="All MIND-small Train and Dev users, and all users in the previously evaluated MIND-large panel. The project records identify that panel as the only earlier Large evaluation.",
        source_prior_indices=[str(path.relative_to(PROJECT).as_posix()) for path in old_panels],
        sample_indices_sha256=sha256(index_path), sample_users=len(sample_users), dates=dict(dates), counts=dict(stats),
        users=dict(small=len(small_users), previous_panel=len(old_users), eligible=len(eligible_users),
                   overlap_small=len(sample_users & small_users), overlap_previous=len(sample_users & old_users)),
        model_weights=WEIGHTS, checkpoint="UniTRec Epoch 2", cfg_checkpoint_sha256=configuration()["checkpoint_sha256"],
        primary="Impression-macro nDCG@10, reported on a 0–100 scale",
        ranking="Cached UniTRec order for UniTRec and CE at empty history. Original float32 CEP standardization and stable candidate order for active branches.",
        draws=10000, paired_seed=740432, alpha=.05,
        statistics="Paired user-cluster percentile bootstrap, 95% two-sided intervals. Paired two-sided cluster sign flips for superiority, with Holm correction across AUC, MRR and nDCG@5 within contrast. Primary nDCG@10 unadjusted. All-pass adoption uses lower bounds of the two-sided intervals, equivalent to one-sided 97.5% lower bounds.",
        margins_pp={"all": .02, "empty": .30},
        margin_rationale="An overall loss of 0.02 pp is about 10–11% of the earlier CEP gains of 0.195 and 0.177 pp, preserving about 89% or more on that scale. The separate 0.30 pp empty-history guardrail is tighter than the earlier Small cold-branch effect magnitude (0.497 pp); at the previously observed 3% prevalence it corresponds to about 0.009 pp overall. These are project-level practical tolerances fixed before new predictions.",
        adoption="Adopt CE only if CE minus UniTRec on All has a lower 95% nDCG@10 bound above zero and two-sided p < .05, All CE minus CEP has lower bound > -0.02 pp, and Empty CE minus CEP has lower bound > -0.30 pp. Report superiority when CE minus CEP is positive with a lower bound above zero and p < .05. Non-empty branch must be identical.",
    )
    write_json(out / "protocol.json", result)
    print(json.dumps(result, indent=2), flush=True)


def load_scores(mind, out, predictions):
    train, _, large = archives(mind)
    protocol = read_json(out / "protocol.json")
    index_path = out / "indices.npz"
    assert sha256(index_path) == protocol["sample_indices_sha256"]
    assert protocol["model_weights"] == {name: list(w) for name, w in WEIGHTS.items()}
    news, clicks = metadata(train, large), popularity(train)
    history_limit = configuration()["history_limit"]
    score_arrays, feature, offset = [], [], [0]
    users, history, labels, ordinal, ids = [], [], [], [], []
    with predictions.open(encoding="utf8") as stream:
        for row, line in zip(read_rows(large, get_indices(index_path)), stream, strict=True):
            key, user, _, h, pairs = row
            cached = json.loads(line)
            articles, y = zip(*pairs)
            y = [int(q) for q in y]
            rank = cached["ranks"]
            assert (key, user, list(articles), y) == (cached["impression_id"], cached["user_id"], cached["candidates"], cached["labels"])
            assert 0 < sum(y) < len(y) and sorted(rank) == list(range(1, len(y) + 1))
            ids.append(key)
            users.append(user)
            history.append(len(h))
            labels.extend(y)
            ordinal.extend(rank)
            offset.append(offset[-1] + len(y))
            score_arrays.append(np.asarray([cached["ppl"], cached["discriminative"]], np.float32))
            feature.append(signals(row, news, clicks, history_limit))
    assert len(users) == SAMPLE_SIZE and len(set(users)) == protocol["sample_users"]
    cache = dict(offset=np.asarray(offset, np.int32), scores=np.concatenate(score_arrays, axis=1),
                 ordinal=np.asarray(ordinal, np.uint16))
    assert np.isfinite(cache["scores"]).all()
    data = cache | dict(history=np.asarray(history, np.uint16), y=np.asarray(labels, np.uint8),
                        cluster=np.unique(users, return_inverse=True)[1].astype(np.int32),
                        signals=np.concatenate(feature, axis=1))
    return data, cache


def run_metrics(data):
    counts = np.diff(data["offset"])
    values = np.empty((len(WEIGHTS), len(counts), 4), np.float32)
    ranks = np.empty((len(WEIGHTS), len(data["y"])), np.uint16)
    empty = data["history"] == 0
    for ix, mask, ii in blocks(data):
        base = z(data["scores"][:, ii].sum(axis=0), mask)
        cat, ent, pop = [z(s, mask) for s in data["signals"][:, ii]]
        hot = base.copy()
        hot += .05 * cat
        hot += .05 * ent
        cold = base + .15 * pop
        original = data["ordinal"][ii]
        ce = np.where(empty[ix, None], original, ranked(hot, mask))
        cep = ranked(np.where(empty[ix, None], cold, hot), mask)
        np.testing.assert_array_equal(ce[~empty[ix]], cep[~empty[ix]])
        np.testing.assert_array_equal(ce[empty[ix]], original[empty[ix]])
        labels = data["y"][ii].astype(bool) & mask
        for j, r in enumerate((original, cep, ce)):
            values[j, ix] = metrics(labels, r, mask)
            ranks[j, ii[mask]] = r[mask]
    return values, ranks


def summarize(values, history, clusters, protocol):
    variants = tuple(WEIGHTS)
    empty = history == 0
    report = {}
    for name, cut in (("all", np.ones(len(empty), bool)), ("empty", empty), ("nonempty", ~empty)):
        u = clusters[cut]
        means = values[:, cut].mean(axis=1, dtype=float) * 100
        contrasts = (("CE-UniTRec", 2, 0), ("CE-CEP", 2, 1), ("CEP-UniTRec", 1, 0))
        selected = values[:, cut].astype(float)
        deltas = np.stack([selected[left] - selected[right] for _, left, right in contrasts]) * 100
        delta, ci, p, corrected, cluster_count = inference(deltas, u, protocol["draws"], protocol["paired_seed"])
        paired = {}
        for i, (label, _, _) in enumerate(contrasts):
            paired[label] = [dict(metric=metric, delta_pp=float(delta[i, j]), ci95_low_pp=float(ci[0, i, j]),
                                  ci95_high_pp=float(ci[1, i, j]), p_value=float(p[i, j]), adjusted_p=float(corrected[i, j]))
                             for j, metric in enumerate(MET)]
        report[name] = dict(impressions=int(cut.sum()), users=cluster_count,
            metrics={k: dict(zip(MET, v)) for k, v in zip(variants, means)}, paired=paired)
    overall = report["all"]["paired"]
    superiority = overall["CE-UniTRec"][3]
    ni = overall["CE-CEP"][3]
    guardrail = report["empty"]["paired"]["CE-CEP"][3]
    criteria = dict(superior_to_unitrec=superiority["ci95_low_pp"] > 0 and superiority["p_value"] < protocol["alpha"],
                    overall_noninferiority=ni["ci95_low_pp"] > -protocol["margins_pp"]["all"],
                    empty_noninferiority=guardrail["ci95_low_pp"] > -protocol["margins_pp"]["empty"])
    return dict(strata=report, criteria=criteria, adopted="UniTRec-CE" if all(criteria.values()) else "UniTRec-CEP",
                superior_to_cep=ni["ci95_low_pp"] > 0 and ni["p_value"] < protocol["alpha"],
                nonempty_identical=True, ce_empty_original_identical=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("freeze", "evaluate", "verify-panel", "replay"))
    p.add_argument("--mind-dir", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--predictions", type=Path)
    a = p.parse_args()
    if a.action != "replay" and a.mind_dir is None:
        p.error("This action requires --mind-dir.")
    a.out.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(4):
        if a.action == "freeze":
            freeze(a.mind_dir, a.out)
        elif a.action == "verify-panel":
            import tempfile
            with tempfile.TemporaryDirectory(dir=a.out) as temp:
                path = Path(temp)
                freeze(a.mind_dir, path)
                assert get_indices(path / "indices.npz") == get_indices(a.out / "indices.npz")
        elif a.action == "replay":
            with np.load(a.out / "rank_evidence.npz", allow_pickle=False) as archive:
                evidence = dict(archive.items())
            # Rebuild the scores from positive ranks without source archives or inference.
            counts = evidence["counts"]
            offsets = evidence["positive_offsets"]
            p_count = np.diff(offsets)
            ideal = np.r_[0, np.cumsum(1 / np.log2(np.arange(2, 12)))]
            arrays = []
            for ranks in evidence["positive_ranks"].astype(np.int64):
                total = lambda x: np.add.reduceat(x, offsets[:-1])
                dcg = 1 / np.log2(ranks + 1)
                arrays.append(np.column_stack((
                    (p_count * counts - total(ranks) - p_count * (p_count - 1) / 2) /
                    (p_count * (counts - p_count)), total(1 / ranks) / p_count,
                    *(total(np.where(ranks <= k, dcg, 0)) / ideal[np.minimum(k, p_count)] for k in (5, 10)))))
            values = np.asarray(arrays, np.float32)
            np.testing.assert_array_equal(values, evidence["values"])
            report = summarize(values, evidence["history"], evidence["cluster"], read_json(a.out / "protocol.json"))
            assert report == read_json(a.out / "metrics.json")
            print("Independent metrics, paired intervals, and decision reproduced.")
        else:
            if a.predictions is None:
                p.error("evaluate needs --predictions")
            if (a.out / "metrics.json").exists():
                p.error("Evaluation already exists. Use replay to verify it.")
            data, cache = load_scores(a.mind_dir, a.out, a.predictions)
            values, ranks = run_metrics(data)
            report = summarize(values, data["history"], data["cluster"], read_json(a.out / "protocol.json"))
            np.savez_compressed(a.out / "unitrec_scores.npz", **cache)
            positive = data["y"].astype(bool)
            np.savez_compressed(a.out / "rank_evidence.npz", values=values, history=data["history"],
                cluster=data["cluster"], counts=np.diff(data["offset"]), positive_ranks=ranks[:, positive],
                positive_offsets=np.r_[0, np.cumsum(np.add.reduceat(positive.astype(np.int32), data["offset"][:-1]))])
            write_json(a.out / "metrics.json", report)
            print(json.dumps({k: v for k, v in report.items() if k != "strata"}, indent=2), flush=True)


if __name__ == "__main__":
    main()

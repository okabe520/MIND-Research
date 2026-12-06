"""Evaluate the frozen CEP signals with the neural score removed."""
import argparse
from pathlib import Path
import json
import sys

import numpy as np
from threadpoolctl import threadpool_limits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--small-dir", type=Path, required=True)
    parser.add_argument("--large-dev", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.project / "src"))
    from cep import check_archive, configuration, metadata, popularity, read_rows, rerank, signals
    from evaluation import MET, blocks, metrics, paired_stats, ranked, z

    def load(path):
        with np.load(path, allow_pickle=False) as saved:
            return dict(saved.items())

    cfg = configuration()
    out = Path(__file__).resolve().parent
    train = args.small_dir / "MINDsmall_train.zip"
    small = args.small_dir / "MINDsmall_dev.zip"
    large = args.large_dev
    for path in (train, small, large):
        check_archive(path, cfg)
    clicks = popularity(train)
    specs = (
        ("Small Test", small, args.project / "results/small", None),
        ("Large Panel 1", large, args.project / "results/large", args.project / "data/independent_indices.npz"),
        ("Large Panel 2", large, args.project / "experiments/simplification", args.project / "experiments/simplification/indices.npz"),
    )
    names = ("CEP Only", "UniTRec", "UniTRec-CEP")
    report = {"score": {"nonempty": "0.05 Z(C) + 0.05 Z(E)", "empty": "0.15 Z(P)"},
              "tie_break": "Stable source candidate order", "cohorts": {}}
    with threadpool_limits(4):
        for name, archive, folder, index_path in specs:
            cache = load(folder / "unitrec_scores.npz")
            evidence = load(folder / "rank_evidence.npz")
            expected = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
            if "strata" in expected:
                expected = expected["strata"]["all"]["metrics"]
            else:
                expected["UniTRec-CEP"] = expected["selected"]
            indices = None if index_path is None else set(load(index_path)["indices"])
            news = metadata(train, archive)
            users, history, labels, features, counts = [], [], [], [], []
            for row in read_rows(archive, indices):
                _, user, _, articles, pairs = row
                users.append(user)
                history.append(len(articles))
                labels.extend(y == "1" for _, y in pairs)
                counts.append(len(pairs))
                features.append(signals(row, news, clicks, cfg["history_limit"]))
            data = cache | {"history": np.asarray(history), "y": np.asarray(labels, dtype=bool),
                            "signals": np.concatenate(features, axis=1)}
            np.testing.assert_array_equal(counts, np.diff(cache["offset"]))
            np.testing.assert_array_equal(counts, evidence["counts"])
            cluster_count = len(np.unique(users))
            assert cluster_count == len(np.unique(evidence["cluster"]))
            original_ranks, original_values = rerank(data, cfg)
            positives = data["y"]
            np.testing.assert_array_equal(original_ranks[:, positives], evidence["positive_ranks"][:2])
            for model, vals in zip(names[1:], original_values, strict=True):
                np.testing.assert_allclose(vals.mean(axis=0, dtype=float) * 100,
                                           [expected[model][k] for k in MET], atol=1e-9, rtol=0)
            print(f"{name}: verified both frozen rankers on {len(users):,} impressions", flush=True)
            only = np.empty_like(original_values[0])
            only_ranks = np.empty(len(positives), dtype=np.uint16)
            constant = np.zeros(len(users), dtype=bool)
            for ix, mask, ii in blocks(data):
                category, entity, popularity_values = data["signals"][:, ii]
                hot = cfg["category_weight"] * z(category, mask)
                hot += cfg["entity_weight"] * z(entity, mask)
                cold = cfg["empty_history_popularity_weight"] * z(popularity_values, mask)
                score = np.where((data["history"][ix] != 0)[:, None], hot, cold)
                ranks = ranked(score, mask)
                only[ix] = metrics(positives[ii] & mask, ranks, mask)
                only_ranks[ii[mask]] = ranks[mask]
                constant[ix] = np.all(~mask | (score == score[:, :1]), axis=1)
            values = np.concatenate([only[None], original_values])
            paired = {}
            for a, b in ((1, 0), (2, 1), (2, 0)):
                paired[f"{names[a]} minus {names[b]}"] = paired_stats(
                    (values[a].astype(float) - values[b].astype(float)) * 100,
                    users, draws=cfg["draws"], seed=cfg["paired_seed"])
            record = {"impressions": len(users), "candidates": len(positives), "users": cluster_count,
                      "cep_only_all_scores_tied": int(constant.sum()),
                      "metrics": {model: dict(zip(MET, v.mean(axis=0, dtype=float) * 100))
                                  for model, v in zip(names, values, strict=True)},
                      "paired": paired}
            report["cohorts"][name] = record
            np.savez_compressed(out / (name.lower().replace(" ", "_") + "_evidence.npz"),
                                values=values, methods=names, counts=counts,
                                positive_ranks=only_ranks[positives],
                                positive_offsets=evidence["positive_offsets"],
                                cluster=np.unique(users, return_inverse=True)[1])
            (out / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(f"{name}: {record['metrics']}", flush=True)


if __name__ == "__main__":
    main()

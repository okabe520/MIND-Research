"""Score internal-validation exposures with trained news vectors and a fixed checkpoint."""

import argparse
import json
import sys
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from project_paths import resolve


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--methods", default="full")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--limit", type=int)
    p.add_argument("--out", type=Path, default=Path(resolve("outputs/evaluation")))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    os.environ["MINER_INFERENCE_BENCH_OUT"] = str(a.out)
    sys.path.insert(0, str(ROOT / "src/analysis"))
    import inference_bench_common as c

    from shared_attention import SharedAttention, reference_shared_logits

    torch, np = c.torch, c.np
    torch.set_num_threads(1)
    if a.limit is not None and a.limit < 1:
        raise SystemExit("--limit must be positive")
    methods = a.methods.split(",")
    assert set(methods) <= set(["full", "category", "uniform", "shared", "shared_reference"])
    data = c.read(Path(resolve("assets/frozen/full_data.json")))
    ev = data["events"]["validation"]
    ev = ev[: a.limit] if a.limit else ev
    work = c.workload(ev)
    raw = np.load(Path(resolve("assets/audit/best_news_vectors.npy")), mmap_mode="r")
    v = np.zeros((len(work["ids"]) + 1, 768), np.float32)
    v[1:] = raw[work["ids"]]
    V = torch.from_numpy(v).to(a.device)
    cat = torch.from_numpy(work["cats"]).long().to(a.device)
    selected = c.read(c.RUN / "best.json")
    if c.sha(c.RUN / "checkpoints" / selected["file"]) != selected["sha256"]:
        raise ValueError("Selected Full-BERT model failed its integrity check")
    head, _ = c.load_heads()
    head = head.to(a.device)
    shared_attention = SharedAttention(head.codes).to(a.device).eval()
    pred = {k: [None] * len(ev) for k in methods}
    cache = c.prepare("A", head, V)
    begin = time.perf_counter()
    with torch.inference_mode():
        for ix, h, cc, lens in work["batches"]:
            hi = h.to(a.device)
            ci = cc.to(a.device)
            valid = hi != 0
            safe = valid.clone()
            safe[~safe.any(-1), 0] = True
            for kind in methods:
                if kind == "full":
                    s = c.match_A(head, cache, c.history_A(head, cache, hi, cat), ci, cat)
                elif kind == "category":
                    s = c.match_B(head, cache, c.history_B(head, cache, hi, cat), ci, cat)
                elif kind == "uniform":
                    s = torch.einsum(
                        "bd,bcd->bc", V[hi].sum(1) / valid.sum(-1).clamp_min(1)[:, None], V[ci]
                    )
                else:
                    projected = cache["Z"][hi]
                    base = (
                        reference_shared_logits(head.codes, projected)
                        if kind == "shared_reference"
                        else shared_attention(projected)
                    )
                    logit = (
                        base[:, None]
                        + head.lam * head.similarity[cat[ci][:, :, None], cat[hi][:, None, :]]
                    )
                    aa = logit.masked_fill(~safe[:, None], -torch.inf).softmax(-1)
                    s = (aa * torch.einsum("bhd,bcd->bch", V[hi], V[ci])).sum(-1)
                sc = s.cpu().numpy()
                for i, row, n in zip(ix, sc, lens):
                    pred[kind][i] = row[:n].copy()
    metrics = {
        k: np.array([c.metric(e["labels"], s) for e, s in zip(ev, pp)]) for k, pp in pred.items()
    }
    off = np.r_[0, np.cumsum([len(e["c"]) for e in ev])]
    arrays = {k: np.concatenate(v) for k, v in pred.items()}
    arrays["offsets"] = off
    np.savez_compressed(a.out / "scores.npz", **arrays)
    np.savez_compressed(a.out / "metrics.npz", **metrics)
    result = {
        "impressions": len(ev),
        "split": "internal validation only",
        "device": a.device,
        "metrics_order": ["AUC", "MRR", "nDCG@5", "nDCG@10"],
        "metrics": {k: v.mean(0).tolist() for k, v in metrics.items()},
        "scoring_and_metrics_seconds": time.perf_counter() - begin,
        "timing_scope": "verification, not a controlled efficiency benchmark",
        "checkpoint": selected["file"],
        "checkpoint_sha256": selected["sha256"],
        "vectors": "Full-BERT trained checkpoint cache; raw frozen CLS is not interchangeable",
    }
    (a.out / "summary.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k not in ["checkpoint", "checkpoint_sha256"]}, indent=2))


if __name__ == "__main__":
    main()

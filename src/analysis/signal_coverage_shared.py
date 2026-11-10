"""Evaluate shared-content attention using one fixed Full-BERT checkpoint."""

from signal_common import *


def main():
    p = read(O / "protocol.json")
    data = read(D / "full_data.json")
    ev = data["events"]["validation"]
    m = load_torch()
    torch, F = m.torch, m.F
    s = torch.load(
        R / "checkpoints" / read(R / "best.json")["file"],
        map_location="cpu",
        weights_only=False,
        mmap=True,
    )
    head = m.MINERHead(torch.from_numpy(np.load(D / "category_glove.npy"))).cuda().eval()
    head.load_state_dict({k[5:]: v for k, v in s["model"].items() if k.startswith("head.")})
    del s
    V = torch.from_numpy(np.load(PREV / "best_news_vectors.npy")).cuda()
    Z = torch.tanh(head.wh(V))
    CAT = torch.from_numpy(np.load(D / "news_category.npy")).long().cuda()
    old = np.load(O / "coverage_scores.npz")
    off = old["offsets"]
    scores = np.zeros(len(old["full"]), np.float32)
    order = sorted(range(len(ev)), key=lambda i: len(ev[i]["c"]))
    start = time.perf_counter()
    for a in range(0, len(ev), 64):
        ii = order[a : a + 64]
        es = [ev[i] for i in ii]
        H = max(1, max(len(e["h"]) for e in es))
        C = max(len(e["c"]) for e in es)
        hi = torch.tensor([e["h"] + [0] * (H - len(e["h"])) for e in es], device="cuda")
        ci = torch.tensor([e["c"] + [0] * (C - len(e["c"])) for e in es], device="cuda")
        safe = hi != 0
        safe[~safe.any(-1), 0] = True
        u = (head.codes @ Z[hi].transpose(-1, -2)).mean(1)
        logit = u[:, None] + head.lam * head.similarity[CAT[ci][:, :, None], CAT[hi][:, None, :]]
        aa = logit.masked_fill(~safe[:, None, :], -torch.inf).softmax(-1)
        ss = (aa * torch.einsum("bhd,bcd->bch", V[hi], V[ci])).sum(-1).cpu().numpy()
        for i, v in zip(ii, ss):
            scores[off[i] : off[i + 1]] = v[: len(ev[i]["c"])]
    mm = np.array([metric(e["labels"], scores[a:b]) for e, a, b in zip(ev, off[:-1], off[1:])])
    np.savez_compressed(O / "coverage_shared.npz", scores=scores, metrics=mm, offsets=off)
    original = np.load(O / "coverage_metrics.npz")
    users = np.array([e["user"] for e in ev])
    H = np.array([len(e["h"]) for e in ev])
    out = []
    for label, mask in [("All", H >= 0), ("Nonempty", H > 0), ("H=50", H == 50)]:
        dd = np.concatenate(
            [original["full"][mask] - mm[mask], mm[mask] - original["category"][mask]], 1
        )
        ci = bootstrap(dd, users[mask], reps=p["bootstrap_reps"])
        out.append(
            dict(
                group=label,
                n=int(mask.sum()),
                shared_metrics=mm[mask].mean(0),
                full_minus_shared=(original["full"][mask] - mm[mask]).mean(0),
                full_minus_shared_CI=ci[:4],
                shared_minus_category=(mm[mask] - original["category"][mask]).mean(0),
                shared_minus_category_CI=ci[4:],
            )
        )
    primary = np.load(O / "shared_followup.npz")
    errs = []
    for i, a, b in zip(p["sample_indices"], primary["offsets"][:-1], primary["offsets"][1:]):
        errs.append(np.max(abs(scores[off[i] : off[i + 1]] - primary["scores"][a:b])))
    save("coverage_shared_summary.json", out)
    save(
        "coverage_shared_execution.json",
        dict(
            seconds=time.perf_counter() - start,
            posthoc=True,
            original_parameters_unchanged=True,
            max_primary_score_roundoff=float(max(errs)),
        ),
    )
    print("COVERAGE_SHARED_DONE", time.perf_counter() - start, flush=True)


if __name__ == "__main__":
    main()

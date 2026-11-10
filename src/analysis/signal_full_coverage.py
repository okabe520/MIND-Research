"""Score uniform/category interventions and training-reference populations on validation."""

from signal_common import *


def main():
    assert not (O / "coverage_scores.npz").exists()
    save(
        "coverage_amendment.json",
        dict(
            posthoc=True,
            primary_sample_retained=2048,
            reason=(
                "Population scoring was empirically inexpensive; assess complete internal "
                "impression coverage without outcome-based resampling. Existing full "
                "predictions reused, simple history aggregations computed without BERT."
            ),
            population_pool_unchanged=True,
            official_dev_used=False,
            maximum_predicted_seconds=900,
        ),
    )
    p = read(O / "protocol.json")
    data = read(D / "full_data.json")
    ev = data["events"]["validation"]
    train = data["events"]["train"]
    cats = np.load(D / "news_category.npy")
    m = load_torch()
    torch, F = m.torch, m.F
    state = torch.load(
        R / "checkpoints" / read(R / "best.json")["file"],
        map_location="cpu",
        weights_only=False,
        mmap=True,
    )
    head = m.MINERHead(torch.from_numpy(np.load(D / "category_glove.npy"))).cuda().eval()
    head.load_state_dict({k[5:]: v for k, v in state["model"].items() if k.startswith("head.")})
    del state
    V = torch.from_numpy(np.load(PREV / "best_news_vectors.npy")).cuda()
    Z = torch.tanh(head.wh(V))
    Q = F.gelu(head.we(V))
    CAT = torch.from_numpy(cats).long().cuda()
    orig = np.load(R / "validation_epoch5.npz")
    off = orig["offsets"]
    allids = sorted({c for e in ev for c in e["c"]})
    N = len(ev)
    start = time.perf_counter()
    E = torch.zeros((500, 19, 32, 768), device="cuda")
    for n, i in enumerate(p["reference_train_event_indices"]):
        hh = train[i]["h"]
        if not hh:
            continue
        ids = torch.tensor(hh, device="cuda")
        a = (head.codes @ Z[ids].T)[None] + head.lam * head.similarity[:, CAT[ids]][:, None, :]
        E[n] = a.softmax(-1) @ V[ids]
    fp = np.zeros((2, len(V)), np.float32)
    for k in np.unique(cats[allids]):
        ids = np.array(allids)[cats[allids] == k]
        er = E[:, int(k)].reshape(500 * 32, 768)
        for j in range(0, len(ids), 128):
            ci = torch.tensor(ids[j : j + 128], device="cuda")
            ind = (er @ V[ci].T).reshape(500, 32, len(ci)).permute(0, 2, 1)
            g = (er @ Q[ci].T).reshape(500, 32, len(ci)).permute(0, 2, 1).softmax(-1)
            s = (g * ind).sum(-1)
            fp[:, ids[j : j + 128]] = torch.stack([s[:200].mean(0), s.mean(0)]).cpu().numpy()
    del E
    torch.cuda.empty_cache()
    values = {k: np.zeros(len(orig["scores"]), np.float32) for k in ["uniform", "category"]}
    order = sorted(range(N), key=lambda i: len(ev[i]["c"]))

    def batch(ii):
        es = [ev[i] for i in ii]
        H = max(1, max(len(e["h"]) for e in es))
        C = max(len(e["c"]) for e in es)
        hi = torch.tensor([e["h"] + [0] * (H - len(e["h"])) for e in es], device="cuda")
        ci = torch.tensor([e["c"] + [0] * (C - len(e["c"])) for e in es], device="cuda")
        valid = hi != 0
        count = valid.sum(-1).clamp_min(1)
        h = V[hi]
        c = V[ci]
        su = torch.einsum("bd,bcd->bc", h.sum(1) / count[:, None], c)
        safe = valid.clone()
        safe[~valid.any(-1), 0] = True
        bias = head.lam * head.similarity[CAT[ci][:, :, None], CAT[hi][:, None, :]]
        a = bias.masked_fill(~safe[:, None, :], -torch.inf).softmax(-1)
        sc = (a * torch.einsum("bhd,bcd->bch", h, c)).sum(-1)
        return su.cpu().numpy(), sc.cpu().numpy()

    t = time.perf_counter()
    batch(order[:64])
    probe = time.perf_counter() - t
    estimate = probe * np.ceil(N / 64)
    save(
        "coverage_cost.json",
        dict(
            unique_candidates=len(allids),
            probe_batch_seconds=probe,
            projected_simple_scoring_seconds=float(estimate),
            note=(
                "Full metrics and bootstrap additional CPU work; population score cost "
                "already empirically small."
            ),
        ),
    )
    if estimate > 900:
        raise RuntimeError("Projected simple inference >900 seconds; stop and report")
    for j in range(0, N, 64):
        ii = order[j : j + 64]
        su, sc = batch(ii)
        for i, a, b in zip(ii, su, sc):
            values["uniform"][off[i] : off[i + 1]] = a[: len(ev[i]["c"])]
            values["category"][off[i] : off[i + 1]] = b[: len(ev[i]["c"])]
    popids = np.concatenate([e["c"] for e in ev])
    values.update(full=orig["scores"], population500=fp[1, popids], population200=fp[0, popids])
    values["personal_residual"] = values["full"] - values["population500"]
    values["attention_residual"] = values["full"] - values["uniform"]
    np.savez_compressed(O / "coverage_scores.npz", **values, offsets=off)
    metrics = {
        k: np.array([metric(e["labels"], v[a:b]) for e, a, b in zip(ev, off[:-1], off[1:])])
        for k, v in values.items()
    }
    assert np.max(abs(metrics["full"] - orig["metrics"])) < 1e-12
    np.savez_compressed(O / "coverage_metrics.npz", **metrics)
    H = np.array([len(e["h"]) for e in ev])
    Dcount = np.array([len(set(cats[e["h"]])) for e in ev])
    users = np.array([e["user"] for e in ev])
    groups = []
    masks = [
        ("All", H >= 0),
        ("Nonempty", H > 0),
        ("H=0", H == 0),
        ("H=1-5", (H >= 1) & (H <= 5)),
        ("H=6-10", (H >= 6) & (H <= 10)),
        ("H=11-20", (H >= 11) & (H <= 20)),
        ("H=21-49", (H >= 21) & (H < 50)),
        ("H=50", H == 50),
        ("D=1", Dcount == 1),
        ("D=2-3", (Dcount >= 2) & (Dcount <= 3)),
        ("D=4-6", (Dcount >= 4) & (Dcount <= 6)),
        ("D>=7", Dcount >= 7),
    ]
    for label, mask in masks:
        contrasts = {}
        for name, a, b in [
            ("full-minus-population", "full", "population500"),
            ("full-minus-uniform", "full", "uniform"),
            ("full-minus-category", "full", "category"),
            ("category-minus-uniform", "category", "uniform"),
        ]:
            vals = metrics[a][mask] - metrics[b][mask]
            contrasts[name] = dict(
                delta=vals.mean(0), CI=bootstrap(vals, users[mask], reps=p["bootstrap_reps"])
            )
        groups.append(
            dict(
                group=label,
                n=int(mask.sum()),
                metrics={k: v[mask].mean(0) for k, v in metrics.items()},
                contrasts=contrasts,
            )
        )
    save("coverage_summary.json", groups)
    # Verify repeated sampled scores changed only by batching/reduction roundoff.
    previous = np.load(O / "scoring_variants.npz")
    oldoff = previous["offsets"]
    checks = {}
    for k in ["uniform", "category", "population200", "population500"]:
        dif = [
            float(np.max(abs(values[k][off[i] : off[i + 1]] - previous[k][a:b])))
            for i, a, b in zip(p["sample_indices"], oldoff[:-1], oldoff[1:])
        ]
        checks[k] = max(dif)
    save(
        "coverage_execution.json",
        dict(
            seconds=time.perf_counter() - start,
            posthoc=True,
            original_primary_untouched=True,
            unique_candidates=len(allids),
            impressions=N,
            reused_full_metrics_match=True,
            sample_score_max_abs_errors=checks,
            attention_correction=(
                "For full coverage formed as saved full minus uniform; independent "
                "original-beta identity verified on preregistered2048."
            ),
            no_training=True,
            official_dev_read=False,
        ),
    )
    print("COVERAGE_DONE", time.perf_counter() - start, flush=True)


if __name__ == "__main__":
    main()

"""Measure score margins, population effects and per-head attention on fixed samples."""

from signal_common import *
from signal_mechanisms import describe, context_summary


def main():
    start = time.perf_counter()
    p = read(O / "protocol.json")
    assert sha(O / "protocol.json") == read(O / "protocol.sha.json")["sha256"]
    data = read(D / "full_data.json")
    events = data["events"]["validation"]
    train = data["events"]["train"]
    cats = np.load(D / "news_category.npy")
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
    Q = F.gelu(head.we(V))
    CAT = torch.from_numpy(cats).long().cuda()
    refstart = time.perf_counter()
    E = torch.zeros((500, 19, 32, 768), device="cuda")
    for n, i in enumerate(p["reference_train_event_indices"]):
        h = train[i]["h"]
        if not h:
            continue
        ids = torch.tensor(h, device="cuda")
        base = head.codes @ Z[ids].T
        bias = head.lam * head.similarity[:, CAT[ids]]
        a = (base[None] + bias[:, None, :]).softmax(-1)
        E[n] = a @ V[ids]
    torch.cuda.synchronize()
    reference_seconds = time.perf_counter() - refstart
    candidate_ids = np.asarray(p["candidate_ids"])
    bycat = {
        int(k): candidate_ids[cats[candidate_ids] == k] for k in np.unique(cats[candidate_ids])
    }
    largest = max(bycat, key=lambda k: len(bycat[k]))
    probe_ids = bycat[largest][:128]
    ix = torch.tensor(probe_ids, device="cuda")

    def pop(k, ix):
        er = E[:, k].reshape(500 * 32, 768)
        ind = (er @ V[ix].T).reshape(500, 32, len(ix)).permute(0, 2, 1)
        g = (er @ Q[ix].T).reshape(500, 32, len(ix)).permute(0, 2, 1).softmax(-1)
        out = (g * ind).sum(-1)
        return torch.stack([out[:200].mean(0), out.mean(0)])

    pop(largest, ix)
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(3):
        pop(largest, ix)
    torch.cuda.synchronize()
    probe_seconds = (time.perf_counter() - t) / 3
    blocks = sum(int(np.ceil(len(v) / 128)) for v in bycat.values())
    projected = blocks * probe_seconds
    cost = dict(
        unique_candidates=len(candidate_ids),
        population_pairs=len(candidate_ids) * 500,
        reference_build_seconds=reference_seconds,
        probe_candidates=len(ix),
        probe_seconds=probe_seconds,
        projected_population_seconds=projected,
        projected_with_5x_margin_seconds=projected * 5,
        blocks=blocks,
        peak_cuda_allocated_MiB=torch.cuda.max_memory_allocated() / 2**20,
        head_only=True,
        no_validation_labels_used_in_reference_or_population_score=True,
    )
    save("population_cost_estimate.json", cost)
    print("POPULATION_COST", json.dumps(cost), flush=True)
    if projected > 900:
        raise RuntimeError(
            "Population inference cost exceeds predeclared 900s; report tradeoff before proceeding"
        )
    popstart = time.perf_counter()
    fp = np.zeros((2, len(V)), np.float32)
    for k, indices in bycat.items():
        for a in range(0, len(indices), 128):
            ids = indices[a : a + 128]
            fp[:, ids] = pop(k, torch.tensor(ids, device="cuda")).cpu().numpy()
    np.savez_compressed(
        O / "population_scores.npz",
        candidate_ids=candidate_ids,
        scores200=fp[0, candidate_ids],
        scores500=fp[1, candidate_ids],
    )
    cost["population_actual_seconds"] = time.perf_counter() - popstart
    # Check population computation against direct head on fixed 3 reference histories x 8 candidates.
    maxpoperror = 0
    for u in range(3):
        hi = train[p["reference_train_event_indices"][u]]["h"] or [0]
        ids = candidate_ids[:8]
        ht = torch.tensor(hi, device="cuda")
        ci = torch.tensor(ids, device="cuda")
        direct, _ = head(V[ht][None], V[ci][None], CAT[ht][None], CAT[ci][None], (ht != 0)[None])
        er = E[u, CAT[ci]]
        ind = (er * V[ci, None]).sum(-1)
        gg = (er * Q[ci, None]).sum(-1).softmax(-1)
        out = (ind * gg).sum(-1)
        maxpoperror = max(maxpoperror, float((out - direct[0]).abs().max()))
    cost["direct_reference_score_max_abs_error"] = maxpoperror
    del E
    torch.cuda.empty_cache()
    save("population_cost_estimate.json", cost)
    original = np.load(R / "validation_epoch5.npz")
    off = original["offsets"]
    stored = original["scores"]
    variants = [
        "full",
        "uniform",
        "category",
        "population500",
        "population200",
        "personal_residual",
        "attention_residual",
        "mean_interest",
    ]
    scores = {v: [] for v in variants}
    meta = []
    brows = []
    errs = []
    identity = []
    metricdelta = []
    from scipy.stats import rankdata

    def correlation(a, b):
        aa = rankdata(a)
        bb = rankdata(b)
        return None if aa.std() == 0 or bb.std() == 0 else float(np.corrcoef(aa, bb)[0, 1])

    for n, i in enumerate(p["sample_indices"]):
        ev = events[i]
        hi = torch.tensor(ev["h"], device="cuda", dtype=torch.long)
        ci = torch.tensor(ev["c"], device="cuda")
        c = V[ci]
        if len(hi):
            h = V[hi]
            hc = CAT[hi]
            cc = CAT[ci]
            un, inv = cc.unique(return_inverse=True)
            u = head.codes @ Z[hi].T
            a = (u[None] + head.lam * head.similarity[un[:, None], hc][:, None, :]).softmax(-1)
            ec = (a @ h)[inv]
            ind = (ec * c[:, None]).sum(-1)
            g = (ec * Q[ci, None]).sum(-1).softmax(-1)
            full = (g * ind).sum(-1)
            uniform = h.mean(0) @ c.T
            acat = (head.lam * head.similarity[cc[:, None], hc]).softmax(-1)
            category = (acat * (h @ c.T).T).sum(-1)
            beta = (g[:, :, None] * a[inv]).sum(1)
            res = (beta * ((h - h.mean(0)) @ c.T).T).sum(-1)
            mean = ind.mean(-1)
            identity.append(float((full - uniform - res).abs().max()))
            j = p["candidate_positions"][str(i)]
            row = describe(head, h, Z[hi], Q[ci[j]], c[j], hc, cc[j], torch, F)
            row.update(index=i, user=ev["user"], candidate_position=j, D=len(set(cats[ev["h"]])))
            brows.append(row)
        else:
            full = uniform = category = res = mean = torch.zeros(len(ci), device="cuda")
        ss = full.cpu().numpy()
        allscore = dict(
            full=ss,
            uniform=uniform.cpu().numpy(),
            category=category.cpu().numpy(),
            population500=fp[1, ev["c"]],
            population200=fp[0, ev["c"]],
            personal_residual=ss - fp[1, ev["c"]],
            attention_residual=res.cpu().numpy(),
            mean_interest=mean.cpu().numpy(),
        )
        for name in variants:
            scores[name].append(allscore[name])
        errs.append(float(np.max(abs(ss - stored[off[i] : off[i + 1]]))))
        metricdelta.append(metric(ev["labels"], ss) - original["metrics"][i])
        center = {k: v - v.mean() for k, v in allscore.items()}
        v0 = center["uniform"]
        va = center["attention_residual"]
        vf = center["full"]
        fpop = center["population500"]
        pers = center["personal_residual"]
        y = np.asarray(ev["labels"])
        order = np.argsort(ss)[::-1]
        row = dict(
            index=i,
            user=ev["user"],
            H=len(ev["h"]),
            D=len(set(cats[ev["h"]])),
            C=len(ci),
            P=int(y.sum()),
            variance={k: float(np.var(v)) for k, v in allscore.items()},
            margin={k: float(v[y == 1].mean() - v[y == 0].mean()) for k, v in allscore.items()},
            spearman_to_full={k: correlation(v, ss) for k, v in allscore.items()},
            top1_changed={k: bool(np.argsort(v)[-1] != order[0]) for k, v in allscore.items()},
            rank_changed_fraction={
                k: float(np.mean(rankdata(v) != rankdata(ss))) for k, v in allscore.items()
            },
            cov_uniform_attention=float(np.mean(v0 * va)),
            cov_population_personal=float(np.mean(fpop * pers)),
            variance_decomposition_error=float(
                abs(np.mean(vf * vf) - np.mean(v0 * v0) - np.mean(va * va) - 2 * np.mean(v0 * va))
            ),
            population_stability_spearman=correlation(
                allscore["population200"], allscore["population500"]
            ),
        )
        meta.append(row)
        if (n + 1) % 512 == 0:
            print("SCORING", n + 1, flush=True)
    flat = {k: np.concatenate(v) for k, v in scores.items()}
    offsets = np.cumsum([0] + [len(x) for x in scores["full"]])
    np.savez_compressed(
        O / "scoring_variants.npz", **flat, offsets=offsets, indices=p["sample_indices"]
    )
    metrics = {
        k: np.array([metric(events[i]["labels"], v) for i, v in zip(p["sample_indices"], vv)])
        for k, vv in scores.items()
    }
    np.savez_compressed(O / "per_impression_metrics.npz", **metrics)
    save("attribution_rows.json", meta)
    save("logit_rows_final.json", brows)
    save("context_final.json", context_summary(head, torch, F))
    save(
        "ab_execution.json",
        dict(
            seconds=time.perf_counter() - start,
            population_cost=cost,
            identity_max_abs_error=max(identity),
            max_saved_score_abs_error=max(errs),
            saved_metric_difference_max=float(np.max(abs(np.array(metricdelta)))),
            saved_metric_difference_impressions=int(
                np.any(abs(np.array(metricdelta)) > 1e-12, axis=1).sum()
            ),
            mode="inference_only",
            official_dev_read=False,
            trained_updates=0,
            peak_cuda_allocated_MiB=torch.cuda.max_memory_allocated() / 2**20,
        ),
    )
    print("AB_DONE", time.perf_counter() - start, flush=True)


if __name__ == "__main__":
    main()

"""Compare shared-content attention with full and category-only scores on fixed samples."""

from signal_common import *


def main():
    assert not (O / "shared_followup.npz").exists()
    save(
        "exploratory_amendment.json",
        dict(
            stage="after_primary_A_B_C_before_shared_component_result",
            reason=(
                "Full vs category conflates shared learned content and head-specific "
                "variation. Remove only centered head-specific content deviations in scoring "
                "to localize that contrast."
            ),
            new_score="softmax_j(mean_k codes_k^T tanh(Wh h_j) + category_bias_j)^T historical_dot_products",
            same_sample=True,
            same_metrics=True,
            same_bootstrap=True,
            posthoc_not_confirmatory=True,
            no_training=True,
            no_architecture_file_change=True,
        ),
    )
    p = read(O / "protocol.json")
    data = read(D / "full_data.json")
    ev = data["events"]["validation"]
    cats = np.load(D / "news_category.npy")
    m = load_torch()
    torch, F = m.torch, m.F
    from shared_attention import SharedAttention
    state = torch.load(
        R / "checkpoints" / read(R / "best.json")["file"],
        map_location="cpu",
        weights_only=False,
        mmap=True,
    )
    head = m.MINERHead(torch.from_numpy(np.load(D / "category_glove.npy"))).cuda().eval()
    head.load_state_dict({k[5:]: v for k, v in state["model"].items() if k.startswith("head.")})
    del state
    shared_attention = SharedAttention(head.codes).eval()
    V = torch.from_numpy(np.load(PREV / "best_news_vectors.npy")).cuda()
    Z = torch.tanh(head.wh(V))
    CAT = torch.from_numpy(cats).long().cuda()
    scores = []
    mets = []
    for i in p["sample_indices"]:
        e = ev[i]
        hi = torch.tensor(e["h"], device="cuda", dtype=torch.long)
        ci = torch.tensor(e["c"], device="cuda")
        if len(hi):
            base = shared_attention(Z[hi])
            un, inv = CAT[ci].unique(return_inverse=True)
            aa = (base + head.lam * head.similarity[un[:, None], CAT[hi]]).softmax(-1)
            ss = ((aa @ V[hi])[inv] * V[ci]).sum(-1).cpu().numpy()
        else:
            ss = np.zeros(len(ci), np.float32)
        scores.append(ss)
        mets.append(metric(e["labels"], ss))
    np.savez_compressed(
        O / "shared_followup.npz",
        scores=np.concatenate(scores),
        offsets=np.cumsum([0] + [len(s) for s in scores]),
        metrics=np.array(mets),
    )
    primary = np.load(O / "per_impression_metrics.npz")
    rows = read(O / "attribution_rows.json")
    H = np.array([r["H"] for r in rows])
    DI = np.array([r["D"] for r in rows])
    users = np.array([r["user"] for r in rows])
    out = []
    mets = np.array(mets)
    masks = [("All", H >= 0), ("Nonempty", H > 0), ("H=50", H == 50), ("D>=7", DI >= 7)]
    for label, mask in masks:
        dd = np.concatenate(
            [primary["full"][mask] - mets[mask], mets[mask] - primary["category"][mask]], 1
        )
        ci = bootstrap(dd, users[mask], reps=p["bootstrap_reps"])
        out.append(
            dict(
                group=label,
                n=int(mask.sum()),
                shared_metrics=mets[mask].mean(0),
                full_minus_shared=(primary["full"][mask] - mets[mask]).mean(0),
                full_minus_shared_CI=ci[:4],
                shared_minus_category=(mets[mask] - primary["category"][mask]).mean(0),
                shared_minus_category_CI=ci[4:],
            )
        )
    save("shared_followup_summary.json", out)
    print("SHARED_FOLLOWUP_DONE", json.dumps(out[0], default=lambda a: a.tolist()), flush=True)


if __name__ == "__main__":
    main()

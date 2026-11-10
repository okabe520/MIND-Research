"""Equation, padding, caching and metric checks for the frozen MINER head."""

import math
import json
from formal_core import ROOT, MINER, batch, active, ranking, torch, np, F


def verify():
    torch.manual_seed(20261023)
    V = torch.randn(16, 7)
    V[0] = 0
    nc = torch.tensor([0, 1, 2, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1])
    cv = torch.randn(4, 5)
    cv[0] = 0
    m = MINER(V, nc, cv, R=3, K=4)
    hi, ci = batch([([1, 2], [3, 4]), ([], [3, 4]), ([1], [3, 4])], device="cpu")
    out, p, _ = m(hi, ci, "3", "paper")
    h = V[[1, 2]].numpy()
    c = V[[3, 4]].numpy()
    wh = m.wh.weight.detach().numpy()
    codes = m.codes.detach().numpy()[:3]
    we = m.we.weight.detach().numpy()
    cat = F.normalize(cv, dim=-1).numpy()
    ref = []
    reg = []

    def softmax(x):
        q = np.exp(x - np.max(x))
        return q / q.sum()

    for n, vec in zip([3, 4], c):
        ee = []
        for code in codes:
            a = np.array(
                [
                    code @ np.tanh(wh @ x) + float(m.lam.detach()) * (cat[nc[j]] @ cat[nc[n]])
                    for j, x in zip([1, 2], h)
                ]
            )
            ee.append(softmax(a) @ h)
        ee = np.array(ee)
        individual = ee @ vec
        qq = we @ vec
        qq = np.array([0.5 * x * (1 + math.erf(x / math.sqrt(2))) for x in qq])
        weights = softmax(ee @ qq)
        ref.append(float(individual @ weights))
        norm = ee / np.linalg.norm(ee, axis=1, keepdims=True)
        reg.append(float((norm @ norm.T).mean()))
    assert np.allclose(out[0].detach().numpy(), ref, atol=2e-6)
    assert abs(float(p[0]) - np.mean(reg)) < 2e-6
    assert torch.equal(out[1], torch.zeros(2))
    _, pair, _ = m(hi, ci, "3", "pair")
    assert abs(float(p[0]) - (1 + 2 * float(pair[0])) / 3) < 2e-6
    _, k1, _ = m(hi, ci, "1", "pair")
    assert torch.equal(k1, torch.zeros(3))
    sample = torch.tensor([[1.2, -0.3, 0.7, 0.1, -0.9]], dtype=torch.float64, requires_grad=True)
    ce = F.cross_entropy(sample, torch.zeros(1, dtype=torch.long))
    ss = sample.detach().numpy()[0]
    nce_ref = -ss[0] + np.log(np.exp(ss - ss.max()).sum()) + ss.max()
    assert abs(float(ce.detach()) - nce_ref) < 1e-12
    (F.cross_entropy(out[:1], torch.zeros(1, dtype=torch.long)) + 0.8 * p[:1].mean()).backward()
    assert all(x.grad is None or bool(torch.isfinite(x.grad).all()) for x in m.parameters())
    with torch.no_grad():
        for mode in ["1", "3", "dynamic"]:
            whole, _, _ = m(hi, ci, mode, "none")
            for i, hh in enumerate([[1, 2], [], [1]]):
                a, b = batch([(hh, [3, 4])], device="cpu")
                ss, _, _ = m(a, b, mode, "none")
                assert torch.allclose(whole[i], ss[0], atol=2e-6)
        m0 = MINER(V, nc, cv, R=3, K=4)
        m0.load_state_dict(m.state_dict())
        m0.lam.zero_()
        nocat, _, _ = m0(hi, ci, "3", "none")
        assert not torch.allclose(out[0], nocat[0], atol=1e-5)
        m._cache = (torch.tanh(m.wh(V)), F.gelu(m.we(V)))
        cached, _, _ = m(hi, ci, "3", "none")
        m._cache = None
        assert torch.allclose(cached, out, atol=2e-6)
        m.prepare_users(hi, "3")
        cached_users, _, _ = m(hi, ci, "3", "none")
        m._user_cache = None
        assert torch.allclose(cached_users, out, atol=2e-6)
        reversed_scores, _, _ = m(hi, ci.flip(1), "3", "none")
        assert torch.allclose(reversed_scores, out.detach().flip(1), atol=2e-6)
    gpuerr = None
    if torch.cuda.is_available():
        gm = MINER(V.cuda(), nc.cuda(), cv.cuda(), R=3, K=4).cuda()
        gm.load_state_dict(m.state_dict())
        gg, _, _ = gm(hi.cuda(), ci.cuda(), "3", "paper")
        gpuerr = float((gg.cpu() - out.detach()).abs().max())
        assert gpuerr < 2e-5
        gm.prepare_users(hi.cuda(), "3")
        gc, _, _ = gm(hi.cuda(), ci.cuda(), "3", "none")
        assert torch.allclose(gc, gg, atol=2e-5)
    assert np.allclose(
        ranking([1, 0, 1], [3, 2, 1]),
        [0.5, (1 + 1 / 3) / 2, 1.5 / (1 + 1 / math.log2(3)), 1.5 / (1 + 1 / math.log2(3))],
    )
    assert np.allclose(
        ranking([1, 0], [0, 0]), [0.5, 0.75, 0.5 + 0.5 / math.log2(3), 0.5 + 0.5 / math.log2(3)]
    )
    real_batch_error = None
    if torch.cuda.is_available() and (ROOT / "runs/32_pair_s20261023.pt").exists():
        data = json.loads((ROOT / "full_data.json").read_text("utf-8"))
        vv = torch.tensor(np.load(ROOT / "bert_cls.npy"), device="cuda")
        nnc = torch.tensor(np.load(ROOT / "news_category.npy"), device="cuda")
        ccv = torch.tensor(np.load(ROOT / "category_glove.npy"), device="cuda")
        real = MINER(vv, nnc, ccv).cuda()
        real.load_state_dict(
            torch.load(ROOT / "runs/32_pair_s20261023.pt", weights_only=True, map_location="cuda")
        )
        sample_events = data["events"]["validation"][:64]
        with torch.no_grad():
            real._cache = (torch.tanh(real.wh(vv)), F.gelu(real.we(vv)))
            aa, bb = batch([(e["h"], e["c"][:5]) for e in sample_events])
            real.prepare_users(aa, "32")
            whole, _, _ = real(aa, bb, "32", "none")
            real._user_cache = None
            pieces = []
            for j in range(0, 64, 16):
                real.prepare_users(aa[j : j + 16], "32")
                part, _, _ = real(aa[j : j + 16], bb[j : j + 16], "32", "none")
                pieces.append(part)
                real._user_cache = None
            real_batch_error = float((whole - torch.cat(pieces)).abs().max())
            assert real_batch_error < 1e-3
    return {
        "numpy_eq1_to5_reference": True,
        "paper_regularizer_includes_diagonal": True,
        "pair_normalization_identity": True,
        "k1_pair_zero": True,
        "empty_history_and_padding_equivalence": True,
        "candidate_permutation_equivariance": True,
        "NCE_equation6": True,
        "finite_backward_gradients": True,
        "projection_cache_equivalent": True,
        "category_reuse_equivalent": True,
        "category_changes_interests_and_scores": True,
        "standard_multi_click_MIND_MRR": True,
        "cuda_cpu_max_error": gpuerr,
        "real_768dim_K32_batch64_vs16_max_error": real_batch_error,
    }


if __name__ == "__main__":
    result = verify()
    (ROOT / "correctness_final.json").write_text(json.dumps(result, indent=2))
    print(result)

"""Independent checks of MINER equations, masks, metrics and gradient accumulation."""

import copy
import json
import math
from miner import ROOT, MINERHead, torch, np, F, official_metrics

torch.manual_seed(20261024)
cv = torch.randn(4, 5)
cv[0] = 0
m = MINERHead(cv, dimension=7, context=3, k=32)
h = torch.randn(3, 4, 7)
h[1] = 0
h[0, 2:] = 0
c = torch.randn(3, 5, 7)
hc = torch.tensor([[1, 2, 0, 0], [0, 0, 0, 0], [1, 2, 3, 1]])
cc = torch.tensor([[1, 2, 3, 2, 1]] * 3)
valid = hc != 0
s, r = m(h, c, hc, cc, valid)
wh = m.wh.weight.detach().numpy()
we = m.we.weight.detach().numpy()
codes = m.codes.detach().numpy()
sim = m.similarity.numpy()


def softmax(x):
    z = np.exp(x - x.max())
    return z / z.sum()


ref = []
regs = []
for j in range(5):
    hh = h[0, :2].numpy()
    candidate = c[0, j].numpy()
    a = np.stack(
        [
            softmax(
                np.array([code @ np.tanh(wh @ hh[t]) + sim[cc[0, j], hc[0, t]] for t in range(2)])
            )
            for code in codes
        ]
    )
    ee = a @ hh
    q = we @ candidate
    q = np.array([0.5 * x * (1 + math.erf(x / math.sqrt(2))) for x in q])
    ref.append((softmax(ee @ q) * (ee @ candidate)).sum())
    nn = ee / np.linalg.norm(ee, axis=-1, keepdims=True)
    regs.append((nn @ nn.T).mean())
assert np.allclose(s[0].detach(), ref, atol=2e-6)
assert np.allclose(r[0].detach(), np.mean(regs), atol=2e-6)
assert torch.equal(s[1], torch.zeros(5)) and r[1] == 0
sp, rp = m(h[:1, :2], c[:1], hc[:1, :2], cc[:1], valid[:1, :2])
assert torch.allclose(sp, s[:1], atol=2e-6) and torch.allclose(rp, r[:1], atol=2e-6)
rev, _ = m(h, c.flip(1), hc, cc.flip(1), valid)
assert torch.allclose(rev, s.flip(1), atol=2e-6)
full = copy.deepcopy(m)
accum = copy.deepcopy(m)
ss, rr = full(h, c, hc, cc, valid)
loss = F.cross_entropy(ss, torch.zeros(3, dtype=torch.long)) + 0.8 * rr.mean()
loss.backward()
for lo, hi in [(0, 1), (1, 3)]:
    ss, rr = accum(h[lo:hi], c[lo:hi], hc[lo:hi], cc[lo:hi], valid[lo:hi])
    (
        (
            F.cross_entropy(ss, torch.zeros(hi - lo, dtype=torch.long), reduction="sum")
            + 0.8 * rr.sum()
        )
        / 3
    ).backward()
errors = {
    n: float((p.grad - dict(accum.named_parameters())[n].grad).abs().max())
    for n, p in full.named_parameters()
}
assert max(errors.values()) < 3e-6, errors
assert np.allclose(
    official_metrics([1, 0, 1], [3.0, 2.0, 1.0]),
    [0.5, 2 / 3, 1.5 / (1 + 1 / math.log2(3)), 1.5 / (1 + 1 / math.log2(3))],
)
assert np.allclose(
    official_metrics([1, 0], [0.0, 0.0]), [0.5, 0.5, 1 / math.log2(3), 1 / math.log2(3)]
)
result = dict(
    numpy_equations_1_to_5_and_regularizer=True,
    empty_history_zero=True,
    padding_equivalence=True,
    candidate_permutation_equivariance=True,
    accumulation_unequal_microbatch_gradient_max_errors=errors,
    official_multi_click_MRR=True,
    official_numpy_sort_ties=True,
    bert_dropout_accumulation_note="Independent BERT occurrence masks retained; no BatchNorm or cross-user coupling",
    full_BERT_gradient_checks="performed separately during feasibility with actual pretrained model",
)
(ROOT / "correctness.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps(result), flush=True)

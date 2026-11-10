"""Allocate interest counts from a frozen attention spectrum and stratified shuffles."""

import json
import time
import hashlib
import collections
import sys
from structural_core import *

sys.stdout.reconfigure(encoding="utf-8")
NEW.mkdir(exist_ok=True)
(NEW / "cache").mkdir(exist_ok=True)
data = json.loads((OLD / "full_data.json").read_text(encoding="utf-8"))
events = data["events"]
assert set(events) == {"train", "validation"}, set(events)
V = torch.tensor(np.load(OLD / "bert_cls.npy"), device="cuda")
NC = torch.tensor(np.load(OLD / "news_category.npy"), device="cuda")
CV = torch.tensor(np.load(OLD / "category_glove.npy"), device="cuda")
# The fixed selector determines allocation without inspecting click labels.
selector_path = OLD / "runs/32_pair_s20261023.pt"
state = torch.load(selector_path, map_location="cuda", weights_only=True)
wh = state["wh.weight"]
codes = state["codes"]
torch.cuda.synchronize()
start = time.perf_counter()
with torch.inference_mode():
    Z = torch.tanh(V @ wh.T)
arrays = {}
record = {}
for phase, ev in events.items():
    H = np.array([len(e["h"]) for e in ev])
    Cs = np.array([len(e["c"]) for e in ev])
    sig = []
    torch.cuda.synchronize()
    t = time.perf_counter()
    for i in range(0, len(ev), 512):
        ee = ev[i : i + 512]
        h = torch.tensor([e["h"] + [0] * (50 - len(e["h"])) for e in ee], device="cuda")
        valid = h != 0
        safe = valid.clone()
        safe[~safe.any(1), 0] = True
        with torch.inference_mode():
            a = (
                (codes @ Z[h].transpose(1, 2))
                .masked_fill(~safe[:, None, :], -torch.inf)
                .softmax(-1)
            )
            eig = torch.linalg.eigvalsh(a.double() @ a.double().transpose(1, 2)).clamp_min(0)
            sigma = eig.sqrt().flip(-1)
            # Numerical Gram roundoff can create spurious sqrt tails; remove only below float64 bound.
            tol = sigma[:, 0:1] * 1e-7
            sigma = sigma.masked_fill(sigma < tol, 0)
            sig.append(sigma.cpu().numpy())
    sigma = np.concatenate(sig)
    # Threshold cumulative singular values, not squared singular-value energy.
    cumulative = sigma.cumsum(1) / sigma.sum(1, keepdims=True)
    phase_arrays = {}
    stats = {}
    for eta, tag in [(0.8, "080"), (0.9, "090"), (0.95, "095")]:
        k = (cumulative < eta).sum(1) + 1
        k[H == 0] = 1
        assert np.all(k <= np.maximum(1, np.minimum(32, H)))
        shuffled = k.copy()
        rng = np.random.default_rng(61261024)
        # Preserve history length and candidate count while shuffling allocated K.
        bins = collections.defaultdict(list)
        for j in range(len(ev)):
            bins[(int(H[j]), int(Cs[j]) if phase == "validation" else 5)].append(j)
        exchangeable = np.zeros(len(ev), bool)
        for ix in bins.values():
            ix = np.asarray(ix)
            if len(set(k[ix])) > 1:
                exchangeable[ix] = True
            shuffled[ix] = k[rng.permutation(ix)]
        assert np.array_equal(np.sort(k), np.sort(shuffled))
        assert np.all(shuffled <= np.maximum(1, np.minimum(32, H)))
        # H*C*k logical work agrees exactly within these strata.
        assert int((k * H * (Cs if phase == "validation" else 5)).sum()) == int(
            (shuffled * H * (Cs if phase == "validation" else 5)).sum()
        )
        phase_arrays["adaptive" + tag] = k.astype(np.int64)
        phase_arrays["shuffle" + tag] = shuffled.astype(np.int64)
        stats[tag] = dict(
            mean_k=float(k.mean()),
            histogram=dict(collections.Counter(map(int, k))),
            changed_fraction=float(np.mean(k != shuffled)),
            exchangeable_fraction=float(exchangeable.mean()),
            exact_histogram=True,
            legal=True,
            logical_weighted_work_matched=True,
            differs_from_length_fraction=float(
                np.mean(k != np.maximum(1, np.floor(np.log2(np.maximum(1, H))).astype(int)))
            ),
        )
    phase_arrays["length"] = np.maximum(1, np.floor(np.log2(np.maximum(1, H)))).astype(np.int64)
    np.savez_compressed(
        NEW / (phase + "_allocations.npz"),
        **phase_arrays,
        singular_values=sigma,
        history_lengths=H,
        candidate_counts=Cs,
    )
    torch.cuda.synchronize()
    record[phase] = dict(
        impressions=len(ev), allocation_seconds=time.perf_counter() - t, policies=stats
    )
    print(phase, json.dumps(record[phase], ensure_ascii=False), flush=True)
mean = record["train"]["policies"]["090"]["mean_k"]
fixed = sorted({1, 2, 4, 8, 16, 32, math.floor(mean), math.ceil(mean)})
record.update(
    selector_checkpoint=str(selector_path),
    selector_sha256=hashlib.sha256(selector_path.read_bytes()).hexdigest(),
    frozen_selector=True,
    selector_category_bias=False,
    thresholds=[0.8, 0.9, 0.95],
    main_threshold=0.9,
    fixed_catalogue=fixed,
    gram_dtype="float64",
    relative_singular_tolerance=1e-7,
    total_seconds=time.perf_counter() - start,
    labels_used_for_allocation=False,
)
(NEW / "allocation_record.json").write_text(json.dumps(record, indent=2), encoding="utf-8")

# Small synthetic NUMERICAL correctness checks only. No recommendation-quality pilot.
torch.manual_seed(311)
vv = torch.randn(8, 6, device="cuda")
vv[0] = 0
nc = torch.tensor([0, 1, 2, 1, 2, 1, 2, 1], device="cuda")
cv = torch.randn(3, 4, device="cuda")
m = StructuralMINER(vv, nc, cv, M=4, R=3).cuda()
hi = torch.tensor([[1, 2, 0], [3, 0, 0], [0, 0, 0]], device="cuda")
ci = torch.tensor([[4, 5], [4, 5], [4, 5]], device="cuda")
ks = [2, 1, 3]
s, p, d = m(hi, ci, ks, details=True)
assert torch.isfinite(s).all() and torch.all(s[2] == 0)
s2, _, _ = m(
    torch.cat([hi, torch.zeros(3, 2, device="cuda", dtype=torch.long)], 1), ci, ks, details=True
)
assert torch.allclose(s, s2, atol=2e-6)
manual = []
for j, k in enumerate(ks):
    h = hi[j]
    mask = h != 0
    mask[0] = True if not mask.any() else mask[0]
    base = m.codes @ torch.tanh(m.wh(vv[h])).T
    out = []
    for c in ci[j]:
        b = m.lam * m.similarity[nc[c], nc[h]]
        a = (base + b).masked_fill(~mask, -torch.inf).softmax(-1)
        a = (m.projection[:k] @ a).masked_fill(~mask, -torch.inf).softmax(-1)
        e = a @ vv[h]
        t = e @ vv[c]
        g = e @ F.gelu(m.we(vv[c]))
        out.append((g.softmax(0) * t).sum())
    manual.append(torch.stack(out))
assert torch.allclose(s, torch.stack(manual), atol=2e-6)
loss = F.cross_entropy(s, torch.zeros(3, device="cuda", dtype=torch.long)) + 0.8 * p.mean()
loss.backward()
assert all(
    v.grad is not None and torch.isfinite(v.grad).all()
    for v in [m.wh.weight, m.codes, m.we.weight, m.lam]
)
assert torch.all(m.codes.grad.norm(dim=1) > 0)
with torch.no_grad():
    a, _, _ = m(hi, ci, [2] * 3, details=True)
    b, _, dd = m(hi, ci, [3] * 3, details=True)
    ix, k, e, t, g, gate = dd[0]
    beta = gate[:, :, -1]
    formula = (1 - beta) * a + beta * t[:, :, -1]
    assert torch.allclose(formula, b, atol=2e-6)
    for row, k0 in enumerate(ks):
        single, _ = m(hi[row : row + 1], ci[row : row + 1], [k0])
        assert torch.allclose(single, s[row : row + 1], atol=2e-6)
    for phase, ev in events.items():
        assert all(
            0 not in e["h"] + e["c"] and len(e["h"]) <= 50 and len(e["c"]) == len(e["labels"])
            for e in ev
        )
    for ep in range(5):
        groups = np.load(OLD / f"groups_epoch{ep}.npy")
        for row in groups:
            e = events["train"][int(row[0])]
            lab = dict(zip(e["c"], e["labels"]))
            assert lab[int(row[1])] == 1 and all(lab[int(n)] == 0 for n in row[2:])
assert max(e["time"] for e in events["train"]) < min(e["time"] for e in events["validation"])
checks = dict(
    manual_forward=True,
    pad_invariance=True,
    empty_history_zero=True,
    all_input_context_gradients=True,
    finite_gradients=True,
    added_interest_formula=True,
    bucket_singleton_equivalence=True,
    full_training_negative_pool_verified=True,
    temporal_split=True,
    spectrum_one_based_count=True,
    exact_legal_shuffle=True,
)
(NEW / "correctness.json").write_text(json.dumps(checks, indent=2))
print("CORRECTNESS PASSED", checks, flush=True)

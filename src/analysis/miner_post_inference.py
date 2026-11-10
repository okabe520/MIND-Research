"""Encode trained news vectors and inspect attention on fixed internal-validation cases."""

from project_paths import resolve as _project_path
import os
import sys
import json
import time
import gc
from pathlib import Path

O = Path(_project_path("assets/audit"))
R = Path(_project_path("assets/fullbert_run"))
B = Path(_project_path("assets/frozen"))
os.environ.update(
    PYTHONDONTWRITEBYTECODE="1",
    MINER_FULL_ROOT=str(O),
    HF_HOME=str(O / "cache/hf"),
    CUDA_CACHE_PATH=str(O / "cache/cuda"),
    TEMP=str(O / "temp"),
    TMP=str(O / "temp"),
)
sys.path.insert(0, _project_path("code/fullbert"))
import miner as m

torch, np, F = m.torch, m.np, m.F
torch.set_grad_enabled(False)


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))


def save(n, x):
    (O / n).write_text(
        json.dumps(
            x,
            ensure_ascii=False,
            indent=2,
            default=lambda v: v.item() if isinstance(v, np.generic) else v.tolist(),
        ),
        encoding="utf-8",
    )


def entropy(p):
    return -(p * p.clamp_min(1e-12).log()).sum(-1)


def main():
    start = time.perf_counter()
    D = read(B / "full_data.json")
    ev = D["events"]["validation"]
    cat = np.load(B / "news_category.npy")
    cv = np.load(B / "category_glove.npy")
    state = torch.load(
        R / "checkpoints" / read(R / "best.json")["file"],
        map_location="cpu",
        weights_only=False,
        mmap=True,
    )
    model = m.FullMINER(torch.from_numpy(cat).long(), torch.from_numpy(cv), checkpointing=False)
    model.load_state_dict(state["model"], strict=True)
    opt = torch.optim.Adam(model.parameters(), lr=2e-5, foreach=False)
    opt.load_state_dict(state["optimizer"])
    assert len(opt.state) == 201
    del opt, state
    gc.collect()
    model = model.cuda().eval()
    tokens = torch.from_numpy(np.load(_project_path("assets/fullbert_inputs/title_ids.npy"))).long()
    mask = torch.from_numpy(np.load(_project_path("assets/fullbert_inputs/title_masks.npy"))).long()
    encstart = time.perf_counter()
    V = torch.zeros((len(tokens), 768), device="cuda")
    with torch.inference_mode():
        for i in range(1, len(tokens), 128):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model.bert(
                    input_ids=tokens[i : i + 128].cuda(), attention_mask=mask[i : i + 128].cuda()
                ).last_hidden_state[:, 0]
            V[i : i + 128] = out.float()
    torch.cuda.synchronize()
    encoding_seconds = time.perf_counter() - encstart
    np.save(O / "best_news_vectors.npy", V.cpu().numpy())
    print("ENCODED", encoding_seconds, flush=True)
    head = model.head
    Z = torch.tanh(head.wh(V))
    Q = F.gelu(head.we(V))
    VN = F.normalize(V, dim=-1)
    pred = np.load(R / "validation_epoch5.npz")
    saved = pred["scores"]
    off = pred["offsets"]
    rng = np.random.default_rng(10252026)
    eligible = np.array([i for i, e in enumerate(ev) if e["h"]])
    sample = np.sort(rng.choice(eligible, min(1536, len(eligible)), replace=False))
    rows = []
    errors = []
    metricdiff = []
    gated = []
    examples = []
    exact_errors = []
    diagnostic_metrics = []
    from sklearn.metrics import roc_auc_score

    sys.path.insert(0, str(Path(__file__).parent))
    from miner_post_audit import metric

    for n, i in enumerate(sample):
        event = ev[int(i)]
        hi = torch.tensor(event["h"], device="cuda")
        ci = torch.tensor(event["c"], device="cuda")
        h = V[hi]
        c = V[ci]
        hc = model.nc[hi]
        cc = model.nc[ci]
        y = np.asarray(event["labels"])
        un, inv = cc.unique(return_inverse=True)
        base = head.codes @ Z[hi].T
        bias = head.lam * head.similarity[un[:, None], hc]
        A = (base[None] + bias[:, None, :]).softmax(-1)
        E = A @ h
        ec = E[inv]
        individual = (ec * c[:, None, :]).sum(-1)
        gate = (ec * Q[ci, None, :]).sum(-1).softmax(-1)
        s = (gate * individual).sum(-1)
        smean = individual.mean(-1)
        smax = individual.max(-1).values
        ss = s.cpu().numpy()
        error = np.max(np.abs(ss - saved[off[i] : off[i + 1]]))
        errors.append(error)
        ranks = np.empty(len(ss), int)
        ranks[np.argsort(ss)[::-1]] = np.arange(1, len(ss) + 1)
        diag = dict(
            index=int(i),
            user=event["user"],
            H=len(hi),
            C=len(ci),
            actual=metric(y, ss),
            mean_diagnostic=metric(y, smean.cpu().numpy()),
            max_diagnostic=metric(y, smax.cpu().numpy()),
            score_norm_correlation=None,
        )
        norms = c.norm(dim=-1).cpu().numpy()
        if np.std(ss) > 1e-9 and np.std(norms) > 1e-9:
            diag["score_norm_correlation"] = float(np.corrcoef(ss, norms)[0, 1])
        diagnostic_metrics.append(diag)
        jj = list(np.flatnonzero(y)) + [int(np.argmax(np.where(y == 0, ss, -np.inf)))]
        counts = np.bincount(cat[event["h"]], minlength=19)
        for j in jj:
            a = A[inv[j]]
            e = ec[j]
            g = gate[j]
            ind = individual[j]
            norm = F.normalize(e, dim=-1)
            gram = norm @ norm.T
            cos = (gram.sum() - 32) / (32 * 31)
            # Directional participation ratio; cannot equal a semantic topic count.
            rank = torch.trace(gram) ** 2 / (gram.square().sum() + 1e-12)
            js = entropy(a.mean(0)) - entropy(a).mean()
            beta = g @ a
            coshist = VN[hi] @ VN[ci[j]]
            top = int(coshist.argmax())
            rawdot = h @ c[j]
            glog = (e * Q[ci[j]]).sum(-1)
            corr = (
                float(np.corrcoef(ind.cpu().numpy(), glog.cpu().numpy())[0, 1])
                if float(ind.std()) > 1e-8 and float(glog.std()) > 1e-8
                else None
            )
            rr = dict(
                index=int(i),
                user=event["user"],
                candidate_position=int(j),
                news_index=int(ci[j]),
                clicked=bool(y[j]),
                rank=int(ranks[j]),
                H=len(hi),
                C=len(ci),
                score=float(s[j]),
                max_interest_score=float(ind.max()),
                mean_interest_score=float(ind.mean()),
                gate_entropy=float(entropy(g)),
                gate_effective=float(entropy(g).exp()),
                max_gate=float(g.max()),
                offdiag_cosine=float(cos),
                direction_participation_rank=float(rank),
                attention_JS=float(js),
                mean_attention_entropy=float(entropy(a).mean()),
                score_std_heads=float(ind.std()),
                gate_score_correlation=corr,
                max_score_head_gate=float(g[ind.argmax()]),
                history_category_frequency=float(counts[int(cc[j])] / len(hi)),
                same_category_attention=float(beta[hc == cc[j]].sum()),
                max_history_cosine=float(coshist[top]),
                best_cosine_history_position=top,
                best_cosine_history_attention=float(beta[top]),
                best_cosine_history_max_head_attention=float(a[:, top].max()),
                best_history_rawdot=float(rawdot.max()),
                convex_decomposition_error=float((beta @ rawdot - s[j]).abs()),
                head_range=float(ind.max() - ind.min()),
                max_cosine_history_id=int(hi[top]),
                candidate_norm=float(c[j].norm()),
                interest_norm_mean=float(e.norm(dim=-1).mean()),
            )
            rows.append(rr)
            if rr["clicked"] and rr["rank"] > 10:
                # Trace stored for a bounded set chosen later using numerical criteria.
                if len(examples) < 150:
                    examples.append(
                        dict(
                            **rr,
                            attention_best_head=a[int(ind.argmax())].cpu().tolist(),
                            gate=g.cpu().tolist(),
                            individual=ind.cpu().tolist(),
                            effective_history_attention=beta.cpu().tolist(),
                            history=event["h"],
                            candidates=event["c"],
                            labels=event["labels"],
                            scores=ss.tolist(),
                        )
                    )
        if n < 24:
            # Direct original head vs algebraic category reuse, both evaluation only.
            direct, _ = model.head(
                h[None],
                c[None],
                hc[None],
                cc[None],
                torch.ones((1, len(hi)), dtype=torch.bool, device="cuda"),
            )
            exact_errors.append(float((direct[0] - s).abs().max()))
        if (n + 1) % 256 == 0:
            print("MECHANISM", n + 1, "score_error", max(errors), flush=True)
    save("mechanism_rows.json", rows)
    save("mechanism_metrics.json", diagnostic_metrics)
    save("case_traces.json", examples)
    save(
        "inference_check.json",
        dict(
            mode="inference_only_no_update",
            seed=10252026,
            nonempty_impressions_population=len(eligible),
            sample_size=len(sample),
            sample_indices=sample.tolist(),
            news_encoded=len(V) - 1,
            encoding_seconds=encoding_seconds,
            total_seconds=time.perf_counter() - start,
            model_and_Adam_state_load_success=True,
            max_saved_prediction_abs_error=max(errors),
            direct_head_vs_category_reuse_max_abs_error=max(exact_errors),
            lambda_value=float(head.lam),
            poly_base_std=float(base.std()),
            category_bias_std_last_impression=float(bias.std()),
            max_convex_decomposition_error=max(r["convex_decomposition_error"] for r in rows),
            peak_cuda_allocated_MiB=torch.cuda.max_memory_allocated() / 2**20,
            official_dev_read=False,
        ),
    )
    print("INFERENCE_DONE", time.perf_counter() - start, flush=True)


if __name__ == "__main__":
    main()

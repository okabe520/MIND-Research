"""Inspect projection saturation and head residuals on fixed diagnostic cases."""

from project_paths import resolve as _project_path
import os
import sys
import json
from pathlib import Path

O = Path(_project_path("assets/audit"))
R = Path(_project_path("assets/fullbert_run"))
B = Path(_project_path("assets/frozen"))
os.environ.update(PYTHONDONTWRITEBYTECODE="1", MINER_FULL_ROOT=str(O))
sys.path.insert(0, _project_path("code/fullbert"))
import miner as m

np, torch, F = m.np, m.torch, m.F
torch.set_grad_enabled(False)


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))


def main():
    state = torch.load(
        R / "checkpoints" / read(R / "best.json")["file"],
        map_location="cpu",
        weights_only=False,
        mmap=True,
    )
    head = m.MINERHead(torch.from_numpy(np.load(B / "category_glove.npy"))).cuda().eval()
    head.load_state_dict({k[5:]: v for k, v in state["model"].items() if k.startswith("head.")})
    del state
    V = torch.from_numpy(np.load(O / "best_news_vectors.npy")).cuda()
    cats = torch.from_numpy(np.load(B / "news_category.npy")).long().cuda()
    D = read(B / "full_data.json")
    ev = D["events"]["validation"]
    idx = read(O / "inference_check.json")["sample_indices"]
    rows = []
    W = head.wh(V)
    Z = torch.tanh(W)
    stats = dict(
        tanh_saturation_fraction=float((Z.abs() > 0.99).float().mean()),
        projected_tanh_std_mean=float(Z.std(0).mean()),
        news_norm_median=float(V[1:].norm(dim=-1).median()),
    )
    for i in idx:
        e = ev[i]
        hi = torch.tensor(e["h"], device="cuda")
        c = e["c"][e["labels"].index(1)]
        h = V[hi]
        base = head.codes @ Z[hi].T
        bias = head.lam * head.similarity[cats[c], cats[hi]]
        a = (base + bias).softmax(-1)
        ee = a @ h
        usermean = h.mean(0)
        res = ee - usermean
        rn = F.normalize(res, dim=-1)
        gn = F.normalize(ee, dim=-1)
        hn = F.normalize(h, dim=-1)
        nh = len(h)
        row = dict(
            index=i,
            H=nh,
            interest_to_history_mean_residual_ratio=float(
                (res.norm(dim=-1) / ee.norm(dim=-1).clamp_min(1e-8)).median()
            ),
            interest_relative_to_head_mean_ratio=float(
                ((ee - ee.mean(0)).norm(dim=-1) / ee.norm(dim=-1).clamp_min(1e-8)).median()
            ),
            residual_interest_offdiag_cosine=float(((rn @ rn.T).sum() - 32) / (32 * 31)),
            history_pair_cosine=float(((hn @ hn.T).sum() - nh) / (nh * (nh - 1)))
            if nh > 1
            else None,
            base_history_std=float(base.std(-1, unbiased=False).mean()),
            category_bias_std=float(bias.std(unbiased=False)),
            head_history_attention_TV=float((a - a.mean(0)).abs().sum(-1).mean() / 2),
        )
        rows.append(row)
    stats["rows"] = rows
    stats["medians"] = {
        k: float(np.median([r[k] for r in rows if r[k] is not None]))
        for k in rows[0]
        if k not in ["index", "H"]
    }
    stats["rank_fidelity"] = {}
    p = np.load(R / "validation_epoch5.npz")
    mm = read(O / "mechanism_metrics.json")
    dm = np.array([np.array(r["actual"]) - p["metrics"][r["index"]] for r in mm])
    stats["rank_fidelity"] = dict(
        impressions_with_any_metric_difference=int(np.sum(np.any(abs(dm) > 1e-12, axis=1))),
        max_metric_difference=float(abs(dm).max()),
        mean_metric_difference=dm.mean(0).tolist(),
    )
    (O / "residual_diagnostics.json").write_text(
        json.dumps(stats, ensure_ascii=False), encoding="utf-8"
    )
    print("RESIDUAL", json.dumps({k: v for k, v in stats.items() if k != "rows"}), flush=True)


if __name__ == "__main__":
    main()

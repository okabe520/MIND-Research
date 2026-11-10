"""Decompose content/category attention and measure interest and gate redundancy."""

from signal_common import *


def context_summary(head, torch, F):
    """Summarize learned code directions and singular-value participation."""
    c = head.codes.detach()
    norm = F.normalize(c, dim=-1)
    sv = torch.linalg.svdvals(c)
    pp = sv / sv.sum()
    eig = sv.square()
    cc = c - c.mean(0)
    return dict(
        lambda_value=float(head.lam),
        code_pair_cosine=float(((norm @ norm.T).sum() - 32) / (32 * 31)),
        code_entropy_rank=float(torch.exp(-(pp * pp.clamp_min(1e-15).log()).sum())),
        code_energy_rank=float(eig.sum().square() / eig.square().sum()),
        code_singular_values=sv.cpu().tolist(),
        code_mean_direction_fraction=float(c.mean(0).norm() / c.norm(dim=-1).mean()),
        centered_code_norm_fraction=float(cc.norm() / c.norm()),
    )


def describe(head, h, z, q, c, hc, cc, torch, F):
    """Decompose one candidate's content/category logits and interest scores.

    h [H, D], z [H, R], q/c [D], hc [H], cc scalar; K=32.
    Logits and attention are [K, H], interests [K, D], and gates [K]."""
    H = len(h)
    if H == 0:
        return dict(H=0, empty=True)
    u = head.codes @ z.T
    # Per-head constant shifts leave softmax unchanged. Center over history.
    uc = u - u.mean(-1, keepdim=True)
    shared = uc.mean(0)
    dev = uc - shared
    bias = head.lam * head.similarity[cc, hc]
    bias = bias - bias.mean()
    a = (uc + bias).softmax(-1)
    acontent = uc.softmax(-1)
    acategory = bias.softmax(-1)
    # a [K, H] -> interests [K, D] -> candidate-specific gate [K].
    e = a @ h
    individual = e @ c
    g = (e @ q).softmax(-1)
    beta = g @ a
    ent = entropy(a, torch)
    av = a.mean(0)
    js = entropy(av, torch) - ent.mean()
    tv = (a - av).abs().sum(-1).mean() / 2
    n = F.normalize(e, dim=-1)
    cos = ((n @ n.T).sum() - 32) / (32 * 31)
    eres = e - h.mean(0)
    normres = eres.norm(dim=-1)
    nr = F.normalize(eres, dim=-1)
    sharedvar = shared.square().mean()
    devvar = dev.square().mean()
    biasvar = bias.square().mean()
    cov = (shared * bias).mean()
    total = (uc + bias).square().mean()
    recon = sharedvar + devvar + biasvar + 2 * cov
    bias_tv = (a - acontent).abs().sum(-1) / 2
    names = [
        "shared_content_variance",
        "specific_content_variance",
        "category_variance",
        "shared_category_covariance",
        "total_logit_variance",
        "logit_variance_identity_error",
        "centered_head_deviation_RMS",
        "attention_JS",
        "attention_TV",
        "attention_entropy",
        "normalized_attention_entropy",
        "attention_uniform_TV",
        "effective_history_entropy",
        "effective_history_count",
        "gate_effective_count",
        "gate_max",
        "interest_pair_cosine",
        "centered_interest_cosine",
        "head_relative_residual",
        "interest_score_std",
        "content_only_JS",
        "category_attention_TV",
        "category_removal_TV_mean",
        "category_removal_TV_std",
        "category_removal_TV_min",
        "category_removal_TV_max",
        "projected_z_within_history_variance",
        "history_pair_cosine",
    ]
    nan = torch.tensor(float("nan"), device=h.device)
    vals = [
        sharedvar,
        devvar,
        biasvar,
        cov,
        total,
        (total - recon).abs(),
        devvar.sqrt(),
        js,
        tv,
        ent.mean(),
        ent.mean() / np.log(H) if H > 1 else nan,
        (a - 1 / H).abs().sum(-1).mean() / 2,
        entropy(beta, torch),
        entropy(beta, torch).exp(),
        entropy(g, torch).exp(),
        g.max(),
        cos,
        ((nr @ nr.T).sum() - 32) / (32 * 31) if bool((normres > 1e-6).all()) else nan,
        ((e - e.mean(0)).norm(dim=-1) / e.norm(dim=-1).clamp_min(1e-12)).median(),
        individual.std(unbiased=False),
        entropy(acontent.mean(0), torch) - entropy(acontent, torch).mean(),
        (av - acategory).abs().sum() / 2,
        bias_tv.mean(),
        bias_tv.std(unbiased=False),
        bias_tv.min(),
        bias_tv.max(),
        z.var(0, unbiased=False).mean(),
        ((F.normalize(h, dim=-1) @ F.normalize(h, dim=-1).T).sum() - H) / (H * (H - 1))
        if H > 1
        else nan,
    ]
    out = torch.stack(vals).cpu().numpy()
    result = dict(H=H, empty=False)
    result.update({k: float(v) if np.isfinite(v) else None for k, v in zip(names, out)})
    return result

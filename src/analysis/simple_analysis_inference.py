"""Separate learned encoder, category coefficient and pooling effects on validation."""

from project_paths import resolve as _project_path
from simple_analysis_common import *
import gc


def main():
    assert read(O / "integrity_verdict.json")["checkA_pass"]
    assert not (O / "new_scores.npz").exists()
    save(
        "reconstruction_gate.json",
        dict(
            before_new_scores=True,
            max_abs_score_tolerance=0.001,
            max_macro_metric_tolerance=0.00005,
            reason=(
                "Match saved BF16 encoder FP32 head predictions before interpreting lambda "
                "intervention; stop if materially inconsistent"
            ),
        ),
    )
    sys.path.insert(0, str(CODE))
    import miner as m
    from validation import cached_scores

    torch, F = m.torch, m.F
    torch.set_grad_enabled(False)
    assert (
        torch.cuda.is_available() and torch.cuda.mem_get_info()[0] >= 2000 * 2**20
    ), "Inference resources insufficient; no other process will be stopped"
    start = time.perf_counter()
    ev = read(D / "full_data.json")["events"]["validation"]
    cat = np.load(D / "news_category.npy")
    cv = np.load(D / "category_glove.npy")
    verdict = read(O / "integrity_verdict.json")
    name = read(NEW / "status.json")["last_verified_checkpoint"]["file"]
    state = torch.load(
        NEW / "checkpoints" / name, map_location="cpu", weights_only=False, mmap=True
    )
    model = m.FullMINER(torch.from_numpy(cat).long(), torch.from_numpy(cv), checkpointing=False)
    model.load_state_dict(state["model"], strict=True)
    del state
    gc.collect()
    model = model.cuda().eval()
    learned = float(model.head.lam)
    original_lambda = verdict["original_lambda"]
    oldstate = torch.load(
        OLD / "checkpoints" / read(OLD / "best.json")["file"],
        map_location="cpu",
        weights_only=False,
        mmap=True,
    )
    assert float(oldstate["model"]["head.lam"]) == original_lambda and torch.equal(
        oldstate["model"]["head.similarity"], model.head.similarity.cpu()
    )
    del oldstate
    gc.collect()
    tokens = torch.from_numpy(np.load(_project_path("assets/fullbert_inputs/title_ids.npy"))).long()
    masks = torch.from_numpy(
        np.load(_project_path("assets/fullbert_inputs/title_masks.npy"))
    ).long()
    V = torch.zeros((len(tokens), 768), device="cuda")
    encstart = time.perf_counter()
    with torch.inference_mode():
        # Exactly the original evaluation order and batch size; no labels used in encoding.
        for i in range(1, len(tokens), 128):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                x = model.bert(
                    input_ids=tokens[i : i + 128].cuda(), attention_mask=masks[i : i + 128].cuda()
                ).last_hidden_state[:, 0]
            V[i : i + 128] = x.float()
            if i % 8192 == 1:
                print("ENCODE", i, "/", len(tokens), flush=True)
    torch.cuda.synchronize()
    encoding_seconds = time.perf_counter() - encstart
    np.save(O / "simplified_news_vectors.npy", V.cpu().numpy())
    W = torch.from_numpy(np.load(AUDIT / "best_news_vectors.npy")).cuda()
    orig = np.load(SIGNAL / "coverage_scores.npz")
    saved = np.load(NEW / "validation_epoch5.npz")
    off = saved["offsets"]
    assert np.array_equal(off, orig["offsets"])
    variants = {
        n: np.zeros_like(saved["scores"])
        for n in [
            "simplified_reconstructed",
            "simplified_lambda0",
            "original_category_simple_lambda",
            "original_category_reconstructed",
        ]
    }
    N = len(ev)
    order = sorted(range(N), key=lambda i: len(ev[i]["c"]))
    attention = []
    begin = time.perf_counter()
    CATS = len(cv)
    relative_edges = torch.tensor([0.5, 0.75, 0.9, 1.1, 1.25, 1.5, 2.0], device="cuda")
    absolute_edges = torch.tensor([0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5], device="cuda")
    relative_hist = torch.zeros(8, dtype=torch.long, device="cuda")
    absolute_hist = torch.zeros_like(relative_hist)
    with torch.inference_mode():
        for p in range(0, N, 16):
            ii = order[p : p + 16]
            ee = [ev[i] for i in ii]
            H = max(1, max(len(e["h"]) for e in ee))
            C = max(len(e["c"]) for e in ee)
            hi = torch.tensor([e["h"] + [0] * (H - len(e["h"])) for e in ee], device="cuda")
            ci = torch.tensor([e["c"] + [0] * (C - len(e["c"])) for e in ee], device="cuda")
            model.head.lam.fill_(learned)
            ss = cached_scores(model, V, hi, ci)
            oc = cached_scores(model, W, hi, ci)
            model.head.lam.zero_()
            uniform = cached_scores(model, V, hi, ci)
            model.head.lam.fill_(original_lambda)
            oo = cached_scores(model, W, hi, ci)
            model.head.lam.fill_(learned)
            for n, v in [
                ("simplified_reconstructed", ss),
                ("simplified_lambda0", uniform),
                ("original_category_simple_lambda", oc),
                ("original_category_reconstructed", oo),
            ]:
                cpu = v.cpu().numpy()
                for idx, row, e in zip(ii, cpu, ee):
                    variants[n][off[idx] : off[idx + 1]] = row[: len(e["c"])]
            valid = hi != 0
            safe = valid.clone()
            safe[~safe.any(-1), 0] = True
            logits = learned * model.head.similarity[:, model.nc[hi]].permute(1, 0, 2)
            a = logits.masked_fill(~safe[:, None, :], -torch.inf).softmax(-1) * valid[:, None, :]
            cnt = valid.sum(-1).clamp_min(1)
            entropy = -(a * a.clamp_min(1e-30).log()).sum(-1)
            effective = entropy.exp() / cnt[:, None]
            tv = 0.5 * (a - valid[:, None, :] / cnt[:, None, None]).abs().sum(-1)
            max_relative = a.max(-1).values * cnt[:, None]
            same = (
                model.nc[hi][:, None, :] == torch.arange(CATS, device="cuda")[None, :, None]
            ) & valid[:, None, :]
            same_mass = (a * same).sum(-1)
            uniform_same = same.sum(-1) / cnt[:, None]
            category_counts = torch.tensor(
                np.stack([np.bincount(cat[e["c"]], minlength=CATS) for e in ee]), device="cuda"
            )
            select = valid[:, None, :].expand_as(a) & (category_counts[:, :, None] > 0)
            weights = category_counts[:, :, None].expand_as(a)[select]
            relative_hist.scatter_add_(
                0,
                torch.bucketize(
                    (a * cnt[:, None, None])[select].contiguous(), relative_edges, right=True
                ),
                weights,
            )
            absolute_hist.scatter_add_(
                0, torch.bucketize(a[select].contiguous(), absolute_edges, right=True), weights
            )
            stats = (
                torch.stack([entropy, effective, tv, max_relative, same_mass, uniform_same], -1)
                .cpu()
                .numpy()
            )
            for row, e, i in zip(stats, ee, ii):
                if not e["h"]:
                    continue
                counts = np.bincount(cat[e["c"]], minlength=CATS)
                for k in np.flatnonzero(counts):
                    attention.append([i, k, len(e["h"]), int(counts[k]), *row[k].tolist()])
            if (p // 16) % 250 == 0:
                print("SCORE", p, N, flush=True)
    np.savez_compressed(O / "new_scores.npz", **variants, offsets=off)
    att = np.array(attention, float)
    np.savez_compressed(
        O / "attention_rows.npz",
        rows=att,
        columns=np.array(
            [
                "impression",
                "category",
                "H",
                "candidate_count",
                "entropy",
                "effective_H_ratio",
                "TV_uniform",
                "max_weight_over_uniform",
                "same_category_mass",
                "uniform_same_category_mass",
            ]
        ),
    )
    save(
        "attention_weight_histograms.json",
        dict(
            grain="candidate-occurrence x valid historical article",
            relative_cutpoints=relative_edges.cpu().tolist(),
            relative_counts=relative_hist.cpu().tolist(),
            absolute_cutpoints=absolute_edges.cpu().tolist(),
            absolute_counts=absolute_hist.cpu().tolist(),
        ),
    )
    allmetrics = {
        name: np.array([metric(e["labels"], v[a:b]) for e, a, b in zip(ev, off[:-1], off[1:])])
        for name, v in variants.items()
    }
    macroerror = float(
        np.max(abs(allmetrics["simplified_reconstructed"].mean(0) - saved["metrics"].mean(0)))
    )
    scoreerror = float(abs(variants["simplified_reconstructed"] - saved["scores"]).max())
    oldscoreerror = float(abs(variants["original_category_reconstructed"] - orig["category"]).max())
    np.savez_compressed(O / "new_metrics.npz", **allmetrics)
    reconstruction = dict(
        simplified_max_score_error=scoreerror,
        simplified_max_macro_metric_error=macroerror,
        original_category_operator_roundoff_max_score=oldscoreerror,
        original_category_operator_metric_delta=(
            allmetrics["original_category_reconstructed"]
            - np.load(SIGNAL / "coverage_metrics.npz")["category"]
        ).mean(0),
    )
    save("prediction_reconstruction.json", reconstruction)
    assert (
        scoreerror < 0.001 and macroerror < 0.00005
    ), "Concrete prediction reconstruction inconsistency: stop interpretation"
    sample = np.load(O / "news_sample.npy")
    np.savez_compressed(
        O / "representation_sample.npz",
        news=sample,
        original=W[sample].cpu().numpy(),
        simplified=V[sample].cpu().numpy(),
    )
    save(
        "inference_execution.json",
        dict(
            encoding_seconds=encoding_seconds,
            head_scoring_seconds=time.perf_counter() - begin,
            total_seconds=time.perf_counter() - start,
            news_encoded=len(tokens) - 1,
            impressions=N,
            lambda_learned=learned,
            lambda_original=original_lambda,
            BERT_parameters_unchanged_during_interventions=True,
            checkpoint_modified=False,
            no_training=True,
            official_dev_labels_used=False,
            peak_cuda_allocated_MiB=torch.cuda.max_memory_allocated() / 2**20,
        ),
    )
    print("INFERENCE_COMPLETE", reconstruction, flush=True)


if __name__ == "__main__":
    main()

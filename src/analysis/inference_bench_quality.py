"""Check full-impression cached scores before comparing inference runtime."""

from inference_bench_common import *


def main():
    assert not (O / "protocol.json").exists(), "Refuse overwrite"
    O.mkdir(exist_ok=True)
    (O / "temp").mkdir(exist_ok=True)
    env = safe_environment()
    save("environment.json", env)
    data = read(D / "full_data.json")
    ev = data["events"]["validation"]
    sample = np.sort(np.random.default_rng(20261026).choice(len(ev), 2048, replace=False)).tolist()
    protocol = dict(
        frozen_before_new_scores_and_timing=True,
        seed=20261026,
        sample_indices=sample,
        quality_population=len(ev),
        benchmark_population=2048,
        batch=16,
        candidate_chunk=32,
        category_pooling=(
            "Both compute all19 category-conditioned pools as in accepted validation; "
            "same batching sorted by candidate count"
        ),
        cached_repeats=9,
        stage_repeats=5,
        cold_head_repeats=3,
        full_pipeline_repeats=3,
        warmup_passes=2,
        bert_batch=128,
        bert_warmup_batches=2,
        cache_policy=(
            "GPU-resident vectors on fixed workload news union; A additionally caches "
            "per-news Z=tanh(WhV),Q=gelu(WeV). Cold construction cost reported. B "
            "genuinely omits projections and interest ops."
        ),
        ranking_timing=(
            "Parsed and padded CPU index batches prepared once outside timing. Timed wall"
            " includes HtoD, history, candidate scores, DtoH, full CPU argsort; excludes "
            "label metrics, model load, network and raw data parsing. Uninstrumented wall"
            " is primary; GPU stage events separate."
        ),
        full_pipeline=(
            "Three paired common-prefix trials: encode unique workload news once/trial, "
            "then execute both alternative branches; totals = measured shared encoding + "
            "separately measured cache build + ranking. This is NOT six independently "
            "encoded pipeline calls."
        ),
        cold_definition=(
            "Empty news feature cache, GPU-resident warm BERT weights; CPU token data/OS "
            "file cache not flushed. Warm feature cache reranks same workload without "
            "BERT."
        ),
        quality_gate=dict(max_abs_score=0.001, max_macro_metric=0.00005),
        bootstrap_reps=1500,
        bootstrap_seed=7402026,
        lambda_tuning=False,
        no_training=True,
    )
    save("protocol.json", protocol)
    save("protocol.sha.json", dict(sha256=sha(O / "protocol.json")))
    best = read(RUN / "best.json")
    cp = RUN / "checkpoints" / best["file"]
    assert sha(cp) == best["sha256"]
    protected = {
        str(p): sha(p)
        for p in [
            cp,
            RUN / "best.json",
            RUN / "status.json",
            RUN / "validation_epoch5.npz",
            AUDIT / "best_news_vectors.npy",
            D / "full_data.json",
            D / "news_category.npy",
            D / "category_glove.npy",
            CODE / "miner.py",
            CODE / "validation.py",
        ]
    }
    save("protected_inputs.json", protected)
    work = workload(ev)
    V = cache_vectors(work)
    cat = torch.from_numpy(work["cats"]).cuda()
    a, b = load_heads()
    predictions = {}
    measures = {}
    start = time.perf_counter()
    for kind, head in [("A", a), ("B", b)]:
        head.cuda()
        cache = prepare(kind, head, V)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        record, pred = rank_pass(kind, head, cache, work, cat)
        predictions[kind] = pred
        measures[kind] = np.array([metric(e["labels"], s) for e, s in zip(ev, pred)])
        del cache
        head.cpu()
        torch.cuda.empty_cache()
    old = np.load(OLD / "coverage_scores.npz")
    oldmetrics = np.load(OLD / "coverage_metrics.npz")
    off = old["offsets"]
    checks = {}
    for kind, key in [("A", "full"), ("B", "category")]:
        scores = np.concatenate(predictions[kind])
        expected = old[key]
        err = float(abs(scores - expected).max())
        meterr = float(abs(measures[kind].mean(0) - oldmetrics[key].mean(0)).max())
        checks[kind] = dict(
            max_score_error=err,
            max_macro_metric_error=meterr,
            actual_metrics=measures[kind].mean(0),
            reference_metrics=oldmetrics[key].mean(0),
        )
        assert err < 0.001 and meterr < 0.00005, (
            "Serious correctness discrepancy; stop benchmarking",
            checks,
        )
    np.savez_compressed(
        O / "quality_scores.npz",
        A=np.concatenate(predictions["A"]),
        B=np.concatenate(predictions["B"]),
        offsets=off,
    )
    np.savez_compressed(O / "quality_metrics.npz", **measures)
    delta = measures["B"] - measures["A"]
    users = np.array([e["user"] for e in ev])
    ci = bootstrap(delta, users)
    result = dict(
        pass_quality_gate=True,
        checks=checks,
        metrics_order=["AUC", "MRR", "nDCG5", "nDCG10"],
        B_minus_A=delta.mean(0),
        relative_percent=100 * delta.mean(0) / measures["A"].mean(0),
        CI95_B_minus_A=ci,
        users=len(set(users)),
        original_lambda=float(a.lam),
        head_parameters_A=sum(p.numel() for p in a.parameters()),
        head_parameters_B=sum(p.numel() for p in b.parameters()),
        all_inference_parameters_frozen=True,
        B_parameter_names=[n for n, p in b.named_parameters()],
        B_modules=[n for n, p in b.named_modules()],
        B_has_no_projections_codes_or_weighted_predictor=True,
        seconds=time.perf_counter() - start,
    )
    save("quality_results.json", result)
    print("QUALITY_GATE_PASS", result, flush=True)


if __name__ == "__main__":
    main()

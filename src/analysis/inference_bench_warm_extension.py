"""Measure additional paired rankings with the BERT feature cache already populated."""

from inference_bench_common import *


def main():
    assert (O / "timing_results.json").exists() and not (
        O / "warm_reliability_extension.json"
    ).exists()
    p = read(O / "protocol.json")
    env = safe_environment()
    save("warm_extension_environment.json", env)
    save(
        "warm_extension_plan.json",
        dict(
            before_additional_measurements=True,
            reason=(
                "Only three warm-pipeline pairs showed B wall CV38.55%; add9 same-workload "
                "pairs, retain all3 original observations. No further BERT encoding."
            ),
            extra_pairs=9,
            first_pair_index=3,
            loops_per_pair=1,
            warmup_passes=2,
            model_encoding_calls=0,
        ),
    )
    ev = read(D / "full_data.json")["events"]["validation"]
    work = workload([ev[i] for i in p["sample_indices"]])
    V = cache_vectors(work)
    cat = torch.from_numpy(work["cats"]).cuda()
    a, b = load_heads()
    heads = {"A": a, "B": b}
    state = torch.load(
        RUN / "checkpoints" / read(RUN / "best.json")["file"],
        map_location="cpu",
        weights_only=False,
        mmap=True,
    )
    model = m.FullMINER(
        torch.from_numpy(np.load(D / "news_category.npy")).long(),
        torch.from_numpy(np.load(D / "category_glove.npy")),
        checkpointing=False,
    )
    model.load_state_dict(state["model"])
    del state
    gc.collect()
    model.requires_grad_(False)
    model.bert.cuda().eval()
    for kind in ["A", "B"]:
        h = heads[kind].cuda()
        cache = prepare(kind, h, V)
        for _ in range(2):
            row, pred = rank_pass(kind, h, cache, work, cat)
            del pred
        del cache
        h.cpu()
        torch.cuda.empty_cache()
    rows = []
    for pair in range(3, 12):
        for kind in ["A", "B"] if pair % 2 == 0 else ["B", "A"]:
            h = heads[kind].cuda()
            cache = prepare(kind, h, V)
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            row, pred = rank_pass(kind, h, cache, work, cat)
            del pred
            rows.append(dict(kind=kind, pair=pair, **row))
            del cache
            h.cpu()
            torch.cuda.empty_cache()
        print("WARM_EXTRA_PAIR", pair, flush=True)
    save(
        "warm_reliability_extension.json",
        dict(
            rows=rows,
            retains_all_original_warm_pairs=True,
            BERT_encoding_executions=0,
            no_training=True,
        ),
    )
    print("WARM_EXTENSION_COMPLETE", flush=True)


if __name__ == "__main__":
    main()

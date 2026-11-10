"""Measure cached ranking and paired BERT-encoding pipelines under one workload."""

from project_paths import resolve as _project_path
from inference_bench_common import *


def sync():
    torch.cuda.synchronize()


def setup_cache(kind, head, V):
    head.cuda()
    sync()
    t = time.perf_counter()
    cache = prepare(kind, head, V)
    sync()
    return cache, time.perf_counter() - t


def memory():
    return dict(
        allocated_MiB=torch.cuda.memory_allocated() / 2**20,
        reserved_MiB=torch.cuda.memory_reserved() / 2**20,
        peak_allocated_MiB=torch.cuda.max_memory_allocated() / 2**20,
        peak_reserved_MiB=torch.cuda.max_memory_reserved() / 2**20,
    )


def main():
    assert read(O / "quality_results.json")["pass_quality_gate"]
    assert not (O / "timing_results.json").exists(), "Do not overwrite benchmark"
    env = safe_environment()
    save("timing_environment.json", env)
    p = read(O / "protocol.json")
    ev = read(D / "full_data.json")["events"]["validation"]
    selected = [ev[i] for i in p["sample_indices"]]
    work = workload(selected)
    save(
        "timing_detail_before_measurement.json",
        dict(
            before_timing=True,
            primary_group_passes=3,
            primary_processed_impressions=3 * work["n"],
            stage_passes=1,
            number_of_primary_pairs=9,
            alternating_A_B_order=True,
            cache_build_and_head_weight_transfer_excluded_from_primary_steady_timing=True,
            CPU_padding_prepared_once=True,
            full_memory_definition=(
                "max(shared_encoder_peak + active head parameter/buffer bytes, measured "
                "branch peak). Shared-prefix derived totals, not separately timed duplicate "
                "encodings."
            ),
        ),
    )
    save(
        "workload.json",
        dict(
            impressions=work["n"],
            unique_news=len(work["ids"]),
            candidate_occurrences=sum(len(e["c"]) for e in selected),
            H_quantiles=np.quantile([len(e["h"]) for e in selected], [0, 0.25, 0.5, 0.75, 1]),
            C_quantiles=np.quantile([len(e["c"]) for e in selected], [0, 0.25, 0.5, 0.75, 1]),
            batch=16,
            candidate_chunk=32,
            padded_CPU_input_bytes=sum(
                h.numel() * h.element_size() + c.numel() * c.element_size()
                for ix, h, c, le in work["batches"]
            ),
            empty_histories=sum(not e["h"] for e in selected),
        ),
    )
    a, b = load_heads()
    heads = {"A": a, "B": b}
    if (O / "cached_benchmark_raw.json").exists():
        # Resume only the uncompleted pipeline experiment; cached timing code/input policy is unchanged.
        previous = read(O / "cached_benchmark_raw.json")
        raw = previous["primary"]
        profiles = previous["stage_profiles"]
        coldheads = previous["cold_head_cache"]
        print("REUSE_COMPLETED_CACHED_BENCHMARK", flush=True)
    else:
        V = cache_vectors(work)
        cat = torch.from_numpy(work["cats"]).cuda()
        warmups = []
        for kind in ["A", "B"]:
            head = heads[kind]
            cache, _ = setup_cache(kind, head, V)
            for _ in range(2):
                rr, pred = rank_pass(kind, head, cache, work, cat)
                del pred
            warmups.append(dict(kind=kind, passes=2))
            del cache
            head.cpu()
            torch.cuda.empty_cache()
        raw = []
        profiles = []
        coldheads = []
        for pair in range(9):
            for kind in ["A", "B"] if pair % 2 == 0 else ["B", "A"]:
                head = heads[kind]
                cache, _ = setup_cache(kind, head, V)
                torch.cuda.empty_cache()
                sync()
                base = memory()
                torch.cuda.reset_peak_memory_stats()
                t = time.perf_counter()
                for repeat in range(3):
                    rr, pred = rank_pass(kind, head, cache, work, cat)
                    del pred
                sync()
                wall = time.perf_counter() - t
                row = dict(
                    kind=kind,
                    pair=pair,
                    wall_seconds=wall,
                    processed_impressions=work["n"] * 3,
                    impressions_per_second=work["n"] * 3 / wall,
                    baseline_allocated_MiB=base["allocated_MiB"],
                    peak_allocated_MiB=torch.cuda.max_memory_allocated() / 2**20,
                    peak_reserved_MiB=torch.cuda.max_memory_reserved() / 2**20,
                    temporary_peak_MiB=(
                        torch.cuda.max_memory_allocated() - base["allocated_MiB"] * 2**20
                    )
                    / 2**20,
                    cache_payload_MiB=sum(t.numel() * t.element_size() for t in cache.values())
                    / 2**20,
                    resources_after=resources(),
                )
                raw.append(row)
                del cache
                head.cpu()
                torch.cuda.empty_cache()
            print("CACHED_PAIR", pair + 1, flush=True)
            save("cached_raw_progress.json", raw)
        for pair in range(5):
            for kind in ["A", "B"] if pair % 2 == 0 else ["B", "A"]:
                head = heads[kind]
                cache, _ = setup_cache(kind, head, V)
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                rr, pred = rank_pass(kind, head, cache, work, cat, instrument=True)
                profiles.append(dict(kind=kind, pair=pair, impressions=work["n"], **rr))
                del pred, cache
                head.cpu()
                torch.cuda.empty_cache()
        for pair in range(3):
            for kind in ["A", "B"]:
                head = heads[kind]
                head.cuda()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                sync()
                t = time.perf_counter()
                cache = prepare(kind, head, V)
                sync()
                prep = time.perf_counter() - t
                rr, pred = rank_pass(kind, head, cache, work, cat)
                coldheads.append(
                    dict(
                        kind=kind,
                        pair=pair,
                        cache_build_seconds=prep,
                        rank_seconds=rr["wall_seconds"],
                        total_seconds=prep + rr["wall_seconds"],
                    )
                )
                del pred, cache
                head.cpu()
                torch.cuda.empty_cache()
        save(
            "cached_benchmark_raw.json",
            dict(primary=raw, stage_profiles=profiles, cold_head_cache=coldheads, warmups=warmups),
        )
        del V, cat
        gc.collect()
        torch.cuda.empty_cache()
    # Shared original trained encoder, loaded once, frozen and warmed without a full encoding pass.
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
    model.load_state_dict(state["model"], strict=True)
    model.requires_grad_(False)
    del state
    gc.collect()
    encoder = model.bert.cuda().eval()
    tokens = torch.from_numpy(np.load(_project_path("assets/fullbert_inputs/title_ids.npy"))).long()
    masks = torch.from_numpy(
        np.load(_project_path("assets/fullbert_inputs/title_masks.npy"))
    ).long()
    ids = torch.from_numpy(work["ids"])
    source = np.load(AUDIT / "best_news_vectors.npy", mmap_mode="r")
    source_vec = np.array(source[work["ids"]])
    q = np.load(O / "quality_scores.npz")
    full_off = q["offsets"]
    qA = q["A"]
    qB = q["B"]
    expected = {
        kind: [array[full_off[i] : full_off[i + 1]] for i in p["sample_indices"]]
        for kind, array in [("A", qA), ("B", qB)]
    }
    boundary = (len(tokens) - 1) // 128 * 128
    terminal = (len(tokens) - 1) % 128
    positions = np.arange(len(ids))
    encoding_batches = []
    for section, size in [
        (positions[work["ids"] <= boundary], 128),
        (positions[work["ids"] > boundary], terminal),
    ]:
        for j in range(0, len(section), size):
            pos = section[j : j + size]
            news = ids[pos]
            padded = torch.cat([news, torch.zeros(size - len(news), dtype=torch.long)])
            encoding_batches.append((pos, padded, len(news)))
    details = dict(
        before_corrected_pipeline_timing=True,
        reason=(
            "Batch-shape probe isolated BF16 source-cache terminal86 vs compact24 "
            "numerical difference; preserve original source batch sizes for both "
            "configurations, padding unused token rows only."
        ),
        source_terminal_batch=terminal,
        reference_full_batch=128,
        actual_news=len(ids),
        encoded_rows_with_padding=sum(len(x) for pos, x, n in encoding_batches),
        added_dummy_rows=sum(len(x) - n for pos, x, n in encoding_batches),
        quality_tolerances_unchanged=True,
        cached_benchmark_unchanged=True,
    )
    if (O / "encoder_batch_policy_amendment.json").exists():
        assert read(O / "encoder_batch_policy_amendment.json") == details
    else:
        save("encoder_batch_policy_amendment.json", details)
    with torch.inference_mode():
        for j in range(2):
            subset = ids[j * 128 : (j + 1) * 128]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                x = encoder(
                    input_ids=tokens[subset].cuda(), attention_mask=masks[subset].cuda()
                ).last_hidden_state[:, 0]
        del x
        sync()
    cold = []
    warm = []
    encodes = []
    checks = []
    cat = torch.from_numpy(work["cats"]).cuda()
    for pair in range(3):
        torch.cuda.empty_cache()
        sync()
        torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        V = torch.zeros((len(ids) + 1, 768), device="cuda")
        with torch.inference_mode():
            for pos, subset, nvalid in encoding_batches:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    x = encoder(
                        input_ids=tokens[subset].cuda(), attention_mask=masks[subset].cuda()
                    ).last_hidden_state[:, 0]
                V[torch.from_numpy(pos).cuda() + 1] = x[:nvalid].float()
        del x
        sync()
        seconds = time.perf_counter() - t
        encmem = memory()
        encodes.append(dict(pair=pair, encoding_seconds=seconds, news=len(ids), **encmem))
        max_vector_error = float(np.max(abs(V[1:].cpu().numpy() - source_vec)))
        for kind in ["A", "B"] if pair % 2 == 0 else ["B", "A"]:
            head = heads[kind]
            head.cuda()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            sync()
            t = time.perf_counter()
            cache = prepare(kind, head, V)
            sync()
            prep = time.perf_counter() - t
            rr, pred = rank_pass(kind, head, cache, work, cat)
            headbytes = sum(
                x.numel() * x.element_size() for x in list(head.parameters()) + list(head.buffers())
            )
            cold.append(
                dict(
                    kind=kind,
                    pair=pair,
                    encoding_seconds=seconds,
                    cache_build_seconds=prep,
                    ranking_seconds=rr["wall_seconds"],
                    total_seconds=seconds + prep + rr["wall_seconds"],
                    impressions_per_second=work["n"] / (seconds + prep + rr["wall_seconds"]),
                    full_peak_allocated_MiB=max(
                        encmem["peak_allocated_MiB"] + headbytes / 2**20, rr["peak_allocated_MiB"]
                    ),
                    full_peak_reserved_MiB_upper_estimate=max(
                        encmem["peak_reserved_MiB"] + headbytes / 2**20, rr["peak_reserved_MiB"]
                    ),
                    branch_peak_allocated_MiB=rr["peak_allocated_MiB"],
                    resources_after=resources(),
                )
            )
            error = max(float(np.max(abs(x - y))) for x, y in zip(pred, expected[kind]))
            check = dict(
                kind=kind, pair=pair, max_vector_error=max_vector_error, max_score_error=error
            )
            if pair == 0:
                mm = np.array([metric(e["labels"], x) for e, x in zip(selected, pred)])
                ref = np.array([metric(e["labels"], x) for e, x in zip(selected, expected[kind])])
                check["max_macro_metric_error"] = float(np.max(abs(mm.mean(0) - ref.mean(0))))
                assert (
                    check["max_macro_metric_error"] < 0.00005
                ), "Full pipeline correctness discrepancy"
            assert error < 0.001, ("Full pipeline score discrepancy; stop", check)
            checks.append(check)
            del pred
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            rw, pred = rank_pass(kind, head, cache, work, cat)
            warm.append(dict(kind=kind, pair=pair, **rw))
            del pred, cache
            head.cpu()
            torch.cuda.empty_cache()
        del V
        gc.collect()
        torch.cuda.empty_cache()
        save(
            "pipeline_raw_progress.json",
            dict(cold=cold, warm=warm, encoding=encodes, correctness=checks),
        )
        print("ENCODING_PAIR", pair + 1, seconds, flush=True)
    assert sha(O / "protocol.json") == read(O / "protocol.sha.json")["sha256"]
    save(
        "timing_results.json",
        dict(
            cached=raw,
            stage_profiles=profiles,
            cold_head_cache=coldheads,
            full_cold_common_prefix=cold,
            full_warm=warm,
            shared_encoding=encodes,
            pipeline_correctness=checks,
            all_parameters_unchanged=True,
            no_training=True,
            independent_encoder_executions=3,
            alternative_full_pipeline_totals="paired shared-prefix assembled measurements",
        ),
    )
    print("TIMING_COMPLETE", flush=True)


if __name__ == "__main__":
    main()

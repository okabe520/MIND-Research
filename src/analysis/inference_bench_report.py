"""Aggregate cached matching and paired BERT-pipeline timing measurements."""

from inference_bench_common import *


def summary(x):
    a = np.array(x, float)
    return dict(
        n=len(a),
        median=float(np.median(a)),
        mean=float(a.mean()),
        std=float(a.std(ddof=1)) if len(a) > 1 else 0.0,
        IQR=np.quantile(a, [0.25, 0.75]).tolist(),
        minimum=float(a.min()),
        maximum=float(a.max()),
        CV_percent=float(a.std(ddof=1) / a.mean() * 100) if len(a) > 1 else 0.0,
    )


def main():
    q = read(O / "quality_results.json")
    t = read(O / "timing_results.json")
    work = read(O / "workload.json")
    environment = read(O / "timing_environment.json")
    p = read(O / "protocol.json")
    n = work["impressions"]
    out = {}
    if (O / "warm_reliability_extension.json").exists():
        t["full_warm"] += read(O / "warm_reliability_extension.json")["rows"]
    for kind in ["A", "B"]:
        raw = [x for x in t["cached"] if x["kind"] == kind]
        stage = [x for x in t["stage_profiles"] if x["kind"] == kind]
        cold = [x for x in t["full_cold_common_prefix"] if x["kind"] == kind]
        warm = [x for x in t["full_warm"] if x["kind"] == kind]
        prep = [x for x in t["cold_head_cache"] if x["kind"] == kind]
        out[kind] = dict(
            cached_group_seconds=summary([x["wall_seconds"] for x in raw]),
            cached_microseconds_per_impression=summary(
                [x["wall_seconds"] / x["processed_impressions"] * 1e6 for x in raw]
            ),
            cached_impressions_per_second=summary([x["impressions_per_second"] for x in raw]),
            history_GPU_seconds_per2048=summary([x["history_GPU_seconds"] for x in stage]),
            matching_GPU_seconds_per2048=summary([x["matching_GPU_seconds"] for x in stage]),
            cpu_sort_seconds_per2048=summary([x["cpu_sort_seconds"] for x in stage]),
            peak_cached_allocated_MiB=max(x["peak_allocated_MiB"] for x in raw),
            peak_cached_reserved_MiB=max(x["peak_reserved_MiB"] for x in raw),
            temporary_peak_MiB=max(x["temporary_peak_MiB"] for x in raw),
            cache_payload_MiB=raw[0]["cache_payload_MiB"],
            head_cache_build_seconds=summary([x["cache_build_seconds"] for x in prep]),
            cold_head_rank_total_seconds=summary([x["total_seconds"] for x in prep]),
            cold_pipeline_seconds=summary([x["total_seconds"] for x in cold]),
            cold_pipeline_impressions_per_second=summary(
                [x["impressions_per_second"] for x in cold]
            ),
            encoding_share=summary([x["encoding_seconds"] / x["total_seconds"] for x in cold]),
            full_peak_allocated_MiB=max(x["full_peak_allocated_MiB"] for x in cold),
            full_reserved_upper_MiB=max(x["full_peak_reserved_MiB_upper_estimate"] for x in cold),
            warm_pipeline_seconds=summary([x["wall_seconds"] for x in warm]),
            warm_pipeline_impressions_per_second=summary(
                [x["impressions_per_second"] for x in warm]
            ),
        )
    ratios = {}
    for name, group, key in [
        ("cached", "cached", "wall_seconds"),
        ("cold_pipeline", "full_cold_common_prefix", "total_seconds"),
        ("warm_pipeline", "full_warm", "wall_seconds"),
    ]:
        rr = t[group]
        pairs = sorted({x["pair"] for x in rr})
        ratios[name] = summary(
            [
                next(x[key] for x in rr if x["pair"] == j and x["kind"] == "A")
                / next(x[key] for x in rr if x["pair"] == j and x["kind"] == "B")
                for j in pairs
            ]
        )
    samples = [x["resources_after"] for x in t["cached"] + t["full_cold_common_prefix"]]
    aggregate = dict(
        by_kind=out,
        paired_speedup_A_over_B=ratios,
        encoding_seconds=summary([x["encoding_seconds"] for x in t["shared_encoding"]]),
        min_sampled_available_RAM_MiB=min(x["RAM_available_MiB"] for x in samples),
        max_sampled_process_RSS_MiB=max(x["process_RSS_MiB"] for x in samples),
        cached_allocator_peak_reduction_percent=(
            1 - out["B"]["peak_cached_allocated_MiB"] / out["A"]["peak_cached_allocated_MiB"]
        )
        * 100,
        temporary_peak_reduction_factor=out["A"]["temporary_peak_MiB"]
        / out["B"]["temporary_peak_MiB"],
        full_allocator_peak_reduction_percent=(
            1 - out["B"]["full_peak_allocated_MiB"] / out["A"]["full_peak_allocated_MiB"]
        )
        * 100,
    )
    save("benchmark_summary.json", aggregate)


if __name__ == "__main__":
    main()

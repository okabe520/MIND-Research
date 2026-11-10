"""Combine two complete workload sweeps and summarize fixed scoring diagnostics."""

from project_paths import resolve as _project_path
import os
import sys
import json
import csv
import math
import zipfile
import shutil
from pathlib import Path

O = Path(os.environ.get("MINER_FINAL_STUDY_OUT", _project_path("assets/final_study")))
os.environ["MINER_INFERENCE_BENCH_OUT"] = str(O)
sys.path.insert(0, str(O))
from final_study import *


def summaries():
    one = read(O / "grid_raw.json")
    two = read(O / "grid_raw_sweep2.json")
    assert len(one) == len(two) == 27
    second = {(r["H"], r["C"], r["batch"]): r for r in two}
    out = []
    for r in sorted(one, key=lambda x: (x["batch"], x["H"], x["C"])):
        other = second[(r["H"], r["C"], r["batch"])]
        row = {k: r[k] for k in ["H", "C", "batch"]}
        for kind in ["A", "B"]:
            w = np.array(r[kind]["wall_seconds"] + other[kind]["wall_seconds"])
            de = np.array(r[kind]["device_seconds"] + other[kind]["device_seconds"])
            su = np.array(r[kind]["cpu_submission_seconds"] + other[kind]["cpu_submission_seconds"])
            st = np.array(r[kind]["stage_seconds"] + other[kind]["stage_seconds"])
            row[kind] = dict(
                median_ms=float(np.median(w) * 1000),
                mean_ms=float(w.mean() * 1000),
                sd_ms=float(w.std(ddof=1) * 1000),
                IQR_ms=(np.quantile(w, [0.25, 0.75]) * 1000).tolist(),
                CV=float(w.std(ddof=1) / w.mean()),
                throughput=float(r["batch"] / np.median(w)),
                device_median_ms=float(np.median(de) * 1000),
                cpu_submission_median_ms=float(np.median(su) * 1000),
                history_median_ms=float(np.median(st[:, 0]) * 1000),
                matching_median_ms=float(np.median(st[:, 1]) * 1000),
                peak_allocated_MiB=max(
                    r[kind]["peak_allocated_MiB"], other[kind]["peak_allocated_MiB"]
                ),
                peak_reserved_MiB=max(
                    r[kind]["peak_reserved_MiB"], other[kind]["peak_reserved_MiB"]
                ),
                temporary_MiB=max(r[kind]["temporary_MiB"], other[kind]["temporary_MiB"]),
            )
        row["speedup"] = row["A"]["median_ms"] / row["B"]["median_ms"]
        row["GPU_interval_ratio"] = row["A"]["device_median_ms"] / row["B"]["device_median_ms"]
        row["sweep_ratios"] = [
            float(np.median(rr["A"]["wall_seconds"]) / np.median(rr["B"]["wall_seconds"]))
            for rr in [r, other]
        ]
        out.append(row)
    save("grid_summary.json", out)
    with (O / "grid_summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        fields = ["batch", "H", "C", "speedup", "GPU_interval_ratio"] + [
            k + "_" + n for k in ["A", "B"] for n in out[0][k] if n != "IQR_ms"
        ]
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        for row in out:
            wr.writerow(
                {
                    **{k: row[k] for k in fields if k in row},
                    **{
                        k + "_" + n: v
                        for k in ["A", "B"]
                        for n, v in row[k].items()
                        if n != "IQR_ms"
                    },
                }
            )
    pp = {}
    for kind in ["A", "B"]:
        rows = read(O / ("profile_" + kind + ".json"))
        trace = read(O / ("profile_" + kind + "_trace.json"))
        kernel = [x for x in trace["traceEvents"] if x.get("cat") == "kernel"]
        memcpy = [x for x in trace["traceEvents"] if str(x.get("cat", "")).startswith("gpu_memcpy")]
        pp[kind] = dict(
            top_operators=sorted(
                [x for x in rows if x["key"].startswith("aten::")],
                key=lambda x: x["self_device_us"],
                reverse=True,
            )[:12],
            kernel_count=len(kernel),
            kernel_total_us=sum(x.get("dur", 0) for x in kernel),
            memcpy_count=len(memcpy),
            cpu_launch_count=sum(x["count"] for x in rows if "cudaLaunchKernel" in x["key"]),
            stage_ranges=[x for x in rows if x["key"].startswith(("history_", "matching_"))],
        )
    save("profile_summary.json", pp)


def extra():
    # Registered definitions reused. Shared-content score already exists; no model execution.
    ev = read(D / "full_data.json")["events"]["validation"]
    cat = np.load(D / "news_category.npy")
    features = np.load(O / "group_features.npz")
    z = np.load(OLDOUT / "quality_metrics.npz")
    A = z["A"][:, 3]
    B = z["B"][:, 3]
    shared = np.load(OLD / "coverage_shared.npz")["metrics"][:, 3]
    rel = features["relation"]
    users = np.array([e["user"] for e in ev])
    H = features["H"]
    route = []
    q = []
    for e in ev:
        ct = np.bincount(cat[e["h"]], minlength=19)
        f = ct[cat[e["c"]]] / max(1, len(e["h"]))
        q.append((f >= 0.2).mean() if e["h"] else 0)
        route.append(bool(e["h"]) and bool((f >= 0.2).any()))
    route = np.array(route)
    q = np.array(q)
    p = route.mean()
    base = read(OLDOUT / "benchmark_summary.json")
    rows = []
    for name, mask in [
        ("all", np.ones(len(ev), bool)),
        ("clicked frequent", rel == "frequent"),
        ("clicked rare", rel == "rare"),
        ("clicked absent", rel == "absent"),
    ]:
        ci = bootstrap(
            np.column_stack(
                [
                    A[mask] - shared[mask],
                    shared[mask] - B[mask],
                    A[mask] - B[mask],
                    np.zeros(mask.sum()),
                ]
            ),
            users[mask],
        )
        rows.append(
            dict(
                group=name,
                n=int(mask.sum()),
                A_minus_shared=float((A[mask] - shared[mask]).mean()),
                shared_minus_B=float((shared[mask] - B[mask]).mean()),
                A_minus_B=float((A[mask] - B[mask]).mean()),
                CI95=ci[:3],
            )
        )
    ratio = 2.5654355934197794
    route_times = []
    hc = [cat[e["h"]] for e in ev]
    cc = [cat[e["c"]] for e in ev]
    for rep in range(9):
        t = time.perf_counter()
        actual = [
            bool(len(h)) and bool((np.bincount(h, minlength=19)[c] >= 0.2 * len(h)).any())
            for h, c in zip(hc, cc)
        ]
        route_times.append((time.perf_counter() - t) / len(ev))
        assert np.array_equal(actual, route)
    cost = p + (1 - p) / ratio
    with_cpu = cost + np.median(route_times) / 0.0002082297
    save(
        "mechanism_and_routing.json",
        dict(
            posthoc_shared_content_analysis=True,
            shared_rows=rows,
            exposure_rule=(
                "Full A iff any candidate category has history frequency>=0.2 and nonempty "
                "history; fixed existing frequency definition; no threshold search; no routed"
                " score evaluation"
            ),
            full_route_fraction=float(p),
            full_route_impressions=int(route.sum()),
            candidate_full_fraction_occurrence_weighted=float(
                sum(len(e["c"]) * x for e, x in zip(ev, q)) / sum(len(e["c"]) for e in ev)
            ),
            candidate_full_fraction_impression_mean=float(q.mean()),
            idealized_cost_ratio_to_all_A=float(cost),
            idealized_speedup_over_all_A=float(1 / cost),
            routing_cost_measured=True,
            CPU_routing_seconds_per_impression=route_times,
            scenario_cost_ratio_with_CPU_routing=float(with_cpu),
            scenario_speedup_with_CPU_routing=float(1 / with_cpu),
            cost_caveat=(
                "uses old global cached speed ratio and 208.2297 us A amortized latency, "
                "ignores workload mix/batching/branch cost; arithmetic scenario, not measured"
                " routed throughput; CPU rule times exclude cached category extraction and "
                "assume no overlap"
            ),
            no_label_routing=True,
            no_rule_tuning=True,
        ),
    )
    print("SYNTHESIS_DONE", flush=True)


if __name__ == "__main__":
    summaries()
    extra()

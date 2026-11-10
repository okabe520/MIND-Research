"""Quality subgroups and the history/candidate/batch-size inference workload grid."""

from project_paths import resolve as _project_path
import os
import sys
import json
import time
import hashlib
import shutil
import gc
import itertools
import subprocess
from pathlib import Path

OUT = Path(os.environ.get("MINER_FINAL_STUDY_OUT", _project_path("assets/final_study")))
os.environ["MINER_INFERENCE_BENCH_OUT"] = str(OUT)
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.path.insert(0, _project_path("code/analysis"))
from inference_bench_common import *

torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
OLDOUT = Path(_project_path("assets/inference_benchmark"))


def init():
    assert not (OUT / "protocol.json").exists(), "Refuse overwrite existing analysis"
    OUT.mkdir(exist_ok=True)
    (OUT / "temp").mkdir(exist_ok=True)
    (OUT / "cache").mkdir(exist_ok=True)
    p = dict(
        date="2026-11-07",
        grid=dict(H=[5, 20, 50], C=[5, 20, 100], B=[1, 16, 64]),
        seed=20261107,
        grid_repeats=9,
        inner_repeats=10,
        warmup=5,
        precision="FP32 head/vector; TF32 off",
        cache="fixed real-news union; A Z/Q cached; B no projections",
        inputs=(
            "first H history and first C candidates from seed-shuffled real validation "
            "exposures with H>=50,C>=100; 64 source exposures; controlled cost workload, "
            "not quality evaluation"
        ),
        wall=(
            "CPU IDs to GPU, history, matching, scores to CPU, full argsort; one batch; "
            "synchronized; model/cache build and input preparation excluded"
        ),
        GPU=(
            "separate 5 CUDA-event device-resident repeats; CPU submission wall also "
            "recorded; not subtracted from main wall"
        ),
        quality=dict(
            source="existing complete validation metrics and scores; no BERT forward",
            history=[0, 5, 20, 50],
            distinct_categories=[1, 3, 6, 19],
            entropy_nats=[0.5, 1, 1.5, 100],
            candidate_count=[10, 30, 60, 100000],
            candidate_relationship=(
                "full impression metrics grouped by ALL positive candidates "
                "absent/rare/frequent or mixed; rare=0<f<0.2, frequent=f>=0.2 in history; "
                "empty separate. Labels only diagnostic, never routing."
            ),
            bootstrap=1500,
            seed=20261108,
            multiplicity=(
                "all nontrivial subgroup pointwise bootstrap CI plus Bonferroni normal "
                "cluster CI over all subgroup rows"
            ),
            minimum_reporting=100,
            stageE=(
                "only n>=1500,users>=1000,A-B>=0.002 and simultaneous CI excludes0; "
                "feasibility only, no routing fit"
            ),
        ),
        no_training=True,
        no_dev_labels=True,
    )
    save("protocol.json", p)
    save("protocol_sha.json", {"sha256": sha(OUT / "protocol.json")})
    protected = read(OLDOUT / "protected_inputs.json")
    protected.update(
        {
            str(OLDOUT / n): sha(OLDOUT / n)
            for n in [
                "quality_scores.npz",
                "quality_metrics.npz",
                "quality_results.json",
                "benchmark_summary.json",
            ]
        }
    )
    save("protected_inputs.json", protected)
    shutil.copy2(__file__, OUT / "final_study.py")
    shutil.copy2(
        OLDOUT / "analysis_code/inference_bench_common.py", OUT / "inference_bench_common.py"
    )
    print("PROTOCOL_FROZEN", flush=True)


def quality():
    from scipy.special import ndtri

    ev = read(D / "full_data.json")["events"]["validation"]
    cat = np.load(D / "news_category.npy")
    z = np.load(OLDOUT / "quality_metrics.npz")
    A = z["A"][:, 3]
    B = z["B"][:, 3]
    delta = B - A
    with np.load(OLDOUT / "quality_scores.npz") as packed:
        s = {k: packed[k] for k in packed.files}
    assert len(s["offsets"]) == len(ev) + 1
    H = np.array([len(e["h"]) for e in ev])
    C = np.array([len(e["c"]) for e in ev])
    distinct = []
    entropy = []
    relations = []
    frac = []
    for e in ev:
        hc = cat[e["h"]]
        counts = np.bincount(hc, minlength=19)
        p = counts[counts > 0] / max(1, len(hc))
        distinct.append(len(p))
        entropy.append(float(-(p * np.log(p)).sum()))
        f = counts[cat[e["c"]]] / max(1, len(hc))
        frac.append(f)
        pos = f[np.array(e["labels"]) == 1]
        r = np.where(pos == 0, "absent", np.where(pos >= 0.2, "frequent", "rare"))
        relations.append("empty" if not len(hc) else r[0] if len(set(r)) == 1 else "mixed")
    distinct = np.array(distinct)
    entropy = np.array(entropy)
    relations = np.array(relations)
    users = np.array([e["user"] for e in ev])
    groups = []

    def add(fam, name, mask):
        groups.append((fam, name, np.asarray(mask)))

    add("history", "H=0", H == 0)
    add("history", "H=1-5", (H >= 1) & (H <= 5))
    add("history", "H=6-20", (H >= 6) & (H <= 20))
    add("history", "H>20", H > 20)
    for name, mask in [
        ("D=1", distinct == 1),
        ("D=2-3", (distinct >= 2) & (distinct <= 3)),
        ("D=4-6", (distinct >= 4) & (distinct <= 6)),
        ("D>=7", distinct >= 7),
    ]:
        add("diversity", name, mask)
    for lo, hi in [(0, 0.5), (0.5, 1), (1, 1.5), (1.5, 100)]:
        add("entropy", f"entropy {lo}-{hi}", (H > 0) & (entropy >= lo) & (entropy < hi))
    for lo, hi in [(1, 10), (11, 30), (31, 60), (61, 100000)]:
        add("candidates", f"C={lo}-{hi}", (C >= lo) & (C <= hi))
    for r in ["empty", "absent", "rare", "frequent", "mixed"]:
        add("clicked_category", r, relations == r)
    # Additional pre-inference composition groups: all candidates present/absent/mixed.
    present = np.array([float((f > 0).mean()) for f in frac])
    add("candidate_composition", "all absent", (H > 0) & (present == 0))
    add("candidate_composition", "all present", (H > 0) & (present == 1))
    add("candidate_composition", "mixed", (H > 0) & (present > 0) & (present < 1))
    rng = np.random.default_rng(20261108)
    rows = []
    M = len(groups)
    zc = float(ndtri(1 - 0.05 / (2 * M)))
    for fam, name, mask in groups:
        ix = np.where(mask)[0]
        n = len(ix)
        if n == 0:
            continue
        u, ui = np.unique(users[ix], return_inverse=True)
        ct = np.bincount(ui)
        sm = np.bincount(ui, weights=delta[ix])
        mu = float(delta[ix].mean())
        se = (
            float(np.sqrt(len(u) / (len(u) - 1) * np.square(sm - mu * ct).sum()) / n)
            if len(u) > 1
            else 0.0
        )
        boot = []
        if n >= 100:
            for _ in range(1500):
                j = rng.integers(len(u), size=len(u))
                boot.append(sm[j].sum() / ct[j].sum())
        row = dict(
            family=fam,
            group=name,
            n=n,
            users=len(u),
            A=float(A[ix].mean()),
            B=float(B[ix].mean()),
            delta=mu,
            ci95=np.quantile(boot, [0.025, 0.975]).tolist() if boot else None,
            simultaneous_ci=[mu - zc * se, mu + zc * se],
            cluster_SE=se,
            contribution=float(delta[ix].sum() / len(ev)),
            fraction_changed=float((abs(delta[ix]) > 1e-12).mean()),
        )
        row["stageE_credible"] = (
            n >= 1500 and len(u) >= 1000 and mu <= -0.002 and row["simultaneous_ci"][1] < 0
        )
        rows.append(row)
    # Candidate-category DCG contributions retain full ranking/IDCG, never rerank subsets.
    contribution = np.zeros((len(ev), 3, 2))
    support = np.zeros((len(ev), 3), bool)
    for i, e in enumerate(ev):
        y = np.asarray(e["labels"])
        f = frac[i]
        typ = np.where(f == 0, 0, np.where(f >= 0.2, 2, 1))
        den = (np.sort(y)[::-1][:10] / np.log2(np.arange(min(10, len(y))) + 2)).sum()
        for t in range(3):
            support[i, t] = bool(np.any((typ == t) & (y == 1)))
        for j, key in enumerate(["A", "B"]):
            sc = s[key][s["offsets"][i] : s["offsets"][i + 1]]
            order = np.argsort(sc)[::-1][:10]
            gain = y[order] / np.log2(np.arange(len(order)) + 2) / den
            for t in range(3):
                contribution[i, t, j] = gain[typ[order] == t].sum()
    assert (
        np.max(abs(contribution[:, :, 0].sum(1) - A)) < 1e-12
        and np.max(abs(contribution[:, :, 1].sum(1) - B)) < 1e-12
    )
    cr = []
    for t, name in enumerate(["absent", "rare", "frequent"]):
        cr.append(
            dict(
                category=name,
                n_with_positive=int(support[:, t].sum()),
                n_nonempty_with_positive=int((support[:, t] & (H > 0)).sum()),
                A_contribution=float(contribution[:, t, 0].mean()),
                B_contribution=float(contribution[:, t, 1].mean()),
                delta=float((contribution[:, t, 1] - contribution[:, t, 0]).mean()),
            )
        )
    # Independent metric spot check from existing scores, no inference.
    spot = np.sort(np.random.default_rng(91).choice(len(ev), 64, False))
    err = 0
    for i in spot:
        for key in ["A", "B"]:
            err = max(
                err,
                float(
                    abs(
                        metric(ev[i]["labels"], s[key][s["offsets"][i] : s["offsets"][i + 1]])
                        - z[key][i]
                    ).max()
                ),
            )
    assert err < 1e-12
    save(
        "quality_subgroups.json",
        dict(
            n=len(ev),
            users=len(set(users)),
            A=A.mean(),
            B=B.mean(),
            delta=delta.mean(),
            rows=rows,
            category_contributions=cr,
            multiple_tests=M,
            z_bonferroni=zc,
            spot_check_max_error=err,
            stageE_eligible=[r["group"] for r in rows if r["stageE_credible"]],
        ),
    )
    np.savez_compressed(
        OUT / "group_features.npz",
        H=H,
        C=C,
        D=distinct,
        entropy=entropy,
        relation=relations,
        candidate_present_fraction=present,
    )
    print("QUALITY_DONE", len(rows), flush=True)


def bench():
    sweep = int(os.environ.get("MINER_STUDY_SWEEP", "1"))
    suffix = "" if sweep == 1 else "_sweep2"
    save("environment" + suffix + ".json", safe_environment())
    ev = read(D / "full_data.json")["events"]["validation"]
    eligible = [i for i, e in enumerate(ev) if len(e["h"]) >= 50 and len(e["c"]) >= 100]
    assert len(eligible) >= 64
    chosen = np.random.default_rng(20261107).choice(eligible, 64, False).tolist()
    es = [ev[i] for i in chosen]
    w = workload(es)
    V = cache_vectors(w)
    cat = torch.from_numpy(w["cats"]).cuda()
    mp = np.zeros(len(np.load(D / "news_category.npy")), np.int64)
    mp[w["ids"]] = np.arange(1, len(w["ids"]) + 1)
    if sweep == 1:
        save(
            "workload.json",
            dict(
                source_indices=chosen,
                eligible=len(eligible),
                news_union=len(w["ids"]),
                cache_MiB=V.numel() * 4 / 2**20,
            ),
        )
    a, b = load_heads()
    heads = {"A": a, "B": b}
    results = []
    # Largest case first for feasibility, then full fixed lexicographic grid; no omissions.
    grid = list(itertools.product([5, 20, 50], [5, 20, 100], [1, 16, 64]))
    order = [(50, 100, 64)] + [x for x in grid if x != (50, 100, 64)]
    if sweep == 2:
        order = order[::-1]

    def inputs(H, C, B):
        return torch.tensor(mp[np.array([e["h"][:H] for e in es[:B]])]), torch.tensor(
            mp[np.array([e["c"][:C] for e in es[:B]])]
        )

    for H, C, B in order:
        h, c = inputs(H, C, B)
        records = {}
        # Pair order alternates across configurations, within each method all repeated trials.
        original_position = ([(50, 100, 64)] + [x for x in grid if x != (50, 100, 64)]).index(
            (H, C, B)
        )
        for kind in ["A", "B"] if (original_position + sweep - 1) % 2 == 0 else ["B", "A"]:
            head = heads[kind].cuda()
            cache = prepare(kind, head, V)
            fnH = history_A if kind == "A" else history_B
            fnC = match_A if kind == "A" else match_B

            def wallrun():
                hi = h.cuda()
                ci = c.cuda()
                u = fnH(head, cache, hi, cat)
                sc = fnC(head, cache, u, ci, cat)
                out = sc.cpu().numpy()
                np.argsort(out, axis=1)
                return out

            for _ in range(5):
                wallrun()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            base = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            wall = []
            for rep in range(9):
                torch.cuda.synchronize()
                t = time.perf_counter()
                for _ in range(10):
                    out = wallrun()
                torch.cuda.synchronize()
                wall.append((time.perf_counter() - t) / 10)
            peak = torch.cuda.max_memory_allocated() / 2**20
            reserved = torch.cuda.max_memory_reserved() / 2**20
            hi = h.cuda()
            ci = c.cuda()
            device = []
            submit = []
            stages = []
            for rep in range(5):
                torch.cuda.synchronize()
                aa = torch.cuda.Event(enable_timing=True)
                bb = torch.cuda.Event(enable_timing=True)
                cc = torch.cuda.Event(enable_timing=True)
                t = time.perf_counter()
                aa.record()
                u = fnH(head, cache, hi, cat)
                bb.record()
                score = fnC(head, cache, u, ci, cat)
                cc.record()
                submit.append(time.perf_counter() - t)
                cc.synchronize()
                device.append(aa.elapsed_time(cc) / 1000)
                stages.append([aa.elapsed_time(bb) / 1000, bb.elapsed_time(cc) / 1000])
                del u, score
            records[kind] = dict(
                wall_seconds=wall,
                device_seconds=device,
                cpu_submission_seconds=submit,
                stage_seconds=stages,
                peak_allocated_MiB=peak,
                peak_reserved_MiB=reserved,
                temporary_MiB=peak - base / 2**20,
                throughput=B / np.median(wall),
                sample_scores=out.flatten()[:4].tolist(),
            )
            del cache, hi, ci
            head.cpu()
            torch.cuda.empty_cache()
        results.append(dict(H=H, C=C, batch=B, **records))
        save("grid_raw" + suffix + ".json", results)
        print(
            "GRID",
            H,
            C,
            B,
            "ratio",
            round(
                np.median(records["A"]["wall_seconds"]) / np.median(records["B"]["wall_seconds"]), 3
            ),
            flush=True,
        )
    save("resources_after_grid" + suffix + ".json", resources())
    if sweep == 2:
        return
    # Small device-resident operator profile; only H50 C100 B16, three passes each.
    h, c = inputs(50, 100, 16)
    hi = h.cuda()
    ci = c.cuda()
    for kind in ["A", "B"]:
        head = heads[kind].cuda()
        cache = prepare(kind, head, V)
        fh = history_A if kind == "A" else history_B
        fc = match_A if kind == "A" else match_B
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            record_shapes=True,
            profile_memory=True,
        ) as prof:
            for _ in range(3):
                with torch.profiler.record_function("history_" + kind):
                    u = fh(head, cache, hi, cat)
                with torch.profiler.record_function("matching_" + kind):
                    sc = fc(head, cache, u, ci, cat)
            torch.cuda.synchronize()
        rows = []
        for x in prof.key_averages():
            rows.append(
                dict(
                    key=x.key,
                    count=x.count,
                    cpu_total_us=x.cpu_time_total,
                    self_cpu_us=x.self_cpu_time_total,
                    device_total_us=x.device_time_total,
                    self_device_us=x.self_device_time_total,
                    self_device_memory_bytes=x.self_device_memory_usage,
                )
            )
        save("profile_" + kind + ".json", rows)
        prof.export_chrome_trace(str(OUT / ("profile_" + kind + "_trace.json")))
        del cache, u, sc
        head.cpu()
        torch.cuda.empty_cache()
    save("resources_final.json", resources())
    print("BENCH_DONE", flush=True)


def verify():
    before = read(OUT / "protected_inputs.json")
    after = {p: sha(p) for p in before}
    assert before == after
    assert read(OUT / "protocol_sha.json")["sha256"] == sha(OUT / "protocol.json")
    save(
        "integrity_verification.json",
        dict(
            protected_files=len(before),
            all_SHA256_unchanged=True,
            protocol_unchanged=True,
            no_training=True,
            no_BERT_inference=True,
        ),
    )


if __name__ == "__main__":
    if sys.argv[1] == "init":
        init()
    elif sys.argv[1] == "quality":
        quality()
    elif sys.argv[1] == "bench":
        bench()
    elif sys.argv[1] == "verify":
        verify()

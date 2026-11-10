"""Train fixed, spectral and shuffled allocations using homogeneous-K batches."""

import json
import time
import hashlib
import random
import copy
import shutil
import platform
import collections
import sys
from structural_core import *

sys.stdout.reconfigure(encoding="utf-8")
RUN = NEW / "runs"
RUN.mkdir(exist_ok=True)
DATA = json.loads((OLD / "full_data.json").read_text(encoding="utf-8"))
EV = DATA["events"]
V = torch.tensor(np.load(OLD / "bert_cls.npy"), device="cuda")
NC = torch.tensor(np.load(OLD / "news_category.npy"), device="cuda")
CV = torch.tensor(np.load(OLD / "category_glove.npy"), device="cuda")
ALLOC = {p: dict(np.load(NEW / (p + "_allocations.npz"))) for p in EV}
AR = json.loads((NEW / "allocation_record.json").read_text())
FIXED = AR["fixed_catalogue"]
SEEDS = [20261023, 20261024, 20261025]
EVAL_BATCH = int(os.environ.get("STRUCTURAL_EVAL_BATCH", "32"))
GROUPS = [np.load(OLD / f"groups_epoch{ep}.npy") for ep in range(5)]
HG = torch.tensor([e["h"] + [0] * (50 - len(e["h"])) for e in EV["train"]], device="cuda")
GG = [torch.tensor(g, device="cuda", dtype=torch.long) for g in GROUPS]


def synchronize():
    torch.cuda.synchronize()


def allocations(mode, phase):
    return (
        np.full(len(EV[phase]), int(mode), dtype=np.int64)
        if str(mode).isdigit()
        else ALLOC[phase][mode]
    )


def batches_for(epoch, seed, kk):
    # Label-free homogeneous-K buckets, then shuffled batch schedule. Every group exactly once.
    """Shuffle within equal-K buckets, then shuffle the sequence of batches.

    Every positive training group appears once; no click labels select buckets."""
    rng = np.random.default_rng(seed + epoch)
    kgroup = kk[GROUPS[epoch][:, 0]]
    chunks = []
    for k in sorted(set(kgroup)):
        order = rng.permutation(np.flatnonzero(kgroup == k))
        chunks.extend([order[i : i + 128] for i in range(0, len(order), 128)])
    return [chunks[i] for i in rng.permutation(len(chunks))]


def evaluate(m, mode, save=None, timing=False):
    """Evaluate full exposures using the fixed allocation for each history."""
    ev = EV["validation"]
    kk = allocations(mode, "validation")
    m.eval()
    m.cache = None
    pred = [None] * len(ev)
    mets = np.zeros((len(ev), 4))
    margins = np.zeros(len(ev))
    execute = dict(
        attention=0, projection=0, representation=0, weighted=0, query=0, history_projection=0
    )
    synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        m.cache = (torch.tanh(m.wh(V)), F.gelu(m.we(V)))
        execute["query"] = int(len(V) * 768 * 768)
        execute["history_projection"] = int(len(V) * 768 * 200)
        ordering = sorted(range(len(ev)), key=lambda j: (kk[j], len(ev[j]["c"])))
        for i in range(0, len(ordering), EVAL_BATCH):
            ix = ordering[i : i + EVAL_BATCH]
            ee = [ev[j] for j in ix]
            ks = kk[ix].tolist()
            hi, ci = padded([(e["h"], e["c"]) for e in ee])
            parts = m.encode(hi, ks)
            out = (
                torch.cat(
                    [m.from_interests(parts, ci[:, j : j + 64]) for j in range(0, ci.shape[1], 64)],
                    1,
                )
                .cpu()
                .numpy()
            )
            B, H = hi.shape
            C = ci.shape[1]
            G = len(m.similarity)
            execute["attention"] += int(
                B * H * 200 * (32 if m.architecture == "reconstruct" else ks[0])
            )
            execute["projection"] += (
                int(sum(ks) * G * H * 32) if m.architecture == "reconstruct" else 0
            )
            execute["representation"] += int(sum(ks) * G * H * 768)
            execute["weighted"] += int(sum(ks) * C * 768 * 2)
            if not timing:
                for j, row in zip(ix, out):
                    e = ev[j]
                    ss = row[: len(e["c"])].copy()
                    pred[j] = ss
                    mets[j] = metric(e["labels"], ss)
                    lab = np.asarray(e["labels"], bool)
                    margins[j] = (
                        float(ss[lab].mean() - ss[~lab].mean())
                        if lab.any() and (~lab).any()
                        else np.nan
                    )
    m.cache = None
    synchronize()
    inference = time.perf_counter() - start
    if save:
        np.savez_compressed(
            save,
            metrics=mets,
            flat_scores=np.concatenate(pred),
            offsets=np.cumsum([0] + [len(e["c"]) for e in ev]),
            ks=kk,
            margins=margins,
        )
    return mets, dict(
        seconds=inference,
        executed_MAC=execute,
        mean_k=float(kk.mean()),
        histogram=dict(collections.Counter(map(int, kk))),
    )


def logical_mac(mode, phase, arch):
    ev = EV[phase]
    kk = allocations(mode, phase)
    # Unpadded no-category-reuse logical candidate-level costs, explicitly separate from executed cache path.
    return dict(
        attention=int(
            sum(
                (32 if arch == "reconstruct" else int(k)) * len(e["h"]) * 200
                for k, e in zip(kk, ev)
            )
        ),
        projection=int(sum(int(k) * 32 * len(e["h"]) * len(e["c"]) for k, e in zip(kk, ev)))
        if arch == "reconstruct"
        else 0,
        representation=int(sum(int(k) * len(e["h"]) * 768 * len(e["c"]) for k, e in zip(kk, ev))),
        weighted=int(sum(int(k) * 2 * 768 * len(e["c"]) for k, e in zip(kk, ev))),
    )


def train(arch, mode, seed, reg="pair"):
    """Train one allocation condition; select checkpoints on internal validation."""
    name = f"{arch}_{mode}_{reg}_s{seed}"
    path = RUN / (name + ".json")
    if path.exists():
        return json.loads(path.read_text())
    # Original models are reused only when formula/protocol/seed match; explicit external reference.
    old = OLD / "runs" / f"{mode}_{reg}_s{seed}.json"
    if arch == "original" and str(mode).isdigit() and old.exists():
        rr = json.loads(old.read_text())
        shutil.copy2(old.with_suffix(".pt"), RUN / (name + ".pt"))
        shutil.copy2(
            OLD / "runs" / f"{mode}_{reg}_s{seed}_validation.npz", RUN / (name + "_validation.npz")
        )
        rr.update(
            name=name,
            architecture=arch,
            mode=str(mode),
            reused=True,
            source=str(old),
            source_checkpoint_sha256=hashlib.sha256(
                old.with_suffix(".pt").read_bytes()
            ).hexdigest(),
            note=(
                "Historical original MINER reference; same data/loss/optimizer budget; old "
                "random sampler, not new K-bucket sampler"
            ),
        )
        path.write_text(json.dumps(rr, indent=2))
        print("REUSED", name, flush=True)
        return rr
    torch.cuda.empty_cache()
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    m = StructuralMINER(V, NC, CV, architecture=arch).cuda()
    opt = torch.optim.Adam(m.parameters(), lr=0.0002)
    initial = m.codes.detach().clone()
    kk = allocations(mode, "train")
    batches = [batches_for(ep, seed, kk) for ep in range(5)]
    totalsteps = sum(len(b) for b in batches)
    warmup = max(1, int(totalsteps * 0.1))
    step = 0
    best = -math.inf
    bad = 0
    trace = []
    beststate = None
    bestep = 0
    training_seconds = 0
    torch.cuda.reset_peak_memory_stats()
    first_grad = None
    exposure = np.zeros(32, dtype=np.int64)
    group_k = kk[GROUPS[0][:, 0]]
    for k in group_k:
        exposure[:k] += 1
    for ep in range(5):
        m.train()
        losses = []
        synchronize()
        t = time.perf_counter()
        for ib, indices in enumerate(batches[ep]):
            g = GG[ep][torch.tensor(indices, device="cuda")]
            hi = HG[g[:, 0]]
            ci = g[:, 1:]
            ks = kk[GROUPS[ep][indices, 0]].tolist()
            factor = (
                (step + 1) / warmup
                if step < warmup
                else max(0.0, (totalsteps - step) / (totalsteps - warmup))
            )
            for pg in opt.param_groups:
                pg["lr"] = 0.0002 * factor
            opt.zero_grad(set_to_none=True)
            s, pen = m(hi, ci, ks, reg)
            ce = F.cross_entropy(s, torch.zeros(len(g), device="cuda", dtype=torch.long))
            loss = ce + (0.8 * pen.mean() if reg != "none" else 0)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite loss")
            loss.backward()
            if first_grad is None:
                first_grad = float(m.wh.weight.grad.norm())
                assert first_grad > 0
                assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())
            opt.step()
            step += 1
            losses.append([float(loss.detach()), float(ce.detach()), float(pen.mean().detach())])
            if (ib + 1) % 500 == 0:
                print(name, "epoch", ep + 1, "batch", ib + 1, "/", len(batches[ep]), flush=True)
        synchronize()
        sec = time.perf_counter() - t
        training_seconds += sec
        mets, evinfo = evaluate(m, mode)
        val = np.nanmean(mets, axis=0)
        trace.append(
            dict(
                epoch=ep + 1,
                loss_ce_reg=np.mean(losses, axis=0).tolist(),
                validation=val.tolist(),
                training_seconds=sec,
                evaluation=evinfo,
                steps=len(batches[ep]),
                last_lr=opt.param_groups[0]["lr"],
            )
        )
        print(
            name,
            "EPOCH",
            ep + 1,
            "nDCG10",
            float(val[3]),
            "train_seconds",
            round(sec, 2),
            "eval_seconds",
            round(evinfo["seconds"], 2),
            flush=True,
        )
        if val[3] > best + 0.0001:
            best = float(val[3])
            bad = 0
            bestep = ep + 1
            beststate = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
            torch.save(beststate, RUN / (name + ".pt"))
        else:
            bad += 1
        (RUN / (name + "_progress.json")).write_text(
            json.dumps(dict(name=name, trace=trace, best_epoch=bestep), indent=2)
        )
        if bad >= 2:
            break
    m.load_state_dict(beststate)
    mets, evinfo = evaluate(m, mode, RUN / (name + "_validation.npz"))
    times = []
    for rep in range(3 if seed == SEEDS[0] else 1):
        _, timing = evaluate(m, mode, timing=True)
        times.append(timing["seconds"])
    trainmac = dict(
        shared_history_projection=0,
        shared_candidate_query=0,
        attention=0,
        projection=0,
        representation=0,
        weighted=0,
        regularizer=0,
    )
    for ep in range(len(trace)):
        kg = kk[GROUPS[ep][:, 0]]
        n = len(kg)
        trainmac["shared_history_projection"] += int(n * 50 * 768 * 200)
        trainmac["shared_candidate_query"] += int(n * 5 * 768 * 768)
        trainmac["attention"] += (
            int(n * 32 * 50 * 200) if arch == "reconstruct" else int(kg.sum() * 50 * 200)
        )
        trainmac["projection"] += int(kg.sum() * 5 * 50 * 32) if arch == "reconstruct" else 0
        trainmac["representation"] += int(kg.sum() * 5 * 50 * 768)
        trainmac["weighted"] += int(kg.sum() * 5 * 2 * 768)
        if reg != "none":
            trainmac["regularizer"] += int((kg * kg).sum() * 5 * 768)
    rr = dict(
        name=name,
        architecture=arch,
        mode=str(mode),
        regularization=reg,
        seed=seed,
        lr=0.0002,
        reused=False,
        metrics=np.nanmean(mets, axis=0).tolist(),
        mean_k=evinfo["mean_k"],
        trace=trace,
        best_epoch=bestep,
        evaluation_batch=EVAL_BATCH,
        last_epoch_still_improving=bestep == len(trace) == 5,
        steps=step,
        training_seconds=training_seconds,
        inference_seconds=times,
        inference_median_seconds=float(np.median(times)),
        evaluation=evinfo,
        training_forward_MAC=trainmac,
        logical_validation_MAC=logical_mac(mode, "validation", arch),
        peak_cuda_allocated_MB=torch.cuda.max_memory_allocated() / 2**20,
        peak_cuda_reserved_MB=torch.cuda.max_memory_reserved() / 2**20,
        first_gradient_norm=first_grad,
        code_delta_norm=float((m.codes - initial).norm()),
        output_slot_training_group_exposure_fraction=(exposure / len(group_k)).tolist(),
        checkpoint_sha256=hashlib.sha256((RUN / (name + ".pt")).read_bytes()).hexdigest(),
    )
    path.write_text(json.dumps(rr, indent=2))
    return rr


def run_all():
    """Execute the configured fixed, adaptive and shuffled allocation matrix."""
    assert (NEW / "correctness.json").exists()
    schedule = []
    near = math.floor(AR["train"]["policies"]["090"]["mean_k"])
    # Full-data training immediately, no frozen-checkpoint quality gate.
    for seed in SEEDS:
        for mode in [str(near), "adaptive090", "shuffle090", "length"]:
            schedule.append(("reconstruct", mode, seed, "pair"))
    for k in FIXED:
        if k == near:
            continue
        for seed in SEEDS:
            schedule.append(("reconstruct", str(k), seed, "pair"))
    for k in FIXED:
        for seed in SEEDS:
            schedule.append(("original", str(k), seed, "pair"))
    for seed in SEEDS:
        for mode in [str(near), "adaptive090", "shuffle090"]:
            schedule.append(("reconstruct", mode, seed, "none"))
    for tag in ["080", "095"]:
        for mode in ["adaptive" + tag, "shuffle" + tag]:
            schedule.append(("reconstruct", mode, SEEDS[0], "pair"))
    config = dict(
        fixed_catalogue=FIXED,
        seeds=SEEDS,
        schedule=schedule,
        max_epochs=5,
        batch=128,
        evaluation_batch=EVAL_BATCH,
        lr=0.0002,
        beta=0.8,
        main_threshold=0.9,
        selection="three-seed average internal validation nDCG10; official dev not opened",
        sampler=(
            "label-free homogeneous-K batch128 buckets, shuffled batch schedule; all "
            "positive groups once per epoch"
        ),
        torch=torch.__version__,
        python=platform.python_version(),
        gpu=torch.cuda.get_device_name(),
        primary_comparisons=["M2 - best M1 fixed", "M2 - M3 shuffled"],
        min_practical_ndcg10=0.001,
    )
    (NEW / "configuration.json").write_text(json.dumps(config, indent=2))
    results = []
    for task in schedule:
        results.append(train(*task))
        (NEW / "summary.json").write_text(json.dumps(results, indent=2))
    print("ALL FULL-DATA RUNS COMPLETE", len(results), flush=True)


if __name__ == "__main__":
    run_all()

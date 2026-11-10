"""Frozen-CLS training matrix, same-impression negative sampling and evaluation."""

import os
import sys
import json
import time
import math
import random
import copy
import hashlib
import platform
from pathlib import Path
from formal_core import ROOT, MINER, batch, active, ranking, torch, np, F

torch.cuda.init()
assert torch.cuda.is_available()
RUN = ROOT / "runs"
RUN.mkdir(exist_ok=True)
DATA = json.loads((ROOT / "full_data.json").read_text("utf-8"))
events = DATA["events"]
V = torch.tensor(np.load(ROOT / "bert_cls.npy"), device="cuda")
NC = torch.tensor(np.load(ROOT / "news_category.npy"), device="cuda")
CV = torch.tensor(np.load(ROOT / "category_glove.npy"), device="cuda")
SEEDS = [20261023, 20261024, 20261025]
meanK = float(np.mean([active(len(e["h"])) for e in events["validation"]]))
MODES = [str(k) for k in sorted({1, 4, 8, 32, math.floor(meanK), math.ceil(meanK)})] + ["dynamic"]


def sync():
    torch.cuda.synchronize()


def build_groups(epoch):
    """Construct int32 rows [event, positive, neg1, neg2, neg3, neg4].

    Each positive gets negatives only from its own exposure. Fewer than
    four negatives uses replacement; no-negative exposures are recorded
    and skipped. The RNG seed is 20261023 plus the epoch."""
    path = ROOT / f"groups_epoch{epoch}.npy"
    if path.exists():
        return np.load(path)
    rng = np.random.default_rng(20261023 + epoch)
    rows = []
    impossible = 0
    replacement = 0
    for i, e in enumerate(events["train"]):
        pos = [n for n, y in zip(e["c"], e["labels"]) if y]
        neg = [n for n, y in zip(e["c"], e["labels"]) if not y]
        assert not (set(pos) & set(neg))
        if not neg:
            impossible += 1
            continue
        replacement += len(neg) < 4
        for n in pos:
            rows.append([i, n, *rng.choice(neg, 4, replace=len(neg) < 4).tolist()])
    g = np.asarray(rows, dtype=np.int32)
    np.save(path, g)
    (ROOT / f"groups_epoch{epoch}.json").write_text(
        json.dumps(
            {
                "training_events": len(events["train"]),
                "positive_training_groups": len(g),
                "events_with_no_negative": impossible,
                "events_using_replacement": replacement,
                "sha256": hashlib.sha256(g.tobytes()).hexdigest(),
            },
            indent=2,
        )
    )
    return g


GROUPS = [build_groups(ep) for ep in range(5)]
HISTORY_GPU = torch.tensor(
    [e["h"] + [0] * (50 - len(e["h"])) for e in events["train"]], device="cuda"
)
GROUPS_GPU = [torch.tensor(g, device="cuda", dtype=torch.long) for g in GROUPS]


def evaluate(m, mode, reg, ev, save=None, timing=False, eval_batch=64):
    """Score complete candidate lists and restore original exposure ordering."""
    torch.cuda.empty_cache()
    m.eval()
    pred = [None] * len(ev)
    metrics = [None] * len(ev)
    ks = [0] * len(ev)
    start = time.perf_counter()
    scoring_seconds = 0.0
    with torch.inference_mode():
        sync()
        t = time.perf_counter()
        m._cache = (torch.tanh(m.wh(V)), F.gelu(m.we(V)))
        sync()
        scoring_seconds += time.perf_counter() - t
        t = time.perf_counter()
        ordering = sorted(range(len(ev)), key=lambda j: len(ev[j]["c"]))
        scoring_seconds += time.perf_counter() - t
        for i in range(0, len(ev), eval_batch):
            ix = ordering[i : i + eval_batch]
            ee = [ev[j] for j in ix]
            sync()
            t = time.perf_counter()
            hi, ci = batch([(e["h"], e["c"]) for e in ee])
            parts = []
            kk = None
            m.prepare_users(hi, mode)
            for j in range(0, ci.shape[1], 64):
                ss, _, kk = m(hi, ci[:, j : j + 64], mode, "none")
                parts.append(ss)
            out = torch.cat(parts, 1).cpu().numpy()
            sync()
            scoring_seconds += time.perf_counter() - t
            m._user_cache = None
            if not timing:
                for row, e, k, jj in zip(out, ee, kk, ix):
                    scores = row[: len(e["c"])]
                    pred[jj] = scores.copy()
                    metrics[jj] = ranking(e["labels"], scores)
                    ks[jj] = k
        m._cache = None
    if save:
        np.savez_compressed(
            save,
            metrics=np.asarray(metrics),
            flat_scores=np.concatenate(pred),
            offsets=np.cumsum([0] + [len(x) for x in pred]),
        )
    return (
        np.asarray(metrics) if not timing else None,
        ks,
        time.perf_counter() - start,
        scoring_seconds,
    )


def train(mode, reg, seed, lr, maxepochs=5, pilot=False):
    """Train one seed/allocation/regularizer condition and select on internal nDCG10."""
    name = f"{mode}_{reg}_s{seed}" + (f"_pilot{lr}" if pilot else "")
    path = RUN / (name + ".json")
    if path.exists():
        return json.loads(path.read_text())
    torch.cuda.empty_cache()
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    m = MINER(V, NC, CV).cuda()
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    totalsteps = math.ceil(len(GROUPS[0]) / 128) * maxepochs
    warmup = max(1, int(totalsteps * 0.1))
    step = 0
    best = -math.inf
    beststate = None
    bad = 0
    trace = []
    trainseconds = 0
    torch.cuda.reset_peak_memory_stats()
    initial = m.codes.detach().clone()
    first_grad = None
    for ep in range(maxepochs):
        torch.cuda.empty_cache()
        m.train()
        order = np.random.default_rng(seed + ep).permutation(len(GROUPS[ep]))
        losses = []
        sync()
        t = time.perf_counter()
        for j in range(0, len(order), 128):
            g = GROUPS_GPU[ep][torch.tensor(order[j : j + 128], device="cuda")]
            hi = HISTORY_GPU[g[:, 0]]
            ci = g[:, 1:]
            factor = (
                (step + 1) / warmup
                if step < warmup
                else max(0.0, (totalsteps - step) / (totalsteps - warmup))
            )
            for pg in opt.param_groups:
                pg["lr"] = lr * factor
            opt.zero_grad(set_to_none=True)
            scores, pen, _ = m(hi, ci, mode, reg)
            ce = F.cross_entropy(scores, torch.zeros(len(g), dtype=torch.long, device="cuda"))
            loss = ce + (0.8 * pen.mean() if reg != "none" else 0)
            if not bool(torch.isfinite(loss)):
                raise RuntimeError("Nonfinite loss")
            loss.backward()
            if first_grad is None:
                first_grad = float(m.wh.weight.grad.norm())
                assert first_grad > 0
                assert all(
                    p.grad is None or bool(torch.isfinite(p.grad).all()) for p in m.parameters()
                )
            opt.step()
            step += 1
            losses.append([float(loss.detach()), float(ce.detach()), float(pen.mean().detach())])
            if j and (j // 128) % 500 == 0:
                print(
                    name,
                    "epoch",
                    ep + 1,
                    "batches",
                    j // 128,
                    "/",
                    math.ceil(len(order) / 128),
                    flush=True,
                )
        sync()
        sec = time.perf_counter() - t
        trainseconds += sec
        mm, kk, evsec, scoresec = evaluate(m, mode, reg, events["validation"])
        val = np.nanmean(mm, axis=0).tolist()
        trace.append(
            {
                "epoch": ep + 1,
                "loss_ce_reg": np.mean(losses, axis=0).tolist(),
                "validation": val,
                "training_seconds": sec,
                "validation_seconds": evsec,
                "score_seconds": scoresec,
                "last_lr": opt.param_groups[0]["lr"],
            }
        )
        print(
            name,
            "EPOCH",
            ep + 1,
            "nDCG10",
            round(val[3], 6),
            "seconds",
            round(sec, 1),
            "lambda",
            float(m.lam),
            flush=True,
        )
        if val[3] > best + 0.0001:
            best = val[3]
            bad = 0
            bestepoch = ep + 1
            beststate = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
        else:
            bad += 1
        if bad >= 2:
            break
    m.load_state_dict(beststate)
    torch.save(beststate, RUN / (name + ".pt"))
    mm, kk, evsec, scoresec = evaluate(
        m, mode, reg, events["validation"], RUN / (name + "_validation.npz")
    )
    # Repeated synchronized full validation workload; includes lookup, batching, transfers and head.
    times = []
    for _ in range(3):
        _, _, _, scoresec = evaluate(m, mode, reg, events["validation"], timing=True)
        times.append(scoresec)
    mac = sum(
        k * (len(e["h"]) * 200 + len(e["c"]) * len(e["h"]) * 768 + 2 * len(e["c"]) * 768)
        for e, k in zip(events["validation"], kk)
    )
    result = {
        "name": name,
        "mode": mode,
        "regularization": reg,
        "seed": seed,
        "lr": lr,
        "pilot": pilot,
        "metrics": np.nanmean(mm, axis=0).tolist(),
        "mean_k": float(np.mean(kk)),
        "interest_mac_unpadded": mac,
        "training_seconds": trainseconds,
        "inference_seconds": times,
        "inference_median_seconds": float(np.median(times)),
        "peak_cuda_allocated_MB": torch.cuda.max_memory_allocated() / 2**20,
        "peak_cuda_reserved_MB": torch.cuda.max_memory_reserved() / 2**20,
        "trace": trace,
        "best_epoch": bestepoch,
        "steps": step,
        "first_gradient_norm": first_grad,
        "code_delta_norm": float((m.codes.detach() - initial).norm()),
        "lambda": float(m.lam),
    }
    path.write_text(json.dumps(result, indent=2))
    return result


from formal_verify import verify

checks = verify()
(ROOT / "correctness.json").write_text(json.dumps(checks, indent=2))
print("FIDELITY CHECKS PASSED", checks, flush=True)
# Freeze all choices before final dev labels: shared LR selected only on full internal validation.
lrpath = ROOT / "selected_lr.json"
if not lrpath.exists():
    pilots = [train("4", "pair", SEEDS[0], lr, 1, True) for lr in [2e-5, 2e-4]]
    chosen = max(pilots, key=lambda x: x["metrics"][3])
    lrpath.write_text(
        json.dumps(
            {
                "selected_lr": chosen["lr"],
                "rule": "K4 full-data one-epoch validation nDCG10; shared across all runs",
                "pilots": [x["name"] for x in pilots],
            },
            indent=2,
        )
    )
LR = json.loads(lrpath.read_text())["selected_lr"]
config = {
    "backbone": "frozen bert-base-uncased CLS,768; category GloVe300; context200",
    "modes": MODES,
    "maximum_K": 32,
    "mean_validation_dynamic_K": meanK,
    "seeds": SEEDS,
    "main_reg": "pair",
    "ablation_regs": ["none", "paper"],
    "lr": LR,
    "max_epochs": 5,
    "patience": 2,
    "min_delta": 0.0001,
    "batch": 128,
    "validation_batch": 64,
    "candidate_chunk": 64,
    "scheduler": "10%warmup then linear decay",
    "beta": 0.8,
    "train_events": len(events["train"]),
    "validation_events": len(events["validation"]),
    "inference_optimization": (
        "candidate-length sorting, batch64, chunks64, exact per-news projections plus"
        " per-user per-category interests; caches rebuilt and timed; original event "
        "order restored"
    ),
    "torch": torch.__version__,
    "cuda": torch.version.cuda,
    "gpu": torch.cuda.get_device_name(),
    "python": platform.python_version(),
    "threads": 1,
    "frozen_BERT_approximation": True,
    "test_selection_rule": (
        "Report all predeclared runs; headline dynamic vs K4 and matched floor/ceil "
        "across all seeds; choose representative backbone using mean validation "
        "nDCG10 only"
    ),
}
(ROOT / "configuration.json").write_text(json.dumps(config, indent=2))
results = []
# Required priority: full K4 and dynamic first, all three seeds; then K8/K32 and sensitivity.
for seed in SEEDS:
    for mode in ["4", "dynamic"]:
        results.append(train(mode, "pair", seed, LR))
for mode in MODES:
    if mode in ["4", "dynamic"]:
        continue
    for seed in SEEDS:
        results.append(train(mode, "pair", seed, LR))
for seed in SEEDS:
    for mode in ["4", "dynamic"]:
        results.append(train(mode, "none", seed, LR))
for mode in ["4", "dynamic"]:
    results.append(train(mode, "paper", SEEDS[0], LR))
(ROOT / "summary.json").write_text(json.dumps(results, indent=2))
lock = {
    "configuration_sha256": hashlib.sha256((ROOT / "configuration.json").read_bytes()).hexdigest(),
    "completed_runs": [x["name"] for x in results],
    "checkpoint_sha256": {
        x["name"]: hashlib.sha256((RUN / (x["name"] + ".pt")).read_bytes()).hexdigest()
        for x in results
    },
    "rule": config["test_selection_rule"],
    "created_UTC": __import__("datetime")
    .datetime.now(__import__("datetime").timezone.utc)
    .isoformat(),
    "test_labels_opened": False,
}
(ROOT / "FINAL_TEST_LOCK.json").write_text(json.dumps(lock, indent=2))
print("SUCCESS ALL FULL-DATA TRAINING; TEST LOCK SEALED", len(results), flush=True)

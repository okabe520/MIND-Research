"""Prepare token arrays and run Full-BERT model checks and training routines."""

import argparse
import collections
import hashlib
import json
import math
import os
import random
import shutil
import statistics
import time
import traceback
from pathlib import Path
from miner import ROOT, OLD, FullMINER, official_metrics, torch, np, F

SEED = 20261024
DEVICE = "cuda"
CONFIG = dict(
    seed=SEED,
    epochs=5,
    effective_batch=128,
    learning_rate=2e-5,
    optimizer="Adam",
    adam_betas=[0.9, 0.999],
    adam_eps=1e-8,
    weight_decay=0,
    warmup_fraction=0.1,
    beta=0.8,
    k=32,
    context_dimension=200,
    title_tokens_including_specials=20,
    history_length=50,
    bert_trainable="all embeddings and 12 encoder layers; unused pooler omitted",
    amp="BERT BF16, FP32 parameters/Adam states/head/loss",
    checkpointing=True,
    dropout="pretrained BERT default 0.1; independent occurrence encoding",
    category_vectors="existing frozen GloVe6B300 with documented 3 split-word categories",
    regularizer="all K^2 cosine terms including diagonal, mean over 5 sampled candidates",
    negative_sampling="reuse existing per-epoch 1+4 same-impression groups, replacement if <4 negatives",
    train_dates="2019-11-09..13",
    validation_date="2019-11-14",
    official_dev_date="2019-11-15",
    selection="strict largest internal-validation nDCG@10, all five epochs, no early stopping",
    runtime_limit_hours=6,
    paper="https://aclanthology.org/2022.findings-acl.29.pdf",
    title_deduplication=False,
    network_access=False,
)


def write(name, data):
    p = ROOT / name
    tmp = p.with_suffix(p.suffix + ".partial")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(p)


def seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)


def sync():
    torch.cuda.synchronize()


def load():
    data = json.loads((OLD / "full_data.json").read_text(encoding="utf-8"))
    tids = torch.from_numpy(np.load(ROOT / "title_ids.npy")).long()
    tmasks = torch.from_numpy(np.load(ROOT / "title_masks.npy")).long()
    cats = torch.from_numpy(np.load(OLD / "news_category.npy")).long().cuda()
    cv = torch.from_numpy(np.load(OLD / "category_glove.npy")).cuda()
    return data, tids, tmasks, cats, cv


def prepare():
    from transformers import AutoTokenizer

    ROOT.mkdir(parents=True, exist_ok=True)
    for d in ["temp", "cache/hf", "cache/cuda", "checkpoints", "predictions", "code"]:
        (ROOT / d).mkdir(parents=True, exist_ok=True)
    for p in Path(__file__).parent.glob("*.py"):
        dest = ROOT / "code" / p.name
        if p.resolve() != dest.resolve():
            shutil.copy2(p, dest)
    write(
        "configuration.json",
        {
            **CONFIG,
            "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(),
            "numpy": np.__version__,
            "bert_revision": json.loads((OLD / "bert/revision.json").read_text()),
            "code_sha256": {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in Path(__file__).parent.glob("*.py")
            },
        },
    )
    data = json.loads((OLD / "full_data.json").read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(OLD / "bert", local_files_only=True)
    titles = [""] * (len(data["ids"]) + 1)
    for n, i in data["ids"].items():
        titles[i] = data["news"][n][0]
    t = tok(titles, max_length=20, truncation=True, padding="max_length", return_tensors="np")
    t["input_ids"][0] = 0
    t["attention_mask"][0] = 0
    np.save(ROOT / "title_ids.npy", t["input_ids"].astype(np.int32))
    np.save(ROOT / "title_masks.npy", t["attention_mask"].astype(np.int8))
    groups = [np.load(OLD / f"groups_epoch{i}.npy") for i in range(5)]
    counts = {p: len(es) for p, es in data["events"].items()}
    failures = []
    for ep, gg in enumerate(groups):
        assert len(gg) == 189519 and gg.shape[1] == 6
        for ix, pos, *neg in gg:
            e = data["events"]["train"][int(ix)]
            labels = dict(zip(e["c"], e["labels"]))
            if labels[int(pos)] != 1 or any(labels[int(n)] != 0 for n in neg):
                failures.append([ep, int(ix)])
    assert not failures
    write(
        "data_integrity.json",
        dict(
            news=len(titles) - 1,
            counts=counts,
            positive_groups_per_epoch=[len(g) for g in groups],
            all_five_epoch_negative_groups_verified=True,
            train_max_time=max(e["time"] for e in data["events"]["train"]),
            validation_min_time=min(e["time"] for e in data["events"]["validation"]),
            official_dev_labels_read=False,
            source_group_sha256=[hashlib.sha256(g.tobytes()).hexdigest() for g in groups],
        ),
    )
    print("PREPARED", counts, flush=True)


def inputs(groups, events):
    hs = [events[int(g[0])]["h"] for g in groups]
    h = max(1, max(map(len, hs)))
    hi = torch.tensor([x + [0] * (h - len(x)) for x in hs], device=DEVICE)
    ci = torch.tensor(groups[:, 1:].astype(np.int64), device=DEVICE)
    return hi, ci


def gradient_record(m):
    records = {}
    for name, p in m.named_parameters():
        if not p.requires_grad:
            continue
        if p.grad is None:
            raise AssertionError("Missing gradient: " + name)
        norm = float(p.grad.norm())
        if not torch.isfinite(p.grad).all():
            raise AssertionError("Nonfinite gradient: " + name)
        records[name] = norm
    # Attention key bias can have theoretically zero/tiny gradients, so log each tensor;
    # require useful gradients for embeddings, all 12 encoder blocks and every MINER tensor.
    for prefix in (
        ["bert.embeddings"]
        + [f"bert.encoder.layer.{i}." for i in range(12)]
        + ["head.wh", "head.codes", "head.we", "head.lam"]
    ):
        assert any(v > 0 for k, v in records.items() if k.startswith(prefix)), prefix
    return records


def feasibility():
    tag = os.environ.get("MINER_PROBE_TAG", "")
    suffix = ("_" + tag) if tag else ""
    checkpointing = os.environ.get("MINER_PROBE_CHECKPOINTING", "1") == "1"
    microbatches = [
        int(x) for x in os.environ.get("MINER_PROBE_MICROBATCHES", "1,2,4,8").split(",")
    ]
    seed()
    data, ti, tm, cats, cv = load()
    events = data["events"]["train"]
    gg = np.load(OLD / "groups_epoch0.npy")
    rng = np.random.default_rng(SEED)
    selected = gg[rng.permutation(len(gg))[:512]]
    model = FullMINER(cats, cv, checkpointing=checkpointing).cuda().train()
    opt = torch.optim.Adam(model.parameters(), lr=2e-5, foreach=False)
    results = []
    phase_samples = []

    def step(group, denom):
        hi, ci = inputs(group, events)
        sync()
        t = time.perf_counter()
        score, reg = model(hi, ci, ti, tm)
        loss = (
            F.cross_entropy(
                score, torch.zeros(len(group), device=DEVICE, dtype=torch.long), reduction="sum"
            )
            + 0.8 * reg.sum()
        ) / denom
        sync()
        forward_seconds = time.perf_counter() - t
        tb = time.perf_counter()
        loss.backward()
        sync()
        phase_samples.append(
            dict(
                groups=len(group),
                forward_seconds=forward_seconds,
                backward_seconds=time.perf_counter() - tb,
            )
        )
        return time.perf_counter() - t, float(loss.detach()), int((hi != 0).sum() + ci.numel())

    # Optimizer initialization is inside measured feasibility, before any VRAM claim.
    step(selected[:1], 1)
    opt.step()
    opt.zero_grad(set_to_none=True)
    sync()
    for micro in microbatches:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        durations = []
        titles = []
        losses = []
        opt.zero_grad(set_to_none=True)
        try:
            for j in range(4):
                dt, loss, n = step(selected[j * micro : (j + 1) * micro], 4 * micro)
                durations.append(dt)
                titles.append(n)
                losses.append(loss)
            grad = gradient_record(model)
            before = {
                n: p.detach().clone()
                for n, p in model.named_parameters()
                if n
                in [
                    "bert.embeddings.word_embeddings.weight",
                    "bert.encoder.layer.0.output.dense.weight",
                    "bert.encoder.layer.11.output.dense.weight",
                    "head.codes",
                    "head.wh.weight",
                    "head.we.weight",
                    "head.lam",
                ]
            }
            sync()
            t = time.perf_counter()
            opt.step()
            sync()
            opt_time = time.perf_counter() - t
            deltas = {
                n: float((p.detach() - before[n]).norm())
                for n, p in model.named_parameters()
                if n in before
            }
            assert all(v > 0 for v in deltas.values()), deltas
            record = dict(
                microbatch=micro,
                checkpointing=checkpointing,
                amp="bf16",
                seconds_forward_backward=durations,
                mean_seconds_per_group=sum(durations) / (4 * micro),
                title_occurrences=titles,
                loss_sum=losses,
                adam_step_seconds=opt_time,
                allocated_MB=torch.cuda.max_memory_allocated() / 2**20,
                reserved_MB=torch.cuda.max_memory_reserved() / 2**20,
                free_total_MB=[x / 2**20 for x in torch.cuda.mem_get_info()],
                grad_all_tensors=grad,
                parameter_delta_norms=deltas,
                status="pass",
            )
            del before
        except torch.cuda.OutOfMemoryError as exc:
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            record = dict(microbatch=micro, status="oom", error=str(exc))
            results.append(record)
            write("feasibility_partial" + suffix + ".json", results)
            print("RESOURCE", micro, "OOM", flush=True)
            break
        results.append(record)
        opt.zero_grad(set_to_none=True)
        write("feasibility_partial" + suffix + ".json", results)
        print(
            "RESOURCE", micro, record["mean_seconds_per_group"], record["allocated_MB"], flush=True
        )
    passes = [r for r in results if r["status"] == "pass"]
    assert passes, "No full BERT+Adam training configuration fits"
    best = min(passes, key=lambda r: r["mean_seconds_per_group"] + r["adam_step_seconds"] / 128)
    micro = best["microbatch"]
    # One complete, real 128-example accumulated Adam step and a worst-shape test.
    opt.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    repetitions = []
    for offset in [128, 256, 384]:
        sync()
        t = time.perf_counter()
        for j in range(0, 128, micro):
            step(selected[offset + j : offset + min(j + micro, 128)], 128)
        opt.step()
        sync()
        repetitions.append(time.perf_counter() - t)
        grads = gradient_record(model)
        opt.zero_grad(set_to_none=True)
    effective_step = statistics.median(repetitions)
    long_ix = [i for i, e in enumerate(events) if len(e["h"]) == 50]
    long_set = set(long_ix[:256])
    lookup = {int(g[0]): g for g in gg if int(g[0]) in long_set}
    worst = np.asarray(list(lookup.values())[:micro])
    assert len(worst) == micro
    worst_time, _, worst_titles = step(worst, micro)
    opt.step()
    opt.zero_grad(set_to_none=True)
    # Measure evaluation including full checkpoint-specific news encoding, not a frozen training cache.
    validation_probe = evaluate_model(
        model,
        data["events"]["validation"][:512],
        ti,
        tm,
        ROOT / ("predictions/resource_validation_probe" + suffix + ".npz"),
    )
    # This probe's ranking quality is intentionally not used for model selection or reported as trained quality.
    evaluation_per_epoch = (
        validation_probe["encoding_seconds"]
        + validation_probe["ranking_seconds"] * len(data["events"]["validation"]) / 512
    )
    steps = math.ceil(len(gg) / 128) * 5
    point = effective_step * steps / 3600
    result = dict(
        configurations=results,
        selected_microbatch=micro,
        checkpointing=checkpointing,
        complete_batch128_seconds=effective_step,
        complete_batch128_peak_allocated_MB=torch.cuda.max_memory_allocated() / 2**20,
        worst_shape=dict(
            histories=50, microbatch=micro, title_occurrences=worst_titles, seconds=worst_time
        ),
        complete_batch128_seconds_repetitions=repetitions,
        actual_optimizer_steps_measured=1 + len(passes) + 4,
        all_intended_parameter_gradients_verified=grads,
        five_epoch_optimizer_steps=steps,
        training_hours_point_estimate=point,
        training_hours_20percent_margin=point * 1.2,
        phase_samples=phase_samples,
        validation_resource_probe={k: v for k, v in validation_probe.items() if k != "metrics"},
        validation_hours_five_epochs_estimate=evaluation_per_epoch * 5 / 3600,
        total_hours_20percent_margin_including_validation=(point + evaluation_per_epoch * 5 / 3600)
        * 1.2,
        timing_caveat=(
            "Short actual full-step extrapolation; not full training. Checkpoint I/O adds"
            " time. Thermal/background load may change speed."
        ),
        within_six_hours_including_validation=((point + evaluation_per_epoch * 5 / 3600) * 1.2 < 6),
        full_training_started=False,
        probe_model_discarded=True,
    )
    write("feasibility" + suffix + ".json", result)
    print(
        "FEASIBILITY",
        json.dumps(
            {
                k: v
                for k, v in result.items()
                if k
                not in [
                    "configurations",
                    "all_intended_parameter_gradients_verified",
                    "phase_samples",
                ]
            }
        ),
        flush=True,
    )


def evaluate_model(model, events, ti, tm, save):
    model.eval()
    sync()
    start = time.perf_counter()
    # Valid only within this fixed evaluation checkpoint. Rebuilt after every epoch.
    vv = torch.zeros((len(ti), 768), device=DEVICE)
    with torch.inference_mode():
        for j in range(1, len(ti), 128):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                x = model.bert(
                    input_ids=ti[j : j + 128].cuda(), attention_mask=tm[j : j + 128].cuda()
                ).last_hidden_state[:, 0]
            vv[j : j + 128] = x.float()
        sync()
        encoding_seconds = time.perf_counter() - start
        ranking_start = time.perf_counter()
        arrays = []
        metrics = []
        counts = collections.Counter()
        offsets = [0]
        for e in events:
            hi = torch.tensor([e["h"] or [0]], device=DEVICE)
            parts = []
            for j in range(0, len(e["c"]), 64):
                ci = torch.tensor([e["c"][j : j + 64]], device=DEVICE)
                ss, _ = model.head(vv[hi], vv[ci], model.nc[hi], model.nc[ci], hi != 0)
                parts.append(ss[0].cpu().numpy())
            score = np.concatenate(parts)
            arrays.append(score)
            offsets.append(offsets[-1] + len(score))
            metrics.append(official_metrics(e["labels"], score))
            counts["empty_history"] += not bool(e["h"])
            counts["tied_impressions"] += len(np.unique(score)) != len(score)
        np.savez_compressed(
            save,
            metrics=np.asarray(metrics),
            scores=np.concatenate(arrays),
            offsets=np.asarray(offsets),
        )
    sync()
    return dict(
        metrics=np.mean(metrics, axis=0).tolist(),
        impressions=len(events),
        seconds=time.perf_counter() - start,
        encoding_seconds=encoding_seconds,
        ranking_seconds=time.perf_counter() - ranking_start,
        counts=dict(counts),
    )


def train():
    cfg = json.loads((ROOT / "configuration.json").read_text(encoding="utf-8-sig"))
    feas = json.loads((ROOT / cfg.get("feasibility_file", "feasibility.json")).read_text())
    gate = ROOT / "feasibility_decision.json"
    assert gate.exists(), "Need measured <=6h feasibility gate before full training"
    decision = json.loads(gate.read_text(encoding="utf-8-sig"))
    assert (
        decision["allow_training"] and decision["estimated_total_hours"] <= 6
    ), "Measured six-hour gate is closed"
    assert not (
        ROOT / "checkpoints/last.pt"
    ).exists(), "Existing run: use explicit resume support, never overwrite"
    seed()
    data, ti, tm, cats, cv = load()
    model = FullMINER(cats, cv, checkpointing=cfg["checkpointing"]).cuda()
    opt = torch.optim.Adam(model.parameters(), lr=2e-5, foreach=False)
    micro = feas["selected_microbatch"]
    epochs = cfg["epochs"]
    allgroups = [np.load(OLD / f"groups_epoch{ep}.npy") for ep in range(epochs)]
    total = sum(math.ceil(len(g) / 128) for g in allgroups)
    warmup = int(0.1 * total)
    update = 0
    best = -math.inf
    curves = []
    start = time.perf_counter()
    for ep, g in enumerate(allgroups):
        model.train()
        order = np.random.default_rng(SEED + ep).permutation(len(g))
        losses = []
        for j in range(0, len(g), 128):
            if time.perf_counter() - start > 6 * 3600:
                raise RuntimeError("Six-hour runtime limit reached; latest checkpoint preserved")
            rows = g[order[j : j + 128]]
            opt.zero_grad(set_to_none=True)
            factor = (
                (update + 1) / max(1, warmup)
                if update < warmup
                else (total - update) / max(1, total - warmup)
            )
            for pg in opt.param_groups:
                pg["lr"] = 2e-5 * factor
            sample_loss = 0.0
            for z in range(0, len(rows), micro):
                small = rows[z : z + micro]
                hi, ci = inputs(small, data["events"]["train"])
                scores, reg = model(hi, ci, ti, tm)
                loss = (
                    F.cross_entropy(
                        scores,
                        torch.zeros(len(small), device=DEVICE, dtype=torch.long),
                        reduction="sum",
                    )
                    + 0.8 * reg.sum()
                ) / len(rows)
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite loss")
                loss.backward()
                sample_loss += float(loss.detach())
            if update == 0:
                write("training_first_step_gradients.json", gradient_record(model))
            opt.step()
            update += 1
            losses.append(sample_loss)
            if update % 25 == 0:
                print(
                    "TRAIN",
                    ep + 1,
                    update,
                    "/",
                    total,
                    "loss",
                    sample_loss,
                    "elapsed",
                    round(time.perf_counter() - start),
                    flush=True,
                )
        ev = evaluate_model(
            model,
            data["events"]["validation"],
            ti,
            tm,
            ROOT / f"predictions/validation_epoch{ep+1}.npz",
        )
        curves.append(
            dict(epoch=ep + 1, training_loss=float(np.mean(losses)), validation=ev, steps=update)
        )
        state = dict(
            model=model.state_dict(),
            optimizer=opt.state_dict(),
            epoch=ep + 1,
            steps=update,
            config=cfg,
        )
        torch.save(state, ROOT / "checkpoints/last.pt")
        if ev["metrics"][3] > best:
            best = ev["metrics"][3]
            torch.save(state, ROOT / "checkpoints/best.pt")
        write("learning_curves.json", curves)
        print("EPOCH_COMPLETE", ep + 1, ev, flush=True)
    write(
        "TRAINING_COMPLETE_LOCK.json",
        dict(
            best_validation_ndcg10=best,
            steps=update,
            seconds=time.perf_counter() - start,
            checkpoint_sha256=hashlib.sha256(
                (ROOT / "checkpoints/best.pt").read_bytes()
            ).hexdigest(),
            official_dev_not_used_for_selection=True,
        ),
    )


def evaluate():
    assert (ROOT / "TRAINING_COMPLETE_LOCK.json").exists()
    seed()
    data, ti, tm, cats, cv = load()
    model = FullMINER(cats, cv).cuda()
    checkpoint = torch.load(ROOT / "checkpoints/best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"])
    del checkpoint
    events = json.loads((OLD / "test/events.json").read_text())
    result = evaluate_model(model, events, ti, tm, ROOT / "predictions/official_dev.npz")
    result["protocol_note"] = (
        "Previously examined official dev, not a new untouched test; no selection on these labels"
    )
    write("official_dev_results.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["prepare", "feasibility", "train", "evaluate"])
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    try:
        globals()[args.command]()
    except Exception:
        (ROOT / (args.command + "_error.txt")).write_text(traceback.format_exc(), encoding="utf-8")
        raise

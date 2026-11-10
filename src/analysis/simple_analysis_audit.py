"""Validate training records and model states before comparing the two trained encoders."""

from project_paths import resolve as _project_path
from simple_analysis_common import *
import gc
import math


def main():
    start = time.perf_counter()
    assert not (O / "integrity_verdict.json").exists(), "Refuse overwriting completed audit"
    O.mkdir(exist_ok=True)
    (O / "temp").mkdir(exist_ok=True)
    protocol = dict(
        created_before_new_inference=True,
        scope=(
            "all30270 internal validation impressions and unchanged complete candidate "
            "lists; no official dev labels"
        ),
        primary_conditions=[
            "original_full",
            "original_category_own_lambda",
            "simplified_learned",
            "simplified_lambda0",
        ],
        additional_control=(
            "original BERT vectors with simplified learned lambda: fixed common matcher "
            "to separate coefficient difference; no lambda search"
        ),
        representation_sample=512,
        sample_seed=20261026,
        bootstrap_reps=1500,
        bootstrap_seed=7402026,
        attention="candidate-occurrence weighted on nonempty histories; H1 separately",
        reference_predictions=(
            "Existing original full/category/uniform caches and simplified epoch5 NPZ; "
            "verify reconstruction before intervention interpretation"
        ),
        no_training=True,
        no_checkpoint_changes=True,
    )
    if (O / "protocol.json").exists():
        assert (
            read(O / "protocol.json") == protocol
            and sha(O / "protocol.json") == read(O / "protocol.sha.json")["sha256"]
        )
    else:
        save("protocol.json", protocol)
        save("protocol.sha.json", dict(sha256=sha(O / "protocol.json")))
    sys.path.insert(0, str(CODE))
    import miner as m

    torch = m.torch
    torch.set_grad_enabled(False)
    data = read(D / "full_data.json")
    ev = data["events"]["validation"]
    off = np.cumsum([0] + [len(e["c"]) for e in ev])
    users = np.array([e["user"] for e in ev])
    needed = np.array(sorted(set(x for e in ev for x in e["h"] + e["c"] if x)), int)
    sample = np.sort(
        np.random.default_rng(20261026).choice(needed, min(512, len(needed)), replace=False)
    )
    np.save(O / "news_sample.npy", sample)
    protection = {}
    curve = []
    traces = {}
    costs = {}
    checkpoint_checks = []
    bestnames = {}
    lams = {}
    for label, run in [("original", OLD), ("simplified", NEW)]:
        status = read(run / "status.json")
        assert status["state"] == "completed" and status["step"] == 7405 and status["epoch"] == 5
        best = read(run / "best.json")
        recorded = status["validation_metrics"]
        assert best["epoch"] == 1 + int(np.argmax([x["metrics"][3] for x in recorded])) == 5
        bestnames[label] = best["file"]
        for epoch in range(1, 6):
            p = run / f"validation_epoch{epoch}.npz"
            v = np.load(p)
            assert np.array_equal(v["offsets"], off)
            means = v["metrics"].mean(0)
            assert np.allclose(means, recorded[epoch - 1]["metrics"], atol=1e-12, rtol=0)
            curve.append(
                dict(model=label, epoch=epoch, metrics=means.tolist(), impressions=len(ev))
            )
            protection[str(p)] = sha(p)
        for p in [
            run / "status.json",
            run / "best.json",
            run / "config.json",
            run / "config.sha.json",
            run / "input_fingerprints.json",
            run / "steps.jsonl",
            run / "events.jsonl",
            run / "monitor.jsonl",
            run / "checkpoints/latest.json",
        ]:
            protection[str(p)] = sha(p)
        rows = [
            json.loads(x) for x in (run / "steps.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        steps = [x["step"] for x in rows]
        assert steps == list(range(1, 7406)), ("Unexpected update sequence", label)
        assert all(
            np.isfinite([x["loss"], x["lr"], *x["gradient_norms"].values()]).all() for x in rows
        )
        assert sum(x["group_count"] for x in rows) == 5 * 189519 and all(
            x["group_count"] == 128 for x in rows if x["step"] % 1481
        )
        events = [json.loads(x) for x in (run / "events.jsonl").read_text().splitlines()]
        bad = [
            x
            for x in events
            if x["event"]
            in [
                "failure",
                "safety_stop",
                "checkpoint_failure",
                "checkpoint_fallback",
                "retention_failure",
            ]
        ]
        assert not bad, ("Concrete anomaly requiring review", label, bad)
        monitor = [json.loads(x) for x in (run / "monitor.jsonl").read_text().splitlines()]
        resource = [x["resources"] for x in rows] + [
            x["resources"] for x in monitor if "resources" in x
        ]
        times = [x.get("wall_update_including_cache_seconds", x["seconds"]) for x in rows]
        costs[label] = dict(
            wall_seconds=status["elapsed_seconds"],
            mean_step_seconds=float(np.mean(times)),
            median_step_seconds=float(np.median(times)),
            peak_cuda_allocated_MiB=max(x["peak_cuda_allocated_MiB"] for x in resource),
            peak_cuda_reserved_MiB=max(
                x.get("peak_cuda_reserved_MiB", x["cuda_reserved_MiB"]) for x in resource
            ),
            reserved_is_sampled_not_peak_api=label == "original",
            peak_process_working_set_MiB=max(x["process_peak_working_set_MiB"] for x in resource),
            min_available_RAM_MiB=min(x["available_RAM_MiB"] for x in resource),
            resume_events=[x for x in events if x["event"] == "resumed"],
            reported_bad_events=bad,
            updates=len(rows),
            groups=sum(x["group_count"] for x in rows),
        )
        epochs = []
        for epoch in range(1, 6):
            rr = rows[(epoch - 1) * 1481 : epoch * 1481]
            epochs.append(
                dict(
                    epoch=epoch,
                    mean_total_loss=float(np.mean([x["loss"] for x in rr])),
                    median_total_loss=float(np.median([x["loss"] for x in rr])),
                    mean_gradient_norm=float(
                        np.mean(
                            [
                                x.get(
                                    "global_gradient_norm",
                                    np.linalg.norm(list(x["gradient_norms"].values())),
                                )
                                for x in rr
                            ]
                        )
                    ),
                )
            )
        traces[label] = dict(
            step=steps,
            loss=[x["loss"] for x in rows],
            lr=[x["lr"] for x in rows],
            seconds=times,
            epoch_losses=epochs,
        )
        costs[label]["checkpoint_bytes"] = (
            (run / "checkpoints" / status["last_verified_checkpoint"]["file"]).stat().st_size
        )
        del rows, monitor
        gc.collect()
    # Verify only simplified best/final; original remains accepted baseline and uses existing audit.
    model = m.FullMINER(
        torch.from_numpy(np.load(D / "news_category.npy")).long(),
        torch.from_numpy(np.load(D / "category_glove.npy")),
        checkpointing=False,
    ).cpu()

    def tensorhash(sd):
        h = __import__("hashlib").sha256()
        for n, t in sd.items():
            h.update(n.encode())
            h.update(t.contiguous().numpy().tobytes())
        return h.hexdigest()

    for role, name in [
        ("best", bestnames["simplified"]),
        ("final", read(NEW / "status.json")["last_verified_checkpoint"]["file"]),
    ]:
        p = NEW / "checkpoints" / name
        side = read(p.with_name(name + ".manifest.json"))
        assert sha(p) == side["sha256"]
        s = torch.load(p, map_location="cpu", weights_only=False, mmap=True)
        assert (
            s["schema"] == 1
            and s["progress"]["optimizer_step"] == 7405
            and s["progress"]["accumulation_microsteps"] == 0
            and s["schedule"]["completed"] == 7405
        )
        assert (
            s["input_fingerprints"]
            == read(NEW / "input_fingerprints.json")
            == read(OLD / "input_fingerprints.json")
        )
        for k, v in s["source_hash"].items():
            original_source = Path(_project_path("assets/simplified_sources"))
            source = (
                original_source / k
                if (original_source / k).exists()
                else original_source
                / ("miner.py" if k == "loaded_model_implementation" else "engine.py")
            )
            assert sha(source) == v, ("Source differs", k)
        for tree in [s["model"], s["optimizer"]["state"]]:

            def finite(v):
                if torch.is_tensor(v) and v.is_floating_point():
                    assert bool(torch.isfinite(v).all())
                elif isinstance(v, dict):
                    for x in v.values():
                        finite(x)
                elif isinstance(v, (list, tuple)):
                    for x in v:
                        finite(x)

            finite(tree)
        model.load_state_dict(s["model"], strict=True)
        opt = torch.optim.Adam(model.parameters(), lr=2e-5, foreach=False)
        opt.load_state_dict(s["optimizer"])
        assert s["parameter_order"] == [n for n, _ in model.named_parameters()]
        lams[role] = float(s["model"]["head.lam"])
        checkpoint_checks.append(
            dict(
                role=role,
                file=str(p),
                sha256=side["sha256"],
                model_SHA256=tensorhash(s["model"]),
                CPU_strict_model_Adam_load=True,
                completed_epochs=s["progress"]["completed_validation_epochs"],
                training_complete=s["progress"].get("training_complete", False),
                lambda_value=lams[role],
                parameter_count=sum(x.numel() for x in model.parameters()),
            )
        )
        protection[str(p)] = side["sha256"]
        del s, opt
        gc.collect()
    assert (
        checkpoint_checks[0]["model_SHA256"] == checkpoint_checks[1]["model_SHA256"]
        and checkpoint_checks[1]["training_complete"]
    )
    assert read(NEW / "checkpoints/retention_status.json")["error"] is None
    original_lambda = read(SIGNAL / "context_final.json")["lambda_value"]
    assert original_lambda == read(AUDIT / "inference_check.json")["lambda_value"]
    saved = np.load(NEW / "validation_epoch5.npz")
    saved_scores = saved["scores"]
    saved_metrics = saved["metrics"]
    recomputed = np.array(
        [metric(e["labels"], saved_scores[a:b]) for e, a, b in zip(ev, off[:-1], off[1:])]
    )
    assert np.max(abs(recomputed - saved_metrics)) < 1e-12
    np.savez_compressed(O / "simplified_existing_metrics.npz", metrics=recomputed, offsets=off)
    assert np.array_equal(
        np.asarray(traces["original"]["lr"]), np.asarray(traces["simplified"]["lr"])
    )
    for p in [
        D / "full_data.json",
        D / "news_category.npy",
        D / "category_glove.npy",
        AUDIT / "best_news_vectors.npy",
        SIGNAL / "coverage_scores.npz",
        SIGNAL / "coverage_metrics.npz",
        CODE / "miner.py",
        CODE / "engine.py",
        CODE / "validation.py",
    ]:
        protection[str(p)] = sha(p)
    save("input_protection.json", protection)
    save("training_curves.json", curve)
    save("training_traces.json", traces)
    save("cost_comparison.json", costs)
    save("checkpoint_checks.json", checkpoint_checks)
    save(
        "integrity_verdict.json",
        dict(
            checkA_pass=True,
            best_epoch=5,
            steps=7405,
            epochs=5,
            checkpoint_model_weights_equal=True,
            all_source_data_and_LR_interfaces_match=True,
            anomalies_invalidating_result=[],
            original_audit_reused=True,
            simplified_saved_metrics_recomputed_max_error=float(
                np.max(abs(recomputed - saved_metrics))
            ),
            lambda_initial=1.0,
            lambda_best=lams["best"],
            lambda_final=lams["final"],
            original_lambda=original_lambda,
            internal_impressions=len(ev),
            users=len(set(users)),
            news_sample=sample.tolist(),
            needed_news=len(needed),
            total_news=len(np.load(D / "news_category.npy")),
            seconds=time.perf_counter() - start,
            no_training=True,
        ),
    )
    print(
        "CHECK_A_PASS", lams, "original_lambda", original_lambda, "needed", len(needed), flush=True
    )


if __name__ == "__main__":
    main()

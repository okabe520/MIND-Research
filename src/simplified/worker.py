"""Windows category-pooling training worker and bounded checkpoint storage."""

import argparse
import os
import sys
import time

START = time.perf_counter()
from pathlib import Path
import json

P = argparse.ArgumentParser()
P.add_argument("command", choices=["check", "run", "export", "verify"])
P.add_argument("--run-dir")
P.add_argument("--resume", action="store_true")
P.add_argument("--verification", action="store_true")
A = P.parse_args()
from operations import *

if A.command == "export":
    print(json.dumps(export(A.run_dir), ensure_ascii=False))
    sys.exit(0)
RUN = Path(A.run_dir).resolve() if A.run_dir else BUNDLE / "preflight_cache"
os.environ["MINER_PREFLIGHT_ROOT"] = str(RUN)
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
for d in ["temp", "cache/hf", "cache/cuda"]:
    (RUN / d).mkdir(parents=True, exist_ok=True)
if A.command == "run":
    RUN.mkdir(parents=True, exist_ok=True)
    sys.stdout = (RUN / "console.log").open("a", encoding="utf-8", buffering=1)
    sys.stderr = sys.stdout
from engine import Trainer, r, torch, np
import math
import shutil
import traceback
from monitor import Monitor
from checkpoint_store import (
    budget as storage_budget,
    statistics as storage_statistics,
    RetentionError,
)


def startup_check(verification):
    manifest = verify_manifest()
    assert Path(sys.executable).resolve() == PYTHON.resolve(), "Unexpected Python executable"
    assert (
        torch.__version__ == "2.5.1+cu121"
        and torch.cuda.is_available()
        and torch.cuda.is_bf16_supported()
    )
    assert power_settings()["ac_online"] == 1, "Connect AC power before starting"
    for p, h in manifest["inputs"].items():
        if sha(p) != h:
            raise ValueError("Data/model file changed: " + p)
    free, total = torch.cuda.mem_get_info()
    rr = r.resources()
    disk = shutil.disk_usage(BUNDLE).free / 2**30
    assert free / 2**20 >= 3500, "Insufficient currently available GPU memory"
    assert rr["available_RAM_MiB"] >= 3072, "Insufficient available system RAM"
    sb = storage_budget(RUN / "checkpoints")
    stats = storage_statistics(RUN / "checkpoints")
    assert (
        not stats["unowned_files"] and not stats["partial_bytes"]
    ), "Unowned or incomplete checkpoint files require review"
    required = sb["minimum_resume_free_bytes"] if A.run_dir else sb["minimum_new_run_free_bytes"]
    assert disk * 2**30 >= required, (
        "Insufficient justified rolling-checkpoint disk budget: " + str(required / 2**30) + " GiB"
    )
    with Lease():
        pass
    # Fail closed for another compute process; WDDM graphics allocations remain visible in monitoring.
    import subprocess

    q = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
    )
    foreign = []
    for line in q.stdout.splitlines():
        try:
            pid = int(line.split(",")[0])
        except ValueError:
            continue
        name = Path(line.split(",", 1)[1].strip()).name.lower() if "," in line else ""
        if pid != os.getpid() and name in ["python.exe", "pythonw.exe", "torchrun.exe"]:
            foreign.append(line)
    assert not foreign, "Another GPU compute process is active: " + repr(foreign)
    return dict(
        ok=True,
        python=sys.executable,
        gpu=torch.cuda.get_device_name(),
        resources=rr,
        disk_free_GiB=disk,
        storage_budget=sb,
        required_free_GiB=required / 2**30,
        power=power_settings(),
        manifest_hash=sha(BUNDLE / "manifest.json"),
    )


class StopRequested(Exception):
    pass


def run():
    cfg = read(RUN / "config.json")
    policy = read(RUN / "policy.json")
    manifest = verify_manifest()
    verification = bool(cfg["verification"])
    if verification:
        assert (
            RUN.is_relative_to((BUNDLE / "tests").resolve()) and 1 <= cfg["test_step_limit"] <= 12
        )
        assert policy["max_wall_seconds"] <= 600
    else:
        assert RUN.is_relative_to(
            (BUNDLE / "runs").resolve()
        ), "Formal output must be under the local bundle runs directory"
        assert (
            cfg["user_confirmed_formal_start"] is True
        ), "Formal start requires explicit local user confirmation"
    assert cfg["manifest_hash"] == sha(
        BUNDLE / "manifest.json"
    ), "Bundle version changed; do not silently resume"
    assert (
        sha(RUN / "config.json") == read(RUN / "config.sha.json")["sha256"]
    ), "Run training configuration changed"
    if (RUN / "status.json").exists() and not A.resume:
        raise RuntimeError("Existing run cannot be silently restarted")
    shutil.copy2(BUNDLE / "input_fingerprints.json", RUN / "input_fingerprints.json")
    old_budget = (
        read(RUN / "budget.json") if (RUN / "budget.json").exists() else {"elapsed_seconds": 0}
    )
    elapsed_base = float(old_budget["elapsed_seconds"])
    started = time.perf_counter()
    if A.resume:
        old_state = (
            read(RUN / "status.json").get("state") if (RUN / "status.json").exists() else None
        )
        if old_state in ["running", "starting", "validating"]:
            elapsed_base += 10  # conservative crash journal allowance
    r.PROTOCOL.update(
        execution_kind="local_verification" if verification else "user_local_formal",
        stage2_5_authorized=True,
        stage3_authorized=not verification,
        user_launched_formal=not verification,
        engine_variant=cfg["engine_variant"],
    )
    t = None
    monitor = None
    last_cp = None
    metrics = []
    cp_failures = 0
    latest_status = {}
    next_checkpoint = 0.0
    recent = []
    slow_count = 0
    baseline = None
    observations = 0
    last_obs = None
    lease = None
    session_id = uuid.uuid4().hex[:12]
    forecast_bad = 0
    last_write = 0.0

    def elapsed():
        return elapsed_base + time.perf_counter() - START

    def status(state, reason="", force=False):
        nonlocal last_write, latest_status
        if not force and time.perf_counter() - last_write < 5:
            return
        last_write = time.perf_counter()
        n = t.progress["optimizer_step"] if t else 0
        mean = float(np.mean(recent[-50:])) if recent else None
        remaining = max(0, 7405 - n)
        eta = remaining * mean if mean else None
        pending_epochs = max(0, 5 - len(metrics))
        validation_per_epoch = metrics[-1]["seconds"] if metrics else 66.7
        eta_total = (
            eta
            + pending_epochs * validation_per_epoch
            + (math.ceil(eta / 900) + pending_epochs) * 6
            if eta is not None
            else None
        )
        latest_status = dict(
            state=state,
            reason=reason,
            utc=now(),
            pid=os.getpid(),
            step=n,
            epoch=t.stream.epoch + 1 if t else 0,
            elapsed_seconds=elapsed(),
            max_wall_seconds=policy["max_wall_seconds"],
            remaining_updates=remaining,
            estimated_remaining_training_seconds=eta,
            estimated_remaining_total_seconds=eta_total,
            engineering_remaining_20percent_seconds=eta_total * 1.2
            if eta_total is not None
            else None,
            rolling_update_seconds=mean,
            last_verified_checkpoint=last_cp,
            validation_metrics=metrics,
            verification=verification,
            model_is_full_BERT=True,
            resources=monitor.last if monitor else {},
            test_step_limit=cfg["test_step_limit"],
            checkpoint_storage=storage_statistics(RUN / "checkpoints"),
            storage_budget=storage_budget(RUN / "checkpoints"),
        )
        atomic(RUN / "status.json", latest_status)
        atomic(RUN / "budget.json", dict(elapsed_seconds=elapsed(), utc=now()))

    def check_stop():
        reserve = max(15 if verification else 180, 2 * (max(recent[-20:]) if recent else 6) + 8)
        if (RUN / "stop.request").exists():
            raise StopRequested("user_safe_stop")
        if elapsed() >= policy["max_wall_seconds"] - reserve:
            raise StopRequested("runtime_budget_approaching_limit")
        if (
            shutil.disk_usage(RUN).free
            < storage_budget(RUN / "checkpoints")["minimum_runtime_free_bytes"]
        ):
            raise StopRequested("disk_space_low")
        if monitor:
            obs = monitor.last
            if obs.get("power", {}).get("ac_online") == 0:
                raise StopRequested("AC_power_disconnected")

    def save(label, roles=()):
        nonlocal last_cp, cp_failures
        check = None
        for attempt in range(2):
            try:
                torch.cuda.empty_cache()
                t.progress["wall_elapsed_seconds"] = elapsed()
                check = t.save(RUN / "checkpoints", label, roles=roles)
                cp_failures = 0
                last_cp = dict(
                    file=check["file"], sha256=check["sha256"], step=check["step"], utc=now()
                )
                event(RUN, "verified_checkpoint", **last_cp, wall_seconds=check["seconds"])
                return check
            except RetentionError as exc:
                event(RUN, "retention_failure", error=repr(exc))
                raise
            except Exception as exc:
                cp_failures += 1
                event(RUN, "checkpoint_failure", attempt=attempt + 1, error=repr(exc))
                if attempt == 1:
                    raise
        return check

    try:
        lease = Lease()
        lease.__enter__()
        if True:
            atomic(
                RUN / "pid.json",
                dict(pid=os.getpid(), started_utc=now(), launch="Windows WMI independent worker"),
            )
            status("starting", force=True)
            t = Trainer(cfg["engine_variant"], fixture=False)
            if A.resume:
                record = t.restore(RUN / "checkpoints")
                last_cp = record
                checkpoint_path = Path(record["file"])
                last_cp = dict(
                    file=str(checkpoint_path),
                    step=t.progress["optimizer_step"],
                    utc=datetime.datetime.fromtimestamp(
                        checkpoint_path.stat().st_mtime, datetime.timezone.utc
                    ).isoformat(),
                )
                event(
                    RUN,
                    "resumed",
                    checkpoint=record,
                    restored_step=t.progress["optimizer_step"],
                    session_id=session_id,
                )
                if record["fallback_failures"]:
                    event(RUN, "checkpoint_fallback", details=record)
                metrics = t.progress.get("validation_metrics", [])
            else:
                t.progress.update(
                    validation_metrics=[], completed_validation_epochs=[], validation_pending=False
                )
                save("initial")
            torch.cuda.empty_cache()
            probes = (
                {
                    n: p.detach().cpu().clone()
                    for n, p in t.model.named_parameters()
                    if n == "head.lam" or ".attention.self.query.weight" in n
                }
                if verification
                else {}
            )
            # Process-local sleep request; no persistent power-plan modification.
            assert ctypes.windll.kernel32.SetThreadExecutionState(0x80000001) != 0
            monitor = Monitor(RUN / "monitor.jsonl", r.resources, interval=5)
            monitor.phase = "training"
            monitor.start()
            next_checkpoint = elapsed() + cfg["checkpoint_seconds"]
            while True:
                check_stop()
                if verification and t.progress["optimizer_step"] >= cfg["test_step_limit"]:
                    save("verification_limit")
                    status("verification_complete", "bounded_test_only", True)
                    break
                epoch = t.stream.epoch
                if (
                    t.stream.cursor == len(t.stream.order)
                    and epoch not in t.progress["completed_validation_epochs"]
                ):
                    t.progress["validation_pending"] = True
                    save("before_validation")
                    monitor.phase = "validation"
                    status("validating", force=True)
                    from validation import evaluate

                    v = evaluate(
                        t,
                        RUN / f"validation_epoch{epoch+1}.npz",
                        check_stop,
                        lambda: status("validating"),
                    )
                    v["epoch"] = epoch + 1
                    metrics.append(v)
                    t.progress["validation_metrics"] = metrics
                    t.progress["completed_validation_epochs"].append(epoch)
                    t.progress["validation_pending"] = False
                    best = t.progress["best_validation_ndcg10"]
                    newbest = best is None or v["metrics"][3] > best
                    if newbest:
                        t.progress["best_validation_ndcg10"] = v["metrics"][3]
                    cp = save(f"epoch{epoch+1}_verified", roles=("best",) if newbest else ())
                    if newbest:
                        atomic(
                            RUN / "best.json",
                            dict(file=cp["file"], sha256=cp["sha256"], epoch=epoch + 1),
                        )
                    monitor.phase = "training"
                    if epoch == 4:
                        t.progress["training_complete"] = True
                        save("five_epochs_complete", roles=("final",))
                        status("completed", "five_epochs_complete", True)
                        break
                before = time.perf_counter()
                record = t.update(profile=False)
                if cfg["engine_variant"] == "optimized":
                    torch.cuda.empty_cache()
                record["wall_update_including_cache_seconds"] = time.perf_counter() - before
                record["session_id"] = session_id
                record["utc"] = now()
                if verification:
                    record["parameter_change_from_session_start"] = {
                        n: float((p.detach().cpu() - probes[n]).abs().max())
                        for n, p in t.model.named_parameters()
                        if n in probes
                    }
                    record["lambda_value"] = float(t.model.head.lam.detach())
                recent.append(record["wall_update_including_cache_seconds"])
                recent = recent[-60:]
                with (RUN / "steps.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps(record) + "\n")
                if len(recent) >= 20 and baseline is None:
                    baseline = float(np.median(recent[5:20]))
                if baseline is not None:
                    slow_count = slow_count + 1 if np.median(recent[-10:]) > 3 * baseline else 0
                    if slow_count >= 10:
                        raise StopRequested("sustained_severe_throughput_degradation")
                if (
                    not verification
                    and len(recent) >= 50
                    and t.progress["optimizer_step"] % 10 == 0
                ):
                    vtime = metrics[-1]["seconds"] if metrics else 66.7
                    compute = max(0, 7405 - t.progress["optimizer_step"]) * float(
                        np.mean(recent[-50:])
                    )
                    projected = (
                        elapsed()
                        + compute
                        + (5 - len(metrics)) * vtime
                        + (math.ceil(compute / 900) + 5) * 6
                    )
                    forecast_bad = (
                        forecast_bad + 1 if projected > policy["max_wall_seconds"] * 1.25 else 0
                    )
                    if forecast_bad >= 3:
                        raise StopRequested("projected_completion_materially_over_budget")
                obs = monitor.last
                if obs.get("elapsed") != last_obs and "resources" in obs:
                    last_obs = obs["elapsed"]
                    rr = obs["resources"]
                    observations = (
                        observations + 1
                        if rr["available_RAM_MiB"] < 512 or rr["commit_headroom_MiB"] < 2048
                        else 0
                    )
                    if observations >= 3:
                        raise StopRequested("sustained_system_memory_pressure")
                if elapsed() >= next_checkpoint:
                    save("periodic")
                    next_checkpoint = elapsed() + cfg["checkpoint_seconds"]
                status("running")
    except StopRequested as exc:
        reason = str(exc)
        event(RUN, "safety_stop" if reason != "user_safe_stop" else "user_stop", reason=reason)
        if t and t.progress["accumulation_microsteps"] == 0:
            try:
                save("safe_stop")
            except Exception:
                pass  # previous validated generation remains authoritative
        status("stopped", reason, True)
    except BaseException as exc:
        event(RUN, "failure", error=repr(exc), traceback=traceback.format_exc())
        # Never publish partially accumulated/non-finite state after an unexpected failure.
        status("failed", repr(exc), True)
        print(traceback.format_exc(), flush=True)
    finally:
        if monitor:
            monitor.stop()
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        try:
            export(RUN)
        except Exception as exc:
            print("EXPORT_ERROR", repr(exc), flush=True)
        if latest_status:
            latest_status["elapsed_seconds"] = elapsed()
            latest_status["utc"] = now()
            latest_status["budget_overrun_seconds"] = max(
                0.0, elapsed() - policy["max_wall_seconds"]
            )
            atomic(RUN / "status.json", latest_status)
            atomic(RUN / "budget.json", dict(elapsed_seconds=elapsed(), utc=now()))
        if lease:
            lease.__exit__(None, None, None)
    if latest_status.get("state") == "failed":
        raise SystemExit(2)


if A.command == "verify":
    state, record = r.load_validated(RUN / "checkpoints")
    print(json.dumps(dict(ok=True, record=record, step=state["progress"]["optimizer_step"])))
elif A.command == "check":
    print(json.dumps(startup_check(A.verification), ensure_ascii=False))
elif A.command == "run":
    run()

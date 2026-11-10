"""Training locks, file checks, power state and run-log exports."""

from project_paths import resolve as _project_path
import ctypes
import datetime
import hashlib
import json
import os
import shutil
import time
import uuid
from pathlib import Path

BUNDLE = Path(__file__).resolve().parents[1]
PYTHON = Path(_project_path("python"))


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def atomic(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(8 * 2**20), b""):
            h.update(b)
    return h.hexdigest()


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def event(run, kind, **values):
    payload = dict(utc=now(), event=kind)
    payload.update(values)
    with (Path(run) / "events.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")
        f.flush()


class Lease:
    def __init__(self):
        self.f = None

    def __enter__(self):
        import msvcrt

        self.f = (BUNDLE / "active.lock").open("a+b")
        self.f.seek(0)
        if self.f.read(1) == b"":
            self.f.write(b"0")
            self.f.flush()
        self.f.seek(0)
        try:
            msvcrt.locking(self.f.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            self.f.close()
            raise RuntimeError("Another local MINER worker is active")
        return self

    def __exit__(self, *args):
        import msvcrt

        if self.f is None or self.f.closed:
            return
        self.f.seek(0)
        msvcrt.locking(self.f.fileno(), msvcrt.LK_UNLCK, 1)
        self.f.close()


def power_settings():
    class P(ctypes.Structure):
        _fields_ = [
            ("AC", ctypes.c_ubyte),
            ("flag", ctypes.c_ubyte),
            ("battery", ctypes.c_ubyte),
            ("reserved", ctypes.c_ubyte),
            ("life", ctypes.c_ulong),
            ("full", ctypes.c_ulong),
        ]

    p = P()
    assert ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(p))
    scheme = ctypes.c_void_p()
    dll = ctypes.windll.powrprof
    result = dict(ac_online=int(p.AC), battery_percent=int(p.battery))
    if dll.PowerGetActiveScheme(None, ctypes.byref(scheme)) == 0:
        for name, group, setting in [
            (
                "AC_sleep_seconds",
                "238c9fa8-0aad-41ed-83f4-97be242c8f20",
                "29f6c1db-86da-48c5-9fdb-f2b67b1f44da",
            ),
            (
                "AC_lid_action",
                "4f971e89-eebd-4455-a8de-9e59040e7347",
                "5ca83367-6e45-459f-a27b-476b1d01c936",
            ),
        ]:
            g = ctypes.create_string_buffer(uuid.UUID(group).bytes_le, 16)
            s = ctypes.create_string_buffer(uuid.UUID(setting).bytes_le, 16)
            v = ctypes.c_ulong()
            code = dll.PowerReadACValueIndex(
                None, scheme, ctypes.byref(g), ctypes.byref(s), ctypes.byref(v)
            )
            result[name] = int(v.value) if code == 0 else None
        ctypes.windll.kernel32.LocalFree(scheme)
    return result


def verify_manifest():
    manifest = read(BUNDLE / "manifest.json")
    for relative, h in manifest["files"].items():
        p = (BUNDLE / relative).resolve()
        if not p.is_relative_to(BUNDLE.resolve()) or sha(p) != h:
            raise ValueError("Source/config hash mismatch: " + relative)
    return manifest


def export(run):
    run = Path(run).resolve()
    status = read(run / "status.json") if (run / "status.json").exists() else {}

    def jsonlines(path):
        if not path.exists():
            return []
        out = []
        parts = path.read_text(encoding="utf-8").splitlines()
        for i, line in enumerate(parts):
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                if i != len(parts) - 1:
                    raise
        return out

    rows = jsonlines(run / "steps.jsonl")
    events = jsonlines(run / "events.jsonl")
    monitor = jsonlines(run / "monitor.jsonl")
    summary = dict(
        status=status,
        physical_update_records=len(rows),
        unique_logged_steps=len({x["step"] for x in rows}),
        latest_logged_step=rows[-1]["step"] if rows else None,
        anomalies=[
            x
            for x in events
            if x["event"] in ["failure", "safety_stop", "checkpoint_failure", "checkpoint_fallback"]
        ],
        verification=read(run / "config.json")["verification"],
        export_utc=now(),
    )
    atomic(run / "export_summary.json", summary)
    text = "# MINER local run export\n\n"
    text += f"State: {status.get('state','unknown')}; reason: {status.get('reason','')}.\n\n"
    text += (
        f"Completed updates: {status.get('step',0)}; epoch: {status.get('epoch',0)}; "
        f"elapsed wall time: {status.get('elapsed_seconds',0):.1f} s.\n\n"
    )
    text += (
        f"Recorded {len(rows)} physical updates (resume replay may repeat steps); "
        f"unique logged logical steps: {summary['unique_logged_steps']}. "
        f"Verification mode: {summary['verification']}.\n\n"
    )
    text += (
        "Validation metrics and progress: status.json; update values: steps.jsonl; "
        "resources: monitor.jsonl; failures/resume events: events.jsonl.\n"
    )
    metrics = status.get("validation_metrics", [])
    if metrics:
        text += "\n|Epoch|AUC|MRR|nDCG@5|nDCG@10|\n|---|---|---|---|---|\n"
        for v in metrics:
            text += "|" + str(v["epoch"]) + "|" + "|".join(f"{x:.6f}" for x in v["metrics"]) + "|\n"
    if rows:
        import csv
        import statistics

        times = [x.get("wall_update_including_cache_seconds", x["seconds"]) for x in rows]
        text += (
            f"\nMean update time: {statistics.mean(times):.3f} s; "
            f"median: {statistics.median(times):.3f} s; "
            f"last recorded loss: {rows[-1]['loss']:.5f}.\n"
        )
        columns = [
            "step",
            "session_id",
            "epoch",
            "lr",
            "loss",
            "seconds",
            "wall_update_including_cache_seconds",
            "global_gradient_norm",
        ]
        with (run / "training_steps.csv").open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        try:
            os.environ["MPLCONFIGDIR"] = str(run / "cache/matplotlib")
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig, axes = plt.subplots(2, 2, figsize=(10, 6), constrained_layout=True)
            xs = [x["step"] for x in rows]
            for ax, key, label in [
                (axes[0, 0], "loss", "Loss"),
                (axes[0, 1], "lr", "Learning rate"),
                (axes[1, 0], "global_gradient_norm", "Gradient norm"),
            ]:
                ax.plot(xs, [x.get(key, float("nan")) for x in rows])
                ax.set_ylabel(label)
                ax.set_xlabel("Recorded logical step")
                ax.grid(alpha=0.2)
            axes[1, 1].plot(xs, times)
            axes[1, 1].set_ylabel("Seconds per update")
            axes[1, 1].set_xlabel("Recorded logical step")
            axes[1, 1].grid(alpha=0.2)
            fig.savefig(run / "training_curves.png", dpi=140)
            plt.close(fig)
            text += "\nTraining curves: training_curves.png; resumed runs retain repeated logical steps.\n"
        except Exception as exc:
            text += "\nPlot export unavailable; CSV/JSON remain available: " + repr(exc) + "\n"
    observed = [x["resources"] for x in monitor if "resources" in x]
    if observed:
        text += (
            f"\nObserved peak GPU allocation: "
            f"{max(x['peak_cuda_allocated_MiB'] for x in observed):.1f} MiB; "
            f"minimum available system RAM: "
            f"{min(x['available_RAM_MiB'] for x in observed):.1f} MiB.\n"
        )
    if summary["anomalies"]:
        text += "\nAnomalies and fallback events:\n" + "".join(
            "- " + str(x.get("reason", x.get("error", x["event"]))) + "\n"
            for x in summary["anomalies"]
        )
    text += "Metrics from fewer than five completed epochs are intermediate results.\n"
    (run / "run_summary.md").write_text(text, encoding="utf-8")
    # Archive the run's JSON, CSV, text and diagnostic plots.
    import zipfile

    target = run / "logs_export.zip"
    tmp = run / "logs_export.partial"
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for p in run.iterdir():
            if p.is_file() and p.suffix in [".json", ".jsonl", ".log", ".md", ".csv", ".png"]:
                z.write(p, p.name)
    os.replace(tmp, target)
    return dict(summary=str(run / "run_summary.md"), archive=str(target))

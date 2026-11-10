"""Sample RAM, GPU and process resources during local Windows training."""

import ctypes
import json
import subprocess
import threading
import time
from pathlib import Path


class PDH:
    def __init__(self):
        self.dll = ctypes.windll.pdh
        self.query = ctypes.c_void_p()
        self.counters = {}
        self.errors = {}
        if self.dll.PdhOpenQueryW(None, 0, ctypes.byref(self.query)) != 0:
            return
        paths = {
            "pages_input_sec": r"\Memory\Pages Input/sec",
            "page_reads_sec": r"\Memory\Page Reads/sec",
            "pages_output_sec": r"\Memory\Pages Output/sec",
            "pagefile_percent": r"\Paging File(_Total)\% Usage",
        }
        for name, path in paths.items():
            handle = ctypes.c_void_p()
            status = self.dll.PdhAddEnglishCounterW(
                self.query, ctypes.c_wchar_p(path), 0, ctypes.byref(handle)
            )
            if status == 0:
                self.counters[name] = handle
            else:
                self.errors[name] = int(status)
        self.dll.PdhCollectQueryData(self.query)

    def sample(self):
        class Value(ctypes.Structure):
            _fields_ = [("status", ctypes.c_ulong), ("value", ctypes.c_double)]

        out = {}
        self.dll.PdhCollectQueryData(self.query)
        for name, handle in self.counters.items():
            v = Value()
            status = self.dll.PdhGetFormattedCounterValue(handle, 0x200, None, ctypes.byref(v))
            out[name] = float(v.value) if status == 0 and v.status in [0, 1] else None
        out["unavailable_counter_errors"] = self.errors
        return out

    def close(self):
        if self.query:
            self.dll.PdhCloseQuery(self.query)


def power():
    class Status(ctypes.Structure):
        _fields_ = [
            ("ACLineStatus", ctypes.c_ubyte),
            ("BatteryFlag", ctypes.c_ubyte),
            ("BatteryLifePercent", ctypes.c_ubyte),
            ("SystemStatusFlag", ctypes.c_ubyte),
            ("BatteryLifeTime", ctypes.c_ulong),
            ("BatteryFullLifeTime", ctypes.c_ulong),
        ]

    s = Status()
    ok = ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(s))
    return (
        dict(ac_online=int(s.ACLineStatus), battery_percent=int(s.BatteryLifePercent)) if ok else {}
    )


def gpu():
    fields = "memory.total,memory.used,utilization.gpu,utilization.memory,temperature.gpu,power.draw,clocks.sm"
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=" + fields, "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        timeout=8,
    )
    if result.returncode:
        return dict(error=result.stderr.strip())
    names = [
        "dedicated_total_MiB",
        "dedicated_used_MiB",
        "gpu_util_percent",
        "memory_util_percent",
        "temperature_C",
        "power_W",
        "sm_MHz",
    ]
    row = result.stdout.splitlines()[0].split(",")
    out = {}
    for name, value in zip(names, row):
        try:
            out[name] = float(value.strip())
        except ValueError:
            out[name] = None
    if out.get("dedicated_total_MiB") is not None and out.get("dedicated_used_MiB") is not None:
        out["dedicated_free_MiB"] = out["dedicated_total_MiB"] - out["dedicated_used_MiB"]
    return out


class Monitor:
    def __init__(self, path, resource_function, interval=5):
        self.path = Path(path)
        self.resources = resource_function
        self.interval = interval
        self.phase = "initialization"
        self.last = {}
        self.stop_event = threading.Event()
        self.started = time.perf_counter()
        self.thread = threading.Thread(target=self.run, daemon=True)

    def start(self):
        self.thread.start()

    def run(self):
        pdh = PDH()
        try:
            with self.path.open("a", encoding="utf-8") as f:
                while not self.stop_event.is_set():
                    try:
                        sample = dict(
                            elapsed=time.perf_counter() - self.started,
                            unix_time=time.time(),
                            phase=self.phase,
                            resources=self.resources(),
                            gpu=gpu(),
                            power=power(),
                            paging=pdh.sample(),
                        )
                    except Exception as exc:
                        sample = dict(
                            elapsed=time.perf_counter() - self.started,
                            error=repr(exc),
                            phase=self.phase,
                        )
                    self.last = sample
                    f.write(json.dumps(sample) + "\n")
                    f.flush()
                    self.stop_event.wait(self.interval)
        finally:
            pdh.close()

    def stop(self):
        self.stop_event.set()
        self.thread.join(timeout=15)

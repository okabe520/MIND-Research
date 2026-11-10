"""Atomically save, verify and retain model, optimizer and sampling states."""

import os
import json
import hashlib
import uuid
import time
import shutil
import contextlib
from pathlib import Path

OWNER = ".retention_owner.json"


class RetentionError(RuntimeError):
    pass


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))


def atomic(p, v):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + "." + uuid.uuid4().hex + ".partial")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(v, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)


def digest(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for x in iter(lambda: f.read(8 * 2**20), b""):
            h.update(x)
    return h.hexdigest()


def validate_state(s):
    import torch

    assert s["schema"] == 1 and s["progress"]["accumulation_microsteps"] == 0
    assert s["progress"]["optimizer_step"] == s["schedule"]["completed"]
    for key in [
        "model",
        "optimizer",
        "rng",
        "stream",
        "protocol",
        "source_hash",
        "input_fingerprints",
        "parameter_order",
    ]:
        assert key in s

    def finite(v):
        if torch.is_tensor(v) and v.is_floating_point():
            assert bool(torch.isfinite(v).all()), "nonfinite state"
        elif isinstance(v, dict):
            for x in v.values():
                finite(x)
        elif isinstance(v, (list, tuple)):
            for x in v:
                finite(x)

    finite(s["model"])
    finite(s["optimizer"])


def budget(directory=None):
    config = read(Path(__file__).resolve().parents[1] / "storage_budget.json")
    c = config["checkpoint_capacity_bytes"]
    logs = config["logs_evaluation_bytes"]
    margin = config["safety_margin_bytes"]
    stats = statistics(directory) if directory else dict(checkpoint_bytes=0, pinned_count=0)
    extra = stats["pinned_count"]
    peak = (5 + extra) * c
    return dict(
        **config,
        standard_max_roles=4,
        temporary_checkpoint_slots=5,
        extra_registered_pins=extra,
        steady_checkpoint_budget_bytes=(4 + extra) * c,
        peak_checkpoint_budget_bytes=peak,
        minimum_new_run_free_bytes=peak + logs + margin,
        minimum_resume_free_bytes=max(
            c + logs + margin, peak + logs + margin - stats["checkpoint_bytes"]
        ),
        minimum_runtime_free_bytes=c + logs + margin,
    )


def statistics(directory):
    d = Path(directory) if directory else None
    files = list(d.glob("*.pt")) if d and d.exists() else []
    try:
        idx = read(d / "latest.json")
        roles = idx.get("roles", {})
    except Exception:
        roles = {}
    try:
        pins = read(d / "retention_pins.json").get("pins", []) if d else []
    except Exception:
        pins = []
    return dict(
        checkpoint_count=len(files),
        checkpoint_bytes=sum(p.stat().st_size for p in files),
        partial_bytes=sum(p.stat().st_size for p in d.glob("*.partial")) if d and d.exists() else 0,
        pinned_count=len(pins),
        roles=roles,
        cleanup_error=read(d / "retention_status.json").get("error")
        if d and (d / "retention_status.json").exists()
        else None,
        unowned_files=[
            p.name for p in files if not p.with_name(p.name + ".manifest.json").exists()
        ],
    )


class Store:
    def __init__(self, directory, hook=None):
        self.d = Path(directory).resolve()
        self.hook = hook or (lambda stage, store: None)
        assert not Path(directory).is_symlink(), "Symlink store refused"

    def hit(self, stage):
        self.hook(stage, self)

    def log(self, event, **kw):
        with (self.d / "retention_audit.jsonl").open("a", encoding="utf-8") as f:
            f.write(
                json.dumps(dict(unix_ns=time.time_ns(), event=event, **kw), ensure_ascii=False)
                + "\n"
            )
            f.flush()
            os.fsync(f.fileno())

    @contextlib.contextmanager
    def lock(self, create=False):
        import msvcrt

        self.d.mkdir(parents=True, exist_ok=True)
        with (self.d / ".store.lock").open("a+b") as f:
            if f.tell() == 0:
                f.write(b"0")
                f.flush()
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            try:
                if create and not (self.d / OWNER).exists():
                    assert not list(self.d.glob("*.pt")) and not list(
                        self.d.glob("*.partial")
                    ), "Unknown/legacy files: no automatic ownership adoption"
                    atomic(
                        self.d / OWNER,
                        dict(schema=1, owner=uuid.uuid4().hex, directory=str(self.d)),
                    )
                self.owner = read(self.d / OWNER)["owner"]
                yield
            finally:
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)

    def path(self, name):
        assert Path(name).name == name and name.endswith(".pt")
        p = self.d / name
        assert p.resolve().parent == self.d and not p.is_symlink()
        return p

    def catalog(self):
        entries = []
        issues = []
        for p in self.d.glob("*.pt.manifest.json"):
            try:
                x = read(p)
                assert x["owner"] == self.owner and x["schema"] == 1
                assert p.name == x["file"] + ".manifest.json"
                self.path(x["file"])
                entries.append(x)
            except Exception as ex:
                issues.append(dict(file=p.name, error=repr(ex)))
        return sorted(entries, key=lambda x: x["sequence"], reverse=True), issues

    def checked(self, e, return_state=False):
        import torch

        p = self.path(e["file"])
        assert p.stat().st_size == e["bytes"] and digest(p) == e["sha256"], "SHA256/size mismatch"
        s = torch.load(p, map_location="cpu", weights_only=False)
        validate_state(s)
        assert s["progress"]["optimizer_step"] == e["step"]
        if return_state:
            return s

    def collect(self):
        entries, issues = self.catalog()
        valid = []
        for e in entries:
            try:
                self.checked(e)
                valid.append(e)
            except Exception as ex:
                issues.append(dict(file=e["file"], error=repr(ex)))
        return valid, issues

    def roles(self, entries):
        roles = {}
        if entries:
            roles["latest"] = entries[0]["file"]
        if len(entries) > 1:
            roles["previous"] = entries[1]["file"]
        best = [x for x in entries if x.get("best_metric") is not None]
        if best:
            # Max metric, earliest strict improvement on exact ties.
            roles["best"] = max(best, key=lambda x: (x["best_metric"], -x["sequence"]))["file"]
        finals = [x for x in entries if x.get("final_completed")]
        if finals:
            roles["final"] = finals[0]["file"]
        return roles

    def publish(self, state, label, best=False, final=False):
        import torch

        validate_state(state)
        assert label and all(c.isalnum() or c == "_" for c in label)
        with self.lock(create=True):
            existing, _ = self.catalog()
            assert not statistics(self.d)["unowned_files"] and not list(
                self.d.glob("*.partial")
            ), "Unowned or interrupted files present; preserve and review before saving"
            # Unknown partials are never silently removed or overwritten.
            name = (
                f'{label}_step{state["progress"]["optimizer_step"]:04d}_{uuid.uuid4().hex[:8]}.pt'
            )
            target = self.path(name)
            tmp = target.with_name(target.name + ".partial")
            start = time.perf_counter()
            metric = state["progress"].get("best_validation_ndcg10") if best else None
            if best:
                assert isinstance(metric, (int, float)) and __import__("math").isfinite(metric)
            if final:
                assert state["progress"].get("training_complete")
            try:
                self.hit("before_write")
                with tmp.open("wb") as f:
                    torch.save(state, f)
                    f.flush()
                    os.fsync(f.fileno())
                self.hit("after_write")
                size = tmp.stat().st_size
                if size > budget()["checkpoint_capacity_bytes"]:
                    raise RetentionError(
                        "Measured checkpoint exceeds budget capacity; prior states preserved"
                    )
                h = digest(tmp)
                test = torch.load(tmp, map_location="cpu", weights_only=False)
                validate_state(test)
                assert (
                    test["progress"] == state["progress"] and test["schedule"] == state["schedule"]
                )
                del test
                self.hit("verified_temp")
                os.replace(tmp, target)
                self.hit("weight_published")
                entry = dict(
                    schema=1,
                    owner=self.owner,
                    file=name,
                    sha256=h,
                    bytes=size,
                    step=state["progress"]["optimizer_step"],
                    sequence=max(
                        time.time_ns(), max((e["sequence"] for e in existing), default=0) + 1
                    ),
                    best_metric=metric,
                    epoch=state["stream"]["epoch"] + 1,
                    final_completed=bool(final),
                )
                atomic(target.with_name(name + ".manifest.json"), entry)
                self.hit("sidecar_published")
                # Sidecars preserve committed role information if index/role pointer writes crash.
                valid, issues = self.collect()
                assert name in {e["file"] for e in valid}
                if issues:
                    raise RetentionError(
                        "Corrupted/unknown existing states require review; role pointers unchanged: "
                        + repr(issues)
                    )
                roles = self.roles(valid)
                atomic(
                    self.d / "latest.json",
                    dict(schema=2, owner=self.owner, generations=valid, roles=roles),
                )
                self.hit("index_published")
                self.sync_pointers(valid, roles)
                self.hit("roles_published")
                self.prune_locked(valid, issues)
                self.hit("rotation_complete")
                result = dict(
                    **entry, seconds=time.perf_counter() - start, storage=statistics(self.d)
                )
                self.log("published", entry=entry)
                return result
            except BaseException as ex:
                atomic(
                    self.d / "retention_status.json",
                    dict(
                        error=repr(ex),
                        safe_action="No further deletion; prior or newly committed checkpoints remain discoverable",
                    ),
                )
                self.log("failure", error=repr(ex), candidate=name)
                raise RetentionError(str(ex)) from ex

    def sync_pointers(self, valid, roles):
        byname = {e["file"]: e for e in valid}
        for role in ["best", "final"]:
            if role in roles:
                e = byname[roles[role]]
                atomic(
                    self.d.parent / (role + ".json"),
                    dict(file=e["file"], sha256=e["sha256"], epoch=e["epoch"]),
                )

    def prune_locked(self, valid, issues):
        # Any unresolved invalid owned checkpoint stops deletion; unknown files stay untouched.
        if issues:
            raise RetentionError(
                "Invalid/unknown sidecars present; cleanup paused: " + repr(issues)
            )
        roles = self.roles(valid)
        keep = set(roles.values())
        pins = (
            read(self.d / "retention_pins.json").get("pins", [])
            if (self.d / "retention_pins.json").exists()
            else []
        )
        for pin in pins:
            matches = [
                e for e in valid if e["file"] == pin["file"] and e["sha256"] == pin["sha256"]
            ]
            assert matches, "Unresolved external pin"
            keep.add(pin["file"])
        for role in ["best", "final"]:
            pointer = self.d.parent / (role + ".json")
            if pointer.exists():
                pin = read(pointer)
                assert pin["file"] in keep and any(
                    e["file"] == pin["file"] and e["sha256"] == pin["sha256"] for e in valid
                ), "Unresolved role pointer"
        # Retained states were all just SHA+load checked by collect().
        atomic(
            self.d / "latest.json",
            dict(
                schema=2,
                owner=self.owner,
                generations=[e for e in valid if e["file"] in keep],
                roles=roles,
            ),
        )
        archive = self.d / "archived_manifests"
        archive.mkdir(exist_ok=True)
        for e in valid:
            if e["file"] in keep:
                continue
            p = self.path(e["file"])
            m = p.with_name(p.name + ".manifest.json")
            if p.stat().st_nlink != 1:
                raise RetentionError("External hard link; cleanup paused")
            if digest(p) != e["sha256"]:
                raise RetentionError("File changed since verification; cleanup paused")
            self.hit("before_delete")
            # Windows exclusive open checks existing handles; do not delete in-use files.
            import ctypes

            kernel = ctypes.windll.kernel32
            kernel.CreateFileW.restype = ctypes.c_void_p
            kernel.CreateFileW.argtypes = [
                ctypes.c_wchar_p,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_void_p,
            ]
            handle = kernel.CreateFileW(str(p), 0x80000000, 0, None, 3, 0, None)
            if handle == ctypes.c_void_p(-1).value:
                raise RetentionError("Checkpoint in use; cleanup paused")
            kernel.CloseHandle(ctypes.c_void_p(handle))
            shutil.copy2(m, archive / m.name)
            self.log("delete_intent", entry=e)
            p.unlink()
            m.unlink()
            self.log("deleted", entry=e)
        atomic(
            self.d / "retention_status.json",
            dict(error=None, roles=roles, checkpoint_count=len(list(self.d.glob("*.pt")))),
        )

    def load(self):
        # Discovery is read-only and does not require a valid index.
        self.owner = read(self.d / OWNER)["owner"]
        entries, issues = self.catalog()
        for e in entries:
            try:
                return self.checked(e, True), dict(
                    file=str(self.path(e["file"])), fallback_failures=issues
                )
            except Exception as ex:
                issues.append(dict(file=e["file"], error=repr(ex)))
        raise RetentionError("No valid owned checkpoint: " + repr(issues))

    def repair(self):
        with self.lock():
            valid, issues = self.collect()
            if not valid:
                raise RetentionError("No valid states; cannot repair")
            roles = self.roles(valid)
            for role in ["best", "final"]:
                pointer = self.d.parent / (role + ".json")
                if pointer.exists():
                    pin = read(pointer)
                    if not any(
                        e["file"] == pin["file"] and e["sha256"] == pin["sha256"] for e in valid
                    ):
                        self.log("required_role_unavailable", role=role, file=pin["file"])
                        raise RetentionError(
                            "Required best/final unavailable; do not silently downgrade selection"
                        )
            atomic(
                self.d / "latest.json",
                dict(schema=2, owner=self.owner, generations=valid, roles=roles),
            )
            self.sync_pointers(valid, roles)
            # Index repair never deletes corrupted/unknown states.
            self.log("index_repair", issues=issues)
            return dict(roles=roles, issues=issues)

    def pin(self, name, reason):
        assert reason.strip()
        with self.lock():
            entries, _ = self.catalog()
            e = next(x for x in entries if x["file"] == name)
            self.checked(e)
            p = self.d / "retention_pins.json"
            data = read(p) if p.exists() else {"pins": []}
            if not any(x["file"] == name for x in data["pins"]):
                data["pins"].append(dict(file=name, sha256=e["sha256"], reason=reason))
            atomic(p, data)
            self.log("external_pin", file=name, reason=reason)
            return data

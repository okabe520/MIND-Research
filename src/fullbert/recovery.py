"""Full-BERT training state, sampling stream, learning-rate schedule and checkpoints."""

from project_paths import resolve as _project_path
import os
from pathlib import Path

ROOT = Path(os.environ.get("MINER_PREFLIGHT_ROOT", _project_path("outputs/fullbert_training")))
os.environ["MINER_FULL_ROOT"] = str(ROOT)
import sys

sys.path.insert(0, str(Path(__file__).parents[1] / "fullbert_reproduction"))
from miner import FullMINER, OLD, torch, np, F
import collections
import hashlib
import json
import math
import random
import time
import uuid

BASE = Path(_project_path("assets/fullbert_inputs"))
PROTOCOL = dict(
    seed=20261024,
    lr=2e-5,
    batch=128,
    microbatch=32,
    epochs=5,
    beta=0.8,
    k=32,
    context=200,
    optimizer="Adam",
    adam_betas=[0.9, 0.999],
    adam_eps=1e-8,
    weight_decay=0,
    warmup_fraction=0.1,
    amp="bf16_bert_fp32_head",
    checkpointing=True,
    formal_budget_hours=11,
    stage1_authorized=True,
    stage2_authorized=False,
    stage3_authorized=False,
)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 2**20), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".partial")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def seed_all(seed):
    """Seed Python, NumPy, CPU Torch and CUDA Torch generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def capture_rng():
    """Capture all random-generator states used by sampling and BERT dropout."""
    return dict(
        python=random.getstate(),
        numpy=np.random.get_state(),
        cpu=torch.get_rng_state(),
        cuda=[x.cpu() for x in torch.cuda.get_rng_state_all()],
    )


def restore_rng(state):
    """Restore Python/NumPy/Torch states at an optimizer-update boundary."""
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["cpu"].cpu())
    torch.cuda.set_rng_state_all([x.cpu() for x in state["cuda"]])


def peek_rng():
    state = capture_rng()
    out = dict(
        python=random.random(),
        numpy=float(np.random.random()),
        cpu=torch.rand(4).tolist(),
        cuda=torch.rand(4, device="cuda").tolist(),
    )
    restore_rng(state)
    return out


class StepSchedule:
    """Explicit optimizer-update counter, serialized independently of Adam."""

    def __init__(self, total_steps=7405, lr=2e-5):
        self.total_steps = total_steps
        self.warmup_steps = int(total_steps * 0.1)
        self.base_lr = lr
        self.completed = 0

    def next_lr(self):
        """Return the next update LR with 10% warmup followed by linear decay."""
        s = self.completed
        f = (
            (s + 1) / max(1, self.warmup_steps)
            if s < self.warmup_steps
            else (self.total_steps - s) / max(1, self.total_steps - self.warmup_steps)
        )
        return self.base_lr * max(0.0, f)

    def apply(self, optimizer):
        for p in optimizer.param_groups:
            p["lr"] = self.next_lr()

    def state_dict(self):
        return dict(vars(self))

    def load_state_dict(self, state):
        assert (
            state["total_steps"] == self.total_steps and state["warmup_steps"] == self.warmup_steps
        )
        assert state["base_lr"] == self.base_lr
        self.completed = int(state["completed"])


class GroupStream:
    def __init__(self, groups, fixture_indices=None):
        self.groups = groups
        self.fixture_indices = fixture_indices
        self.epoch = 0
        self.cursor = 0
        self.order = self.make_order()

    def make_order(self):
        """Generate the epoch permutation from the fixed training seed plus epoch."""
        n = (
            len(self.groups[self.epoch])
            if self.fixture_indices is None
            else len(self.fixture_indices[self.epoch])
        )
        return np.random.default_rng(PROTOCOL["seed"] + self.epoch).permutation(n)

    def next_batch(self):
        """Select the next ordered groups; commit advances the cursor after Adam."""
        if self.cursor == len(self.order):
            self.epoch += 1
            self.cursor = 0
            if self.epoch >= len(self.groups):
                raise StopIteration
            self.order = self.make_order()
        indices = self.order[self.cursor : self.cursor + 128]
        real = (
            indices if self.fixture_indices is None else self.fixture_indices[self.epoch][indices]
        )
        return self.groups[self.epoch][real], real.copy()

    def commit(self, n):
        self.cursor += n

    def state_dict(self):
        return dict(
            epoch=self.epoch,
            cursor=self.cursor,
            order=self.order.copy(),
            fixture_indices=self.fixture_indices,
        )

    def load_state_dict(self, s):
        self.epoch = int(s["epoch"])
        self.cursor = int(s["cursor"])
        self.order = np.asarray(s["order"])
        if self.fixture_indices is None:
            assert s["fixture_indices"] is None
        else:
            assert all(
                np.array_equal(x, y) for x, y in zip(self.fixture_indices, s["fixture_indices"])
            )
        assert np.array_equal(self.order, self.make_order()) and 0 <= self.cursor <= len(self.order)


def resources():
    import ctypes

    class MEMORY(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
            (k, ctypes.c_ulonglong)
            for k in [
                "total_physical",
                "available_physical",
                "total_pagefile",
                "available_pagefile",
                "total_virtual",
                "available_virtual",
                "available_extended_virtual",
            ]
        ]

    m = MEMORY()
    m.length = ctypes.sizeof(m)
    assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    free, total = torch.cuda.mem_get_info()

    class PROCESS(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong)] + [
            (k, ctypes.c_size_t)
            for k in [
                "PeakWorkingSetSize",
                "WorkingSetSize",
                "QuotaPeakPagedPoolUsage",
                "QuotaPagedPoolUsage",
                "QuotaPeakNonPagedPoolUsage",
                "QuotaNonPagedPoolUsage",
                "PagefileUsage",
                "PeakPagefileUsage",
            ]
        ]

    process = PROCESS()
    process.cb = ctypes.sizeof(process)
    ctypes.windll.kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    handle = ctypes.windll.kernel32.GetCurrentProcess()
    ok = ctypes.windll.psapi.GetProcessMemoryInfo(
        ctypes.c_void_p(handle), ctypes.byref(process), ctypes.sizeof(process)
    )
    return dict(
        process_working_set_MiB=process.WorkingSetSize / 2**20 if ok else None,
        process_peak_working_set_MiB=process.PeakWorkingSetSize / 2**20 if ok else None,
        process_page_faults=process.PageFaultCount if ok else None,
        available_RAM_MiB=m.available_physical / 2**20,
        total_RAM_MiB=m.total_physical / 2**20,
        commit_headroom_MiB=m.available_pagefile / 2**20,
        commit_limit_MiB=m.total_pagefile / 2**20,
        cuda_free_MiB=free / 2**20,
        cuda_total_MiB=total / 2**20,
        cuda_allocated_MiB=torch.cuda.memory_allocated() / 2**20,
        cuda_reserved_MiB=torch.cuda.memory_reserved() / 2**20,
        peak_cuda_allocated_MiB=torch.cuda.max_memory_allocated() / 2**20,
    )


def assert_finite_tree(obj, prefix=""):
    if torch.is_tensor(obj):
        if obj.is_floating_point() and not bool(torch.isfinite(obj).all()):
            raise ValueError("Nonfinite state: " + prefix)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            assert_finite_tree(v, prefix + "." + str(k))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            assert_finite_tree(v, prefix + "." + str(i))


def load_validated(directory):
    directory = Path(directory)
    failures = []
    entries = []
    try:
        entries = json.loads((directory / "latest.json").read_text("utf-8"))["generations"]
    except Exception as exc:
        failures.append(dict(file="latest.json", error=str(exc)))
    for sidecar in sorted(
        directory.glob("*.manifest.json"), key=lambda p: p.stat().st_mtime, reverse=True
    ):
        try:
            item = json.loads(sidecar.read_text("utf-8"))
            if item not in entries:
                entries.append(item)
        except Exception as exc:
            failures.append(dict(file=sidecar.name, error=str(exc)))
    for entry in entries:
        try:
            path = directory / entry["file"]
            if path.parent.resolve() != directory.resolve():
                raise ValueError("Unexpected checkpoint path")
            if digest(path) != entry["sha256"]:
                raise ValueError("SHA256 mismatch")
            state = torch.load(path, map_location="cpu", weights_only=False)
            assert state["schema"] == 1 and state["progress"]["accumulation_microsteps"] == 0
            assert_finite_tree(state["model"], "model")
            assert_finite_tree(state["optimizer"], "optimizer")
            return state, dict(file=str(path), fallback_failures=failures)
        except Exception as exc:
            failures.append(dict(file=entry["file"], error=str(exc)))
    raise RuntimeError("No valid recovery checkpoint: " + repr(failures))


class RecoveryTrainer:
    def __init__(self, fixture=True):
        seed_all(PROTOCOL["seed"])
        self.data = json.loads((OLD / "full_data.json").read_text("utf-8"))
        self.token_ids = torch.from_numpy(np.load(BASE / "title_ids.npy")).long()
        self.token_masks = torch.from_numpy(np.load(BASE / "title_masks.npy")).long()
        cats = torch.from_numpy(np.load(OLD / "news_category.npy")).long().cuda()
        cv = torch.from_numpy(np.load(OLD / "category_glove.npy")).cuda()
        self.model = FullMINER(cats, cv, checkpointing=True).cuda().train()
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=2e-5,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=0,
            foreach=False,
        )
        intended = {id(p) for p in self.model.parameters() if p.requires_grad}
        actual = [id(p) for g in self.optimizer.param_groups for p in g["params"]]
        assert intended == set(actual) and len(actual) == len(set(actual))
        self.schedule = StepSchedule()
        self.groups = [np.load(OLD / f"groups_epoch{i}.npy") for i in range(5)]
        fixture_indices = None
        if fixture:
            fixture_indices = [
                np.random.default_rng(1999 + i).choice(len(g), 335, replace=False)
                for i, g in enumerate(self.groups)
            ]
        self.stream = GroupStream(self.groups, fixture_indices)
        self.progress = dict(
            optimizer_step=0,
            accumulation_microsteps=0,
            best_validation_ndcg10=None,
            training_elapsed_seconds=0.0,
            fixture=fixture,
        )
        self.trace = []
        self.fingerprint = json.loads((ROOT / "input_fingerprints.json").read_text("utf-8"))
        assert all(
            digest(path) == value for path, value in self.fingerprint.items()
        ), "Training input changed since audit"
        self.source_hash = {p.name: digest(p) for p in Path(__file__).parent.glob("*.py")}
        self.source_hash["loaded_model_implementation"] = digest(
            sys.modules[FullMINER.__module__].__file__
        )
        import transformers

        self.environment = dict(
            torch=torch.__version__,
            numpy=np.__version__,
            transformers=transformers.__version__,
            cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(),
            tf32=False,
            dtype="BF16_BERT_FP32_head",
        )

    def update(self, interrupt_after_micro=None):
        """Accumulate normalized microbatch losses, validate gradients and apply Adam."""
        rows, indices = self.stream.next_batch()
        n = len(rows)
        self.optimizer.zero_grad(set_to_none=True)
        self.schedule.apply(self.optimizer)
        self.model.train()
        torch.cuda.synchronize()
        start = time.perf_counter()
        loss_total = 0.0
        for j in range(0, n, 32):
            small = rows[j : j + 32]
            histories = [self.data["events"]["train"][int(x[0])]["h"] for x in small]
            h = max(1, max(map(len, histories)))
            hi = torch.tensor([x + [0] * (h - len(x)) for x in histories], device="cuda")
            ci = torch.tensor(small[:, 1:].astype(np.int64), device="cuda")
            score, reg = self.model(hi, ci, self.token_ids, self.token_masks)
            loss = (
                F.cross_entropy(
                    score, torch.zeros(len(small), device="cuda", dtype=torch.long), reduction="sum"
                )
                + 0.8 * reg.sum()
            ) / n
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss before backward")
            loss.backward()
            self.progress["accumulation_microsteps"] += 1
            loss_total += float(loss.detach())
            if (
                interrupt_after_micro is not None
                and self.progress["accumulation_microsteps"] == interrupt_after_micro
            ):
                raise KeyboardInterrupt(
                    "Controlled interruption inside accumulation: replay from last safe checkpoint"
                )
        grad = {}
        for name, p in self.model.named_parameters():
            if p.grad is None or not bool(torch.isfinite(p.grad).all()):
                raise ValueError("Missing/nonfinite gradient " + name)
            grad[name] = float(p.grad.norm())
            if not math.isfinite(grad[name]):
                raise ValueError("Nonfinite gradient norm " + name)
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.schedule.completed += 1
        self.stream.commit(n)
        self.progress["optimizer_step"] += 1
        self.progress["accumulation_microsteps"] = 0
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        self.progress["training_elapsed_seconds"] += seconds
        record = dict(
            step=self.progress["optimizer_step"],
            epoch=self.stream.epoch,
            cursor=self.stream.cursor,
            group_count=n,
            group_indices=indices.tolist(),
            lr=self.optimizer.param_groups[0]["lr"],
            loss=loss_total,
            gradient_norms=grad,
            seconds=seconds,
            resources=resources(),
        )
        self.trace.append(record)
        print(
            "SHORT_CHECK_UPDATE",
            record["step"],
            "epoch",
            record["epoch"],
            "groups",
            n,
            "lr",
            record["lr"],
            "seconds",
            round(seconds, 3),
            flush=True,
        )
        return record

    def predictions(self):
        ev = self.data["events"]["validation"][:3]
        out = []
        self.model.eval()
        with torch.inference_mode():
            for e in ev:
                hi = torch.tensor([e["h"] or [0]], device="cuda")
                ss = []
                for j in range(0, len(e["c"]), 8):
                    ci = torch.tensor([e["c"][j : j + 8]], device="cuda")
                    s, _ = self.model(hi, ci, self.token_ids, self.token_masks)
                    ss.extend(s[0].tolist())
                out.append(ss)
        self.model.train()
        return out

    def save(self, directory, label):
        """Save model, optimizer, sampler, schedule and RNG at a complete update."""
        if self.progress["accumulation_microsteps"] or any(
            p.grad is not None for p in self.model.parameters()
        ):
            raise RuntimeError("Checkpoint refused away from a safe optimizer boundary")
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        state = dict(
            schema=1,
            protocol=PROTOCOL,
            model=self.model.state_dict(),
            optimizer=self.optimizer.state_dict(),
            schedule=self.schedule.state_dict(),
            progress=self.progress.copy(),
            stream=self.stream.state_dict(),
            rng=capture_rng(),
            trace=self.trace.copy(),
            input_fingerprints=self.fingerprint,
            source_hash=self.source_hash,
            environment=self.environment,
            parameter_order=[n for n, p in self.model.named_parameters()],
        )
        assert_finite_tree(state["model"], "model")
        assert_finite_tree(state["optimizer"], "optimizer")
        name = f'{label}_step{self.progress["optimizer_step"]:04d}_{uuid.uuid4().hex[:8]}.pt'
        tmp = directory / (name + ".partial")
        final = directory / name
        start = time.perf_counter()
        with tmp.open("wb") as f:
            torch.save(state, f)
            f.flush()
            os.fsync(f.fileno())
        sha = digest(tmp)
        check = torch.load(tmp, map_location="cpu", weights_only=False)
        assert check["progress"] == state["progress"] and check["schedule"] == state["schedule"]
        assert_finite_tree(check["model"], "model")
        assert_finite_tree(check["optimizer"], "optimizer")
        del check
        os.replace(tmp, final)
        entry = dict(
            file=name, sha256=sha, bytes=final.stat().st_size, step=self.progress["optimizer_step"]
        )
        atomic_json(directory / (name + ".manifest.json"), entry)
        previous = (
            json.loads((directory / "latest.json").read_text("utf-8"))["generations"]
            if (directory / "latest.json").exists()
            else []
        )
        # Never delete the previous valid generation, even after a successful publish.
        atomic_json(directory / "latest.json", dict(generations=[entry] + previous))
        print(
            "VERIFIED_CHECKPOINT",
            name,
            "seconds",
            round(time.perf_counter() - start, 3),
            flush=True,
        )
        record = dict(**entry, seconds=time.perf_counter() - start, resources=resources())
        with (ROOT / "checkpoint_io.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
            f.flush()
            os.fsync(f.fileno())
        return record

    def restore(self, directory):
        """Restore a validated complete state with matching protocol and fingerprints."""
        state, record = load_validated(directory)
        assert state["protocol"] == PROTOCOL and state["input_fingerprints"] == self.fingerprint
        assert state["source_hash"] == self.source_hash
        assert state["environment"] == self.environment, "Software or GPU environment changed"
        assert state["parameter_order"] == [n for n, p in self.model.named_parameters()]
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.schedule.load_state_dict(state["schedule"])
        self.stream.load_state_dict(state["stream"])
        self.progress = state["progress"]
        self.trace = state["trace"]
        self.optimizer.zero_grad(set_to_none=True)
        # Restore only after model construction/loading, which may consume random numbers.
        restore_rng(state["rng"])
        assert self.schedule.completed == self.progress["optimizer_step"]
        self.model.train()
        return record

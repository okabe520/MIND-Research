"""Category-pooling model updates with device-resident tokens and gradient accumulation."""

import os
import sys
import time
import math
from pathlib import Path
import types

if not (Path(__file__).parent / "recovery.py").exists():
    sys.path.insert(0, str(Path(__file__).parents[1] / "fullbert_stage1"))
import recovery as r

torch, np, F = r.torch, r.np, r.F


def device_token_forward(model, hi, ci, token_ids, token_mask, amp=True):
    """Encode news occurrences from device-resident token arrays.

    hi/ci are [B, H] / [B, C]; PAD ID 0 is excluded from BERT.
    CLS vectors return to FP32 before the scoring head."""
    b, hlen = hi.shape
    all_ids = torch.cat([hi, ci], 1)
    flat = all_ids.flatten()
    valid = flat != 0
    ids = flat[valid]
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        enc = model.bert(
            input_ids=model._token_gpu[ids], attention_mask=model._mask_gpu[ids]
        ).last_hidden_state[:, 0]
    emb = (
        enc.float()
        .new_zeros((flat.numel(), 768))
        .index_copy(0, valid.nonzero().flatten(), enc.float())
    )
    emb = emb.reshape(b, all_ids.shape[1], 768)
    return model.head(emb[:, :hlen], emb[:, hlen:], model.nc[hi], model.nc[ci], hi != 0)


class Trainer(r.RecoveryTrainer):
    def __init__(self, variant="optimized", fixture=False):
        super().__init__(fixture=fixture)
        self.variant = variant
        self.source_hash["engineering_engine"] = r.digest(__file__)
        if variant == "optimized":
            self.model.register_buffer("_token_gpu", self.token_ids.cuda(), persistent=False)
            self.model.register_buffer("_mask_gpu", self.token_masks.cuda(), persistent=False)
            self.model.forward = types.MethodType(device_token_forward, self.model)
        elif variant != "baseline":
            raise ValueError(variant)

    def update(self, interrupt_after_micro=None, profile=False):
        """Accumulate microbatch gradients and commit one optimizer update.

        A group has one positive and four same-exposure negatives. Losses
        are summed and divided by the actual group count, including the
        short final batch; gradients are checked before Adam is applied."""
        if self.variant == "baseline":
            a = time.perf_counter()
            rec = super().update(interrupt_after_micro)
            rec["wall_update_seconds"] = time.perf_counter() - a
            return rec
        rows, indices = self.stream.next_batch()
        n = len(rows)
        start = time.perf_counter()
        self.optimizer.zero_grad(set_to_none=True)
        self.schedule.apply(self.optimizer)
        self.model.train()
        total = torch.zeros((), device="cuda")
        prep = 0.0
        events = []

        def mark():
            e = torch.cuda.Event(enable_timing=True)
            e.record()
            return e

        # Normalize by the actual update size, not by the number of microbatches.
        for j in range(0, n, 32):
            a = time.perf_counter()
            small = rows[j : j + 32]
            hs = [self.data["events"]["train"][int(x[0])]["h"] for x in small]
            H = max(1, max(map(len, hs)))
            hi = torch.tensor([h + [0] * (H - len(h)) for h in hs], device="cuda")
            ci = torch.tensor(small[:, 1:].astype(np.int64), device="cuda")
            prep += time.perf_counter() - a
            before = mark() if profile else None
            scores, reg = self.model(hi, ci, self.token_ids, self.token_masks)
            loss = (
                F.cross_entropy(
                    scores,
                    torch.zeros(len(small), device="cuda", dtype=torch.long),
                    reduction="sum",
                )
            ) / n
            middle = mark() if profile else None
            if not bool(torch.isfinite(loss)):
                raise ValueError("Nonfinite CE before backward")
            loss.backward()
            total = total + loss.detach()
            self.progress["accumulation_microsteps"] += 1
            if profile:
                events.append((before, middle, mark()))
            if interrupt_after_micro == self.progress["accumulation_microsteps"]:
                raise KeyboardInterrupt("Controlled microbatch interruption")
        named = list(self.model.named_parameters())
        if any(p.grad is None for _, p in named):
            raise ValueError("Missing intended parameter gradient")
        check_start = mark() if profile else None
        norms = torch.stack([p.grad.norm() for _, p in named])
        finite = torch.stack([torch.isfinite(p.grad).all() for _, p in named])
        pack = torch.cat([total[None], norms, finite.float()]).detach().cpu().numpy()
        loss_float = float(pack[0])
        nn = pack[1 : 1 + len(named)]
        flags = pack[1 + len(named) :]
        if not np.isfinite(pack).all() or not (flags == 1).all():
            raise ValueError("Nonfinite loss or gradients; optimizer not updated")
        check_end = mark() if profile else None
        # One Adam update follows all accumulated microbatch gradients.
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
            loss=loss_float,
            gradient_norms={name: float(v) for (name, _), v in zip(named, nn)},
            global_gradient_norm=float(np.linalg.norm(nn.astype(float))),
            seconds=seconds,
            wall_update_seconds=seconds,
            data_prepare_CPU_seconds=prep,
            resources=r.resources(),
        )
        if profile:
            record.update(
                forward_GPU_seconds=sum(a.elapsed_time(b) for a, b, c in events) / 1000,
                backward_GPU_seconds=sum(b.elapsed_time(c) for a, b, c in events) / 1000,
                gradient_check_GPU_seconds=check_start.elapsed_time(check_end) / 1000,
            )
        self.trace.append(record)
        return record

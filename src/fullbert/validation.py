"""Full-impression internal validation with fixed BERT features and preserved RNG state."""

import os
import time
from pathlib import Path
import recovery as r
from miner import official_metrics

torch, np, F = r.torch, r.np, r.F


def evaluate(t, path, check_stop=lambda: None, heartbeat=lambda: None):
    """Encode news in evaluation mode and score full validation exposures.

    RNG and training mode are restored after evaluation. Candidate-category
    pooling is reused across candidates without changing their order."""
    state = r.capture_rng()
    was_training = t.model.training
    t.model.eval()
    start = time.perf_counter()
    try:
        with torch.inference_mode():
            vv = torch.zeros((len(t.token_ids), 768), device="cuda")
            for i in range(1, len(vv), 128):
                check_stop()
                heartbeat()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    x = t.model.bert(
                        input_ids=t.token_ids[i : i + 128].cuda(),
                        attention_mask=t.token_masks[i : i + 128].cuda(),
                    ).last_hidden_state[:, 0]
                vv[i : i + 128] = x.float()
            head = t.model.head
            z = torch.tanh(head.wh(vv))
            q = F.gelu(head.we(vv))
            ev = t.data["events"]["validation"]
            pred = [None] * len(ev)
            metrics = [None] * len(ev)
            order = sorted(range(len(ev)), key=lambda j: len(ev[j]["c"]))
            for offset in range(0, len(order), 16):
                check_stop()
                heartbeat()
                ix = order[offset : offset + 16]
                ee = [ev[j] for j in ix]
                H = max(1, max(len(e["h"]) for e in ee))
                C = max(len(e["c"]) for e in ee)
                hi = torch.tensor([e["h"] + [0] * (H - len(e["h"])) for e in ee], device="cuda")
                ci = torch.tensor([e["c"] + [0] * (C - len(e["c"])) for e in ee], device="cuda")
                valid = hi != 0
                valid[~valid.any(-1), 0] = True
                base = head.codes @ z[hi].transpose(-1, -2)
                bias = head.similarity[:, t.model.nc[hi]].permute(1, 0, 2)
                a = (
                    (base[:, None] + head.lam * bias[:, :, None])
                    .masked_fill(~valid[:, None, None], -torch.inf)
                    .softmax(-1)
                )
                ecat = torch.einsum("bgkh,bhd->bgkd", a, vv[hi])
                parts = []
                for j in range(0, C, 32):
                    ids = ci[:, j : j + 32]
                    e = ecat[torch.arange(len(ix), device="cuda")[:, None], t.model.nc[ids]]
                    parts.append(
                        (
                            (e * vv[ids][:, :, None]).sum(-1)
                            * (e * q[ids][:, :, None]).sum(-1).softmax(-1)
                        ).sum(-1)
                    )
                out = torch.cat(parts, -1).cpu().numpy()
                for row, event, index in zip(out, ee, ix):
                    scores = row[: len(event["c"])].copy()
                    pred[index] = scores
                    metrics[index] = official_metrics(event["labels"], scores)
            path = Path(path)
            tmp = path.with_suffix(".partial")
            with tmp.open("wb") as f:
                np.savez_compressed(
                    f,
                    metrics=np.asarray(metrics),
                    scores=np.concatenate(pred),
                    offsets=np.cumsum([0] + [len(s) for s in pred]),
                )
            os.replace(tmp, path)
        return dict(
            metrics=np.mean(metrics, axis=0).tolist(),
            metrics_order=["AUC", "MRR", "nDCG5", "nDCG10"],
            seconds=time.perf_counter() - start,
            impressions=len(ev),
            complete_candidates=True,
            official_dev_used=False,
        )
    finally:
        t.model.train(was_training)
        r.restore_rng(state)

"""Internal validation for the independently trained category-pooling model."""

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
                out = cached_scores(t.model, vv, hi, ci).cpu().numpy()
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


def cached_scores(model, vv, hi, ci):
    # One pooled history vector per candidate category, algebraically identical to head.
    head = model.head
    valid = hi != 0
    safe = valid.clone()
    safe[~safe.any(-1), 0] = True
    bias = head.similarity[:, model.nc[hi]].permute(1, 0, 2)
    a = (head.lam * bias).masked_fill(~safe[:, None, :], -torch.inf).softmax(-1) * valid[:, None, :]
    ecat = torch.einsum("bgh,bhd->bgd", a, vv[hi])
    pooled = ecat[torch.arange(len(hi), device=hi.device)[:, None], model.nc[ci]]
    return (pooled * vv[ci]).sum(-1)

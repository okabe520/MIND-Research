"""Measure interest geometry from initialization through each saved epoch."""

from signal_common import *
from project_paths import resolve as _project_path
from signal_mechanisms import describe, context_summary


def main():
    p = read(O / "protocol.json")
    if len(p.get("checkpoints", [])) != 6:
        raise SystemExit("Optional trajectories require a fresh signal protocol created with --with-trajectory; final-model analyses do not need those checkpoints.")
    data = read(D / "full_data.json")
    events = data["events"]["validation"]
    cats = np.load(D / "news_category.npy")
    m = load_torch()
    torch, F = m.torch, m.F
    ti = torch.from_numpy(np.load(_project_path("assets/fullbert_inputs/title_ids.npy"))).long()
    tm = torch.from_numpy(np.load(_project_path("assets/fullbert_inputs/title_masks.npy"))).long()
    news = p["trajectory_news_ids"]
    rows, contexts = [], []
    for item in p["checkpoints"]:
        side = read(item["manifest"])
        cp = Path(item["manifest"]).parent / side["file"]
        assert sha(cp) == side["sha256"]
        model = m.FullMINER(torch.from_numpy(cats).long(), torch.from_numpy(np.load(D / "category_glove.npy")), checkpointing=False)
        state = torch.load(cp, map_location="cpu", weights_only=False, mmap=True)
        model.load_state_dict(state["model"], strict=True)
        del state
        model = model.cuda().eval()
        V = torch.zeros((len(ti), 768), device="cuda")
        with torch.inference_mode():
            for start in range(0, len(news), 128):
                ids = torch.tensor(news[start:start+128], dtype=torch.long)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = model.bert(input_ids=ti[ids].cuda(), attention_mask=tm[ids].cuda()).last_hidden_state[:, 0]
                V[ids.cuda()] = out.float()
            head = model.head
            Z, Q = torch.tanh(head.wh(V)), F.gelu(head.we(V))
            contexts.append(context_summary(head, torch, F))
            for i in p["trajectory_indices"]:
                e = events[i]
                j = p["candidate_positions"][str(i)]
                h = torch.tensor(e["h"], device="cuda", dtype=torch.long)
                c = e["c"][j]
                row = describe(head, V[h], Z[h], Q[c], V[c], torch.tensor(cats[e["h"]], device="cuda"), int(cats[c]), torch, F)
                row.update(epoch=item["epoch"], index=i, user=e["user"], candidate_position=j, D=len(set(cats[e["h"]])))
                rows.append(row)
        del model, V, Z, Q
        torch.cuda.empty_cache()
    save("trajectory_rows.json", rows)
    save("trajectory_context.json", contexts)


if __name__ == "__main__":
    main()

"""Check BF16 encoder batch-shape effects against saved Full-BERT title vectors."""

from project_paths import resolve as _project_path
from inference_bench_common import *


def main():
    assert not (O / "encoder_batch_probe.json").exists()
    p = read(O / "protocol.json")
    ev = read(D / "full_data.json")["events"]["validation"]
    work = workload([ev[i] for i in p["sample_indices"]])
    ids = work["ids"]
    tokens = torch.from_numpy(np.load(_project_path("assets/fullbert_inputs/title_ids.npy"))).long()
    masks = torch.from_numpy(
        np.load(_project_path("assets/fullbert_inputs/title_masks.npy"))
    ).long()
    s = torch.load(
        RUN / "checkpoints" / read(RUN / "best.json")["file"],
        map_location="cpu",
        weights_only=False,
        mmap=True,
    )
    model = m.FullMINER(
        torch.from_numpy(np.load(D / "news_category.npy")).long(),
        torch.from_numpy(np.load(D / "category_glove.npy")),
        checkpointing=False,
    )
    model.load_state_dict(s["model"])
    del s
    gc.collect()
    model.requires_grad_(False)
    encoder = model.bert.cuda().eval()
    source = np.load(AUDIT / "best_news_vectors.npy", mmap_mode="r")

    def encode(news, size):
        ix = torch.tensor(list(news) + [0] * (size - len(news)))
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            v = encoder(
                input_ids=tokens[ix].cuda(), attention_mask=masks[ix].cuda()
            ).last_hidden_state[:, 0]
        return v[: len(news)].float().cpu().numpy()

    n = len(ids)
    tail = n % 128
    terminal = (len(tokens) - 1) % 128
    boundary = (len(tokens) - 1) // 128 * 128
    tests = []
    for label, news, size in [
        ("first128", ids[:128], 128),
        ("last_subset_original_shape", ids[-tail:], tail),
        ("last_subset_padded128", ids[-tail:], 128),
    ]:
        v = encode(news, size)
        error = np.max(abs(v - source[news]), axis=1)
        tests.append(
            dict(
                label=label,
                news_count=len(news),
                batch_size=size,
                max_vector_error=float(error.max()),
                bad_news=[int(x) for x, e in zip(news, error) if e > 0.0001],
                errors=error.tolist(),
            )
        )
    # Probe the accepted final global-news batch separately if it is represented.
    news = ids[ids > boundary]
    if len(news):
        v = encode(news, terminal)
        error = np.max(abs(v - source[news]), axis=1)
        tests.append(
            dict(
                label="accepted_terminal_batch_shape",
                news_count=len(news),
                batch_size=terminal,
                max_vector_error=float(error.max()),
            )
        )
    save(
        "encoder_batch_probe.json",
        dict(
            unique_news=n,
            subset_terminal_size=tail,
            accepted_catalog_news=len(tokens) - 1,
            accepted_catalog_terminal_size=terminal,
            accepted_full_batch_boundary=boundary,
            tests=tests,
            no_training=True,
        ),
    )
    print("ENCODER_PROBE", [(x["label"], x["max_vector_error"]) for x in tests], flush=True)


if __name__ == "__main__":
    main()

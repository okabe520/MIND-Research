
"""Score the saved evaluation panel using a UniTRec checkpoint."""
import argparse
import json
import os
import sys
import time
from pathlib import Path
from itertools import islice

PROJECT=Path(__file__).resolve().parents[1]
NEURAL=PROJECT/"src/unitrec"
sys.path[:0]=[str(NEURAL/"author"),str(NEURAL),str(PROJECT/"src")]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel",choices=("small","large"),required=True)
    p.add_argument("--mind-dir",type=Path,required=True)
    p.add_argument("--bart-dir",type=Path,required=True)
    p.add_argument("--checkpoint",type=Path,default=PROJECT/"checkpoints/unitrec_epoch2.bin")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--limit",type=int)
    p.add_argument("--indices", type=Path, help="Sorted zero-based raw row indices for a registered Large panel.")
    p.add_argument("--resume", action="store_true", help="Resume from the last durable 256-row boundary.")
    a=p.parse_args()
    if a.indices is not None and a.panel != "large":
        p.error("--indices requires --panel large.")
    if a.resume and a.limit is not None:
        p.error("Use a separate output without --resume for a limited smoke check.")
    from cep import configuration,check_archive,metadata,read_rows,sha256
    import numpy as np
    import torch
    from tokenizers import Tokenizer
    from large_inputs import example_tokens,stop_lookup,encode_target,history_inputs
    from optimized_compute import build_model,UniTRecCompute
    a.output.parent.mkdir(parents=True,exist_ok=True)
    os.environ["UNITREC_WORK_DIR"]=str(a.output.parent.resolve())
    os.environ["UNITREC_RAW_EXTRACTED"]=str(a.mind_dir.resolve())
    from evaluate_run import score_exposure
    cfg=configuration()
    train=a.mind_dir/"MINDsmall_train.zip"
    exam=a.mind_dir/("MINDsmall_dev.zip" if a.panel=="small" else "MINDlarge_dev.zip")
    for f in (train,exam):check_archive(f,cfg)
    if a.indices is not None or a.checkpoint == PROJECT/"checkpoints/unitrec_epoch2.bin":
        if sha256(a.checkpoint)!=cfg["checkpoint_sha256"]:
            p.error("Provide the exact released Epoch 2 checkpoint. Fetch it using Git LFS.")
    subset = None
    indices = a.indices or PROJECT/"data/independent_indices.npz"
    if a.panel == "large":
        with np.load(indices, allow_pickle=False) as archive:
            row_indices = archive["indices"]
            if len(row_indices) == 0 or row_indices[0] < 0 or np.any(np.diff(row_indices) <= 0):
                p.error("Panel indices must be nonnegative, unique and sorted.")
            subset = set(row_indices)
    rows = list(islice(read_rows(exam, subset), a.limit))
    if subset is not None and a.limit is None and len(rows) != len(subset):
        p.error("Panel indices exceed the archive.")
    cursor = a.output.with_suffix(".cursor.json")
    temp = a.output.with_suffix(".partial")
    state = dict(completed=0, size=0, seconds=0, peak_allocated_bytes=0)
    identity = dict(panel=a.panel, indices_sha256=sha256(indices) if subset is not None else None,
                    checkpoint_sha256=sha256(a.checkpoint), device=a.device)
    if a.resume and cursor.exists():
        state = json.loads(cursor.read_text(encoding="utf8"))
        if state["identity"] != identity or not 0 <= state["completed"] <= len(rows):
            p.error("Resume cursor does not match the current prediction inputs.")
        if a.output.exists() and state["completed"] == len(rows) and a.output.stat().st_size == state["size"]:
            print(f"All {len(rows)} predictions are already complete.", flush=True)
            return
    if a.output.exists():
        p.error("Output already exists. Use a new output path.")
    if state["completed"] and (not temp.is_file() or temp.stat().st_size < state["size"]):
        p.error("The partial prediction file is shorter than the durable cursor.")
    print(f"Preparing {len(rows)} predictions, resuming from {state['completed']}.", flush=True)
    info=metadata(train,exam)
    tokenizer_path=a.bart_dir/"tokenizer.json"
    if sha256(tokenizer_path)!=cfg["tokenizer_sha256"]:
        p.error("BART tokenizer differs from the recorded tokenizer.")
    tok=Tokenizer.from_file(str(tokenizer_path))
    stops=stop_lookup(tok)
    needed={k for _,_,_,h,c in rows for k in (*h,*(i for i,_ in c))}
    tokens={k:example_tokens(info[k][1],tok) for k in needed}
    candidates={k for _,_,_,_,c in rows for k,_ in c}
    encoded={k:encode_target(tokens[k],tok,stops) for k in candidates}
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    m=build_model(a.bart_dir,initialize=False,device=a.device)
    m.load_state_dict(torch.load(a.checkpoint,weights_only=True,map_location="cpu"),strict=True)
    m.eval()
    compute=UniTRecCompute(m)
    started = time.perf_counter()
    if a.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with temp.open("r+b" if state["completed"] else "w+b") as out, torch.inference_mode():
        out.seek(state["size"])
        out.truncate()
        for i in range(state["completed"], len(rows)):
            key, user, _, history, pairs = rows[i]
            ids, labels = zip(*pairs)
            hs = history_inputs(history, tokens)
            cs = [np.stack(x) for x in zip(*(encoded[k] for k in ids))]
            ppl, dis, _, ranks = score_exposure(compute, (*hs, *cs), chunk=64)
            record = dict(impression_id=key, user_id=user, candidates=ids, labels=list(map(int, labels)),
                          ppl=ppl, discriminative=dis, ranks=ranks)
            out.write((json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n").encode("utf8"))
            done = i + 1
            if a.resume and (done % 256 == 0 or done == len(rows)):
                out.flush()
                os.fsync(out.fileno())
                peak = torch.cuda.max_memory_allocated() if a.device == "cuda" else 0
                saved = state | dict(completed=done, size=out.tell(), identity=identity,
                    peak_allocated_bytes=max(state["peak_allocated_bytes"], peak),
                    seconds=state["seconds"] + time.perf_counter() - started)
                pending = cursor.with_suffix(".tmp")
                pending.write_text(json.dumps(saved) + "\n", encoding="utf8")
                pending.replace(cursor)
            if done % 1024 == 0:
                print(f"{done}/{len(rows)}", flush=True)
    temp.replace(a.output)
    print(f"Wrote {len(rows)} UniTRec predictions to {a.output}")

if __name__=="__main__":
    main()


"""Score the saved evaluation panel using a UniTRec checkpoint."""
import argparse
import json
import os
import sys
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
    a=p.parse_args()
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
    if a.checkpoint==PROJECT/"checkpoints/unitrec_epoch2.bin":
        if sha256(a.checkpoint)!=cfg["checkpoint_sha256"]:
            p.error("Fetch the released checkpoint using Git LFS.")
    subset=None
    if a.panel=="large":
        with np.load(PROJECT/"data/independent_indices.npz",allow_pickle=False) as f:
            subset=set(f["indices"])
    rows=list(islice(read_rows(exam,subset),a.limit))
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
    temp=a.output.with_suffix(".partial")
    with temp.open("w",encoding="utf8") as out,torch.inference_mode():
        for i,(key,user,_,history,pairs) in enumerate(rows,1):
            ids,labels=zip(*pairs)
            hs=history_inputs(history,tokens)
            cs=[np.stack(x) for x in zip(*(encoded[k] for k in ids))]
            ppl,dis,_,ranks=score_exposure(compute,(*hs,*cs),chunk=64)
            out.write(json.dumps(dict(impression_id=key,user_id=user,candidates=ids,labels=list(map(int,labels)),
                                      ppl=ppl,discriminative=dis,ranks=ranks),separators=(",",":"))+"\n")
            if i%1024==0:print(f"{i}/{len(rows)}",flush=True)
    temp.replace(a.output)
    print(f"Wrote {len(rows)} UniTRec predictions to {a.output}")

if __name__=="__main__":
    main()

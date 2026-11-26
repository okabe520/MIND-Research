import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from protocol import read_view, write_view

MODEL="google-bert/bert-base-uncased"
REVISION="86b5e0934494bd15c9632b12f734a8a67f723594"


def main():
    parser=argparse.ArgumentParser(description="Encode MIND-small titles with the pinned frozen BERT.")
    parser.add_argument("--assets",type=Path,required=True)
    args=parser.parse_args()
    assets=args.assets.resolve()
    cache=assets/"bert_cls.npy"
    if cache.exists():
        raise FileExistsError(cache)
    data=read_view(write_view(assets,"internal"))
    kwargs=dict(revision=REVISION,cache_dir=assets/"huggingface")
    tokenizer=AutoTokenizer.from_pretrained(MODEL,**kwargs)
    model=AutoModel.from_pretrained(MODEL,**kwargs).cuda().eval()
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    titles=sorted(data["ids"])
    vectors=np.zeros((len(titles)+1,768),dtype=np.float32)
    with torch.inference_mode():
        for start in range(0,len(titles),128):
            names=titles[start:start+128]
            tokens=tokenizer([data["news"][name][0] for name in names],max_length=20,
                             truncation=True,padding=True,return_tensors="pt").to("cuda")
            vectors[start+1:start+1+len(names)]=model(**tokens).last_hidden_state[:,0,:].cpu().numpy()
    np.save(cache,vectors,allow_pickle=False)
    (assets/"encoding.json").write_text(json.dumps(dict(repo=MODEL,revision=REVISION,dim=768,frozen=True,
                                                       max_tokens_including_specials=20),indent=2)+"\n",encoding="utf8")

if __name__=="__main__":
    main()

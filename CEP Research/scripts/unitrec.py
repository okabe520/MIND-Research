"""Prepare and run the pinned UniTRec Small reproduction from configurable paths."""
import argparse
import importlib
import os
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

PROJECT = Path(__file__).resolve().parents[1]
SOURCE = PROJECT / "src/unitrec"

def unpack(source, work):
    for filename, folder in (("MINDsmall_train.zip","train"),("MINDsmall_dev.zip","valid")):
        target=work/"raw_extract"/folder
        target.mkdir(parents=True,exist_ok=True)
        with ZipFile(source/filename) as archive:
            for name in ("news.tsv","behaviors.tsv"):
                (target/name).write_bytes(archive.read(name))

def author_prepare(work):
    source=work/"raw_extract"
    root=work/"textRec_datasets/newsRec/MIND-small"
    for split in ("train","dev","test"):
        (root/split).mkdir(parents=True,exist_ok=True)
        folder=source/("valid" if split=="test" else "train")
        (root/split/"news.tsv").write_bytes((folder/"news.tsv").read_bytes())
    (root/"test/behaviors.tsv").write_bytes((source/"valid/behaviors.tsv").read_bytes())
    with (source/"train/behaviors.tsv").open(encoding="utf-8") as raw, \
          (root/"train/behaviors.tsv").open("w",encoding="utf-8",newline="\n") as train, \
          (root/"dev/behaviors.tsv").open("w",encoding="utf-8",newline="\n") as valid:
        trained=held=0
        for position,line in enumerate(raw):
            _,body=line.split("\t",1)
            if position%100<=95 or held>=2500:
                trained+=1
                train.write(f"{trained}\t{body}")
            else:
                held+=1
                valid.write(f"{held}\t{body}")
    assert (trained,held)==(154465,2500)
    sys.path.insert(0,str(SOURCE/"author"))
    os.chdir(work/"textRec_datasets")
    import nltk
    nltk.data.path.insert(0,os.environ["NLTK_DATA"])
    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        if not nltk.download("stopwords",download_dir=os.environ["NLTK_DATA"],quiet=True):
            raise RuntimeError("Install the NLTK stopwords corpus in NLTK_DATA, then retry.")
    tokenize=importlib.import_module("textRec_datasets.newsrec_tokenize")
    tokenize.dataset_roots=[str(root)]
    tokenize.tokenize_MIND_news()
    tokenize.preprocess_MIND_history_tokens(1024)
    tokenize.preprocess_MIND_news_tokens(64)
    tokenize.MIND_indexing()
    subprocess.run([sys.executable,"-B",str(SOURCE/"prepare_and_audit.py")],check=True,cwd=work)

def inference(args):
    if not args.checkpoint:
        raise SystemExit("Pass --checkpoint with a trusted UniTRec pytorch_model.bin.")
    sys.path[:0]=[str(SOURCE/"author"),str(SOURCE)]
    from run_unitrec import DATASET_ARGS, NewsRecValDataset
    from optimized_compute import build_model, UniTRecCompute
    from evaluate_run import evaluate
    import torch
    model=build_model(args.bart_dir,initialize=False,device=args.device)
    model.load_state_dict(torch.load(args.checkpoint,weights_only=True,map_location="cpu"),strict=True)
    model.eval()
    compute=UniTRecCompute(model)
    result=evaluate(compute,NewsRecValDataset(DATASET_ARGS,"test"),"test",args.output,
                    "uniTRec_official_dev",lambda *_:None,limit=args.limit,expect_full=args.limit is None)
    print(result)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("prepare","train","predict"))
    p.add_argument("--work-dir",type=Path,required=True)
    p.add_argument("--mind-dir",type=Path)
    p.add_argument("--bart-dir",type=Path,required=True)
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--limit",type=int)
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    a=p.parse_args()
    for name in ("work_dir","mind_dir","bart_dir","checkpoint","output"):
        v=getattr(a,name)
        if v is not None:setattr(a,name,v.resolve())
    a.work_dir.mkdir(parents=True,exist_ok=True)
    os.environ.update(UNITREC_WORK_DIR=str(a.work_dir),UNITREC_BART_DIR=str(a.bart_dir),
                      UNITREC_RAW_EXTRACTED=str(a.work_dir/"raw_extract"))
    os.environ.setdefault("NLTK_DATA",str(a.work_dir/"nltk"))
    os.environ.setdefault("HF_HOME",str(a.work_dir/"huggingface"))
    os.environ["PYTHONDONTWRITEBYTECODE"]="1"
    if a.action=="prepare":
        if not a.mind_dir:p.error("prepare requires --mind-dir")
        unpack(a.mind_dir,a.work_dir)
        author_prepare(a.work_dir)
    elif a.action=="predict":
        if not a.output:p.error("predict requires --output")
        inference(a)
    else:
        stages=["formal"] if (a.work_dir/"preflight.json").exists() else ["probe-before","probe-resume","formal"]
        for stage in stages:
            subprocess.run([sys.executable,"-B",str(SOURCE/"run_unitrec.py"),stage],check=True,cwd=a.work_dir)

if __name__=="__main__":
    main()

"""Formal single-GPU replay of the pinned author UniTRec NewsRec procedure."""
import argparse
from contextlib import nullcontext
import datetime as dt
import gc
import json
import math
import os
import pickle
from pathlib import Path
import random
import shutil
from statistics import median
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import psutil
import torch
from torch.nn import functional as F
from torch.utils.data import DistributedSampler, default_collate

SOURCE_ROOT=Path(__file__).resolve().parent
ROOT=Path(os.environ["UNITREC_WORK_DIR"]).resolve()
sys.path.insert(0,str(SOURCE_ROOT/"author"))
os.chdir(ROOT)
from textRec_datasets.newsrec_dataset import NewsRecTrainDataset, NewsRecValDataset
from transformers import get_scheduler
from utils.misc import AvgMetric
from optimized_compute import UniTRecCompute, build_model
from evaluate_run import evaluate, score_exposure, clustered_intervals, METRICS
from prepare_and_audit import json_file

PARAMS=dict(task="newsRec/MIND-small",encoder_seq_len=1024,decoder_seq_len=64,
            init_temperature=1,max_temperature=100,epoch=2,batch_size_per_rank=64,logical_batch=128,
            lr=4e-5,weight_decay=0,gradient_clip_norm=1,lr_warm_up_ratio=.05,
            fp16=True,gradient_checkpoint=True,negative_sample_num=4,ppl_loss=True,dis_loss=True,
            encoder_local_attention_layers=3,average_ranking="normalized",seed=0)
DATASET_ARGS=SimpleNamespace(**PARAMS)
SOURCE="e7ea2adfbaba8c2d27aac492e87d205000aba7b1"
PROCESS=psutil.Process()
CONFIG=dict(author=PARAMS,author_commit=SOURCE,updates_per_epoch=1817,total_logical_updates=3634,
            warmup_updates=181,optimizer="AdamW",betas=[.9,.98],epsilon=1e-7,initial_loss_scale=65536,
            scheduler="cosine",warmup="linear",training_dtype="FP16 autocast with original GradScaler defaults",
            evaluation_dtype="FP32, as in author inference()",microbatch=8,candidate_inference_chunk=64,
            two_rank_sampler_replayed_on_one_gpu=True,checkpoint_interval_updates=120,
            optimizer_fused=True,threads=4,bootstrap_draws=2000)
CHECKPOINT_KEYS = ("temperature", "fc.weight", "encoder.layers.0.self_attn.q_proj.weight",
                   "decoder.layers.0.encoder_attn.k_proj.weight", "encoder.local_embed_positions.weight")
BOOT=perf_counter()


def emit(*parts):
    print(dt.datetime.now().isoformat(timespec="seconds"),*parts,flush=True)


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def save_torch(path,payload):
    temporary=path.with_suffix(".tmp")
    with temporary.open("wb") as out:
        torch.save(payload,out)
        out.flush()
        os.fsync(out.fileno())
    os.replace(temporary,path)


def append_event(path,value):
    with path.open("a",encoding="utf8") as out:
        out.write(json.dumps(value,allow_nan=False,separators=(",",":"))+"\n")


def system_snapshot():
    memory=psutil.virtual_memory()
    usage=PROCESS.memory_info()
    return dict(ram_available=memory.available, ram_total=memory.total, process_rss=usage.rss,
                process_peak_rss=getattr(usage,"peak_wset",usage.rss), disk_free=shutil.disk_usage(ROOT).free,
                gpu_free=torch.cuda.mem_get_info()[0],gpu_total=torch.cuda.mem_get_info()[1])


def seed_everything():
    torch.set_num_threads(CONFIG["threads"])
    torch.manual_seed(PARAMS["seed"])
    torch.cuda.manual_seed(PARAMS["seed"])
    random.seed(PARAMS["seed"])
    np.random.seed(PARAMS["seed"])
    torch.backends.cuda.matmul.allow_tf32=False


class Run:
    def __init__(self,home,load_initial=True):
        self.home=home
        home.mkdir(exist_ok=True)
        self.checkpoints=home/"checkpoints"
        self.checkpoints.mkdir(exist_ok=True)
        seed_everything()
        self.model=build_model(Path(os.environ["UNITREC_BART_DIR"]),initialize=load_initial)
        self.compute=UniTRecCompute(self.model)
        self.train=NewsRecTrainDataset(DATASET_ARGS)
        self.train.negative_sampling(1)
        self.steps_per_epoch=math.ceil(math.ceil(len(self.train)/2)/64)
        self.total_steps=self.steps_per_epoch*PARAMS["epoch"]
        assert len(self.train)==232567 and self.total_steps==3634
        exclusions=("bias","layer_norm.weight","layernorm_embedding.weight","fc.weight","temperature")
        groups=[]
        for decay in (True,False):
            groups.append({"params":[parameter for name,parameter in self.model.named_parameters()
                                     if parameter.requires_grad and
                                     (not any(nd in name.lower() for nd in exclusions))==decay],
                           "weight_decay":PARAMS["weight_decay"] if decay else 0.0})
        self.optimizer=torch.optim.AdamW(groups,lr=PARAMS["lr"],eps=1e-7,betas=(.9,.98),fused=True)
        self.scheduler=get_scheduler("cosine", optimizer=self.optimizer,
                                     num_warmup_steps=int(self.total_steps*.05),num_training_steps=self.total_steps)
        self.scaler=torch.amp.GradScaler("cuda")
        self.state=dict(step=0,optimizer_updates=0,amp_skipped=0,history=[],training_seconds=0.0,
                        checkpoint_seconds=0.0,peak_allocated=0,peak_reserved=0,peak_rss=0,microbatch=8)
        self.latest=self.checkpoints/"recovery_latest.pt"
        self.previous=self.checkpoints/"recovery_previous.pt"
        self.status("initializing")

    def status(self,phase,**extra):
        state={k:v for k,v in self.state.items() if k!="history"}
        report=dict(phase=phase,pid=os.getpid(),updated_at=dt.datetime.now().isoformat(timespec="seconds"),
                    **state,**extra)
        json_file(self.home/"status.json",report)

    def sampler(self,epoch):
        # The author launches two ranks, each with a default batch of 64.
        self.train.negative_sampling(epoch)
        slices=[]
        for rank in (0,1):
            sampler=DistributedSampler(self.train,num_replicas=2,rank=rank,shuffle=True,seed=0,drop_last=False)
            sampler.set_epoch(epoch)
            slices.append(list(sampler))
        batches=[(*slices[0][i:i+64],*slices[1][i:i+64]) for i in range(0,len(slices[0]),64)]
        assert len(batches)==self.steps_per_epoch and len(batches[-1])==120
        return batches

    def restore(self):
        for path in (self.latest,self.previous):
            if not path.exists():
                continue
            try:
                payload=torch.load(path,map_location="cpu",weights_only=False)
                assert payload["config"]==CONFIG and payload["data"]==read_json(ROOT/"data_audit.json")["splits"]
                self.model.load_state_dict(payload["model"],strict=True)
                self.optimizer.load_state_dict(payload["optimizer"])
                self.scheduler.load_state_dict(payload["scheduler"])
                self.scaler.load_state_dict(payload["scaler"])
                self.state=payload["state"]
                torch.set_rng_state(payload["rng"]["torch"])
                torch.cuda.set_rng_state(payload["rng"]["cuda"])
                np.random.set_state(payload["rng"]["numpy"])
                random.setstate(payload["rng"]["python"])
                emit("recovered logical step",self.state["step"],"optimizer updates",self.state["optimizer_updates"])
                return
            except (EOFError,OSError,RuntimeError,pickle.UnpicklingError) as error:
                emit("checkpoint read issue",path.name,type(error).__name__)
        raise RuntimeError("Recovery was requested, but neither checkpoint could be loaded.")

    def checkpoint(self,retain_previous=True):
        started=perf_counter()
        if retain_previous and self.latest.is_file():
            prior_temp=self.previous.with_suffix(".link")
            if prior_temp.exists():
                prior_temp.unlink()
            os.link(self.latest,prior_temp)
            os.replace(prior_temp,self.previous)
        save_torch(self.latest,dict(config=CONFIG,data=read_json(ROOT/"data_audit.json")["splits"],
            model=self.model.state_dict(),optimizer=self.optimizer.state_dict(),
            scheduler=self.scheduler.state_dict(),scaler=self.scaler.state_dict(),state=self.state,
            rng=dict(torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),numpy=np.random.get_state(),python=random.getstate())))
        duration=perf_counter()-started
        self.state["checkpoint_seconds"]+=duration
        append_event(self.home/"checkpoint_events.jsonl",dict(step=self.state["step"],seconds=duration))
        emit("recovery checkpoint",self.state["step"],f"{duration:.2f}s")
        return duration

    def train_step(self,indices):
        # Sort only within this update. The author's two losses average independently over exposures.
        assert self.state["step"]<self.total_steps
        self.model.train()
        started=perf_counter()
        batch=default_collate([self.train[i] for i in indices])
        order=batch[2].sum(-1).argsort()
        batch=tuple(v[order] for v in batch)
        while True:
            self.optimizer.zero_grad(set_to_none=True)
            micro=self.state["microbatch"]
            try:
                total_ppl=torch.zeros((),device="cuda")
                total_dis=torch.zeros((),device="cuda")
                for start in range(0,len(indices),micro):
                    part=tuple(item[start:start+micro] for item in batch)
                    factor=len(part[0])/len(indices)
                    with torch.autocast("cuda",dtype=torch.float16):
                        ppl,dis=self.compute.forward(part)
                        ppl_loss=-F.log_softmax(ppl,dim=1)[:,0].mean()*factor
                        dis_loss=-F.log_softmax(dis,dim=1)[:,0].mean()*factor
                    self.scaler.scale(ppl_loss+dis_loss).backward()
                    total_ppl+=ppl_loss.detach()
                    total_dis+=dis_loss.detach()
                break
            except torch.OutOfMemoryError:
                if micro<=2:
                    raise
                self.state["microbatch"]=micro//2
                emit("retrying same logical batch after OOM",self.state["step"]+1,"microbatch",micro//2)
            self.optimizer.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()
        self.scaler.unscale_(self.optimizer)
        norm=torch.nn.utils.clip_grad_norm_(self.model.parameters(),PARAMS["gradient_clip_norm"])
        l_ppl,l_dis,gradient=torch.stack([total_ppl,total_dis,norm]).tolist()
        if not math.isfinite(l_ppl+l_dis):
            raise FloatingPointError("Nonfinite forward loss")
        base_scale=self.scaler.get_scale()
        lr=self.optimizer.param_groups[0]["lr"]
        self.scaler.step(self.optimizer)
        self.scaler.update()
        skipped=self.scaler.get_scale()<base_scale
        self.scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        if not skipped and not math.isfinite(gradient):
            raise FloatingPointError("Nonfinite gradient escaped FP16 loss scaling")
        elapsed=perf_counter()-started
        self.state["step"]+=1
        self.state["optimizer_updates"]+=not skipped
        self.state["amp_skipped"]+=skipped
        self.state["training_seconds"]+=elapsed
        self.state["peak_allocated"]=max(self.state["peak_allocated"],torch.cuda.max_memory_allocated())
        self.state["peak_reserved"]=max(self.state["peak_reserved"],torch.cuda.max_memory_reserved())
        self.state["peak_rss"]=max(self.state["peak_rss"],system_snapshot()["process_peak_rss"])
        step=dict(step=self.state["step"],lr=lr,ppl_loss=l_ppl,dis_loss=l_dis,loss=l_ppl+l_dis,
                  gradient_norm=gradient if math.isfinite(gradient) else None,seconds=elapsed,
                  optimizer_step=not skipped,loss_scale=self.scaler.get_scale(),microbatch=micro)
        self.state["history"].append(step)
        if step["step"]<=4 or step["step"]%30==0 or skipped:
            emit("train",json.dumps(step,separators=(",",":")))
            self.status("training",last_update=step)
        return step

    def infer(self,split,label,limit=None):
        dataset=NewsRecValDataset(DATASET_ARGS,split)
        folder=self.home/"evaluation"/label
        def heartbeat(index,count,seconds):
            self.status("internal_validation" if split=="dev" else "external_evaluation",
                        evaluation_label=label,evaluated=index,evaluation_size=count,evaluation_seconds=seconds)
            emit("eval",label,f"{index}/{count}",f"{seconds:.1f}s")
        values=evaluate(self.compute,dataset,split,folder,label,heartbeat,limit=limit,expect_full=limit is None)
        del dataset
        gc.collect()
        return values

    def export_epoch(self,epoch):
        path=self.checkpoints/f"epoch_{epoch}"
        path.mkdir(exist_ok=True)
        if not (path/"pytorch_model.bin").is_file():
            save_torch(path/"pytorch_model.bin",self.model.state_dict())
        self.model.config.to_json_file(str(path/"config.json"))
        json_file(path/"args.json",dict(PARAMS,ppl_eval=True,dis_eval=True,checkpoint_epoch=epoch))

    def train_all(self):
        metrics_by_epoch=[]
        for epoch in range(1,PARAMS["epoch"]+1):
            end=epoch*self.steps_per_epoch
            epoch_path=self.home/f"epoch_{epoch}.json"
            if epoch_path.is_file():
                assert self.state["step"]>=end
                metrics_by_epoch.append(read_json(epoch_path))
                continue
            if self.state["step"]>end:
                raise RuntimeError("An epoch summary is missing before the recovered step.")
            rows=self.sampler(epoch)
            start=max(0,self.state["step"]-(epoch-1)*self.steps_per_epoch)
            for indices in rows[start:]:
                self.train_step(indices)
                if self.state["step"]%CONFIG["checkpoint_interval_updates"]==0:
                    self.checkpoint()
            assert self.state["step"]==end
            self.checkpoint()
            self.export_epoch(epoch)
            val=self.infer("dev",f"internal_epoch_{epoch}")
            updates=self.state["history"][end-self.steps_per_epoch:end]
            summary=dict(epoch=epoch,validation=val,
                         author_selection_score=AvgMetric(*(val["metrics"][key] for key in METRICS)).avg,
                         mean_loss={key:float(np.mean([row[key] for row in updates])) for key in ("loss","ppl_loss","dis_loss")},
                         mean_seconds=float(np.mean([row["seconds"] for row in updates])),
                         median_seconds=float(np.median([row["seconds"] for row in updates])),
                         elapsed_training_seconds=sum(row["seconds"] for row in updates),
                         updates=sum(row["optimizer_step"] for row in updates),logical_updates=len(updates))
            json_file(epoch_path,summary)
            json_file(self.home/"training_steps.json",self.state["history"])
            emit("epoch",epoch,"validation",val["metrics"],"mean losses",summary["mean_loss"])
            metrics_by_epoch.append(summary)
        best=max(metrics_by_epoch,key=lambda report:report["author_selection_score"])["epoch"]
        json_file(self.home/"selection.json",dict(rule="author AvgMetric, strict improvement, earlier epoch on tie",
                 best_epoch=best,final_epoch=2,scores={value["epoch"]:value["author_selection_score"] for value in metrics_by_epoch}))
        for alias,num in (("best",best),("final",2)):
            target=self.checkpoints/alias
            target.mkdir(exist_ok=True)
            original=self.checkpoints/f"epoch_{num}"
            for artifact in ("pytorch_model.bin","args.json","config.json"):
                if not (target/artifact).is_file():
                    os.link(original/artifact,target/artifact)
        del self.optimizer,self.scheduler,self.scaler,self.train
        gc.collect()
        torch.cuda.empty_cache()
        selected=torch.load(self.checkpoints/"best/pytorch_model.bin",weights_only=True,map_location="cpu")
        self.model.load_state_dict(selected,strict=True)
        del selected
        external=self.infer("test",f"official_dev_best_epoch_{best}")
        previous=np.load(self.home/"evaluation/internal_epoch_1/per_impression_metrics.npz")
        final=np.load(self.home/"evaluation/internal_epoch_2/per_impression_metrics.npz")
        assert np.array_equal(previous["users"],final["users"])
        paired=clustered_intervals(final["values"][:,:4],final["users"],previous["values"][:,:4])
        paired["comparison"]="internal epoch 2 minus epoch 1"
        paired["difference"]={k:v for k,v in zip(METRICS[:4],((final["values"]-previous["values"]).mean(0)*100)[:4])}
        json_file(self.home/"evaluation/internal_paired_epochs.json",paired)
        timings=dict(training_seconds=self.state["training_seconds"],
                     checkpoint_seconds=sum(json.loads(line)["seconds"] for line in
                                            (self.home/"checkpoint_events.jsonl").read_text().splitlines()),
                     validation_seconds=sum(row["validation"]["pump_seconds"]+row["validation"]["metric_seconds"] for row in metrics_by_epoch),
                     official_dev_seconds=external["pump_seconds"]+external["metric_seconds"])
        timings["measured_stage_seconds"]=sum(timings.values())
        assert external["exposure_count"]==73152 and external["candidate_count"]==2740998
        final_report=dict(checkpoint_best_epoch=best,checkpoint_final_epoch=2,resource_snapshot=system_snapshot(),
                          logical_updates=self.state["step"],optimizer_updates=self.state["optimizer_updates"],
                          amp_skips=self.state["amp_skipped"],training_gpu_peak_allocated=self.state["peak_allocated"],
                          training_gpu_peak_reserved=self.state["peak_reserved"],process_peak_rss=self.state["peak_rss"],
                          timings=timings,external=external,epochs=metrics_by_epoch)
        json_file(self.home/"completion.json",final_report)
        self.status("completed",best_epoch=best,external_metrics=external["metrics"])
        emit("completed",external["metrics"])


def probe_before(run):
    model=run.model
    expected_batch=run.sampler(1)
    core=default_collate([run.train[i] for i in expected_batch[0][:2]])
    model.eval()
    checks=[]
    with torch.inference_mode():
        for sample in range(2):
            example=tuple(row[sample][None] if i<4 else row[sample] for i,row in enumerate(core))
            run.compute.set_optimized(False)
            original=run.compute.forward(example,False)
            run.compute.set_optimized(True)
            adapted=run.compute.forward(example,True)
            assert all(torch.isfinite(val).all() for val in (*original,*adapted))
            checks.append(max((a-b).abs().max().item() for a,b in zip(original,adapted)))
    assert max(checks)<3e-4
    model.train()
    def gradient_probe(optimized):
        run.compute.set_optimized(optimized)
        run.optimizer.zero_grad(set_to_none=True)
        ppl,dis=run.compute.forward(core,True)
        loss=-torch.log_softmax(ppl,1)[:,0].mean()-torch.log_softmax(dis,1)[:,0].mean()
        loss.backward()
        parameters=dict(model.named_parameters())
        return loss.item(),[parameters[name].grad.detach().cpu() for name in CHECKPOINT_KEYS]
    original,g_a=gradient_probe(False)
    adapted,g_b=gradient_probe(True)
    assert abs(original-adapted)<3e-4
    assert all(torch.allclose(a,b,atol=1e-4,rtol=.003) for a,b in zip(g_a,g_b))
    gradients=max((a-b).abs().max().item() for a,b in zip(g_a,g_b))
    del g_a,g_b
    run.optimizer.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    for indices in expected_batch[:2]:
        run.train_step(indices)
    write_seconds=run.checkpoint(retain_previous=False)
    examine=run.train_step(expected_batch[2])
    parameters=dict(model.named_parameters())
    arrays={name:parameters[name].detach().cpu().flatten()[::211].clone() for name in CHECKPOINT_KEYS}
    save_torch(run.home/"reference.pt",dict(step=examine,arrays=arrays,lr=run.scheduler.get_last_lr(),scale=run.scaler.get_scale()))
    times={}
    model.eval()
    for split in ("dev","test"):
        dataset=NewsRecValDataset(DATASET_ARGS,split)
        torch.cuda.reset_peak_memory_stats()
        sample=random.Random(42).sample(range(len(dataset)),160)
        with torch.inference_mode():
            score_exposure(run.compute,dataset[sample[0]])
            started=perf_counter()
            candidates=0
            for idx in sample:
                candidates+=len(score_exposure(run.compute,dataset[idx])[3])
        elapsed=perf_counter()-started
        times[split]=dict(sample_exposures=len(sample),sample_candidates=candidates,seconds=elapsed,
                          exposures=len(dataset),candidates=len(dataset.indices),peak_reserved=torch.cuda.max_memory_reserved(),
                          estimate_seconds=elapsed*max(len(dataset)/len(sample),len(dataset.indices)/candidates))
        emit("FP32 timing",split,times[split])
        del dataset
    train_rate=median(row["seconds"] for row in run.state["history"][1:])
    estimate_hours=(train_rate*run.total_steps+2*times["dev"]["estimate_seconds"]+times["test"]["estimate_seconds"]+
                    write_seconds*(math.ceil(run.total_steps/120)+2)+150)/3600
    json_file(run.home/"preflight_first.json",dict(score_diff=max(checks),loss_diff=abs(original-adapted),
              max_gradient_diff=gradients,train_seconds_per_step=train_rate,checkpoint_seconds=write_seconds,
              fp32_timing=times,estimated_hours=estimate_hours,system=system_snapshot(),train=run.state))
    emit("preflight projected hours",estimate_hours)


def probe_resume(run):
    run.restore()
    reference=torch.load(run.home/"reference.pt",map_location="cpu",weights_only=True)
    rows=run.sampler(1)
    observed=run.train_step(rows[2])
    assert observed["step"]==reference["step"]["step"]==3
    for metric in ("ppl_loss","dis_loss","lr","loss_scale"):
        assert math.isclose(observed[metric],reference["step"][metric],abs_tol=2e-5,rel_tol=1e-5),(metric,observed,reference["step"])
    parameters=dict(run.model.named_parameters())
    difference=max((parameters[name].detach().cpu().flatten()[::211]-values).abs().max().item()
                   for name,values in reference["arrays"].items())
    assert difference<2e-6 and run.scheduler.get_last_lr()==reference["lr"]
    assert run.scaler.get_scale()==reference["scale"]
    preflight=read_json(run.home/"preflight_first.json")
    preflight["restored_step"]=2
    preflight["resume_parameter_max_error"]=difference
    preflight["restored_lr"]=run.scheduler.get_last_lr()
    preflight["resume_verified"]=True
    json_file(ROOT/"preflight.json",preflight)
    emit("checkpoint restore verified",difference,"estimated hours",preflight["estimated_hours"])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("probe-before","probe-resume","formal"))
    args=parser.parse_args()
    upfront=system_snapshot()
    recovery_exists=(ROOT/"checkpoints/recovery_latest.pt").exists() or args.mode=="probe-resume"
    disk_min=3.5 if recovery_exists else 7
    if upfront["disk_free"]<disk_min*2**30 or upfront["ram_available"]<2.7*2**30 or upfront["gpu_free"]<3.6*2**30:
        raise RuntimeError("Resource gate failed: "+json.dumps(upfront))
    if args.mode=="formal":
        preflight=read_json(ROOT/"preflight.json")
        assert preflight["resume_verified"]
        json_file(ROOT/"executed_config.json",CONFIG)
        home=ROOT
    else:
        home=ROOT/"preflight_work"
    resumed=(home/"checkpoints/recovery_latest.pt").exists()
    if args.mode=="probe-before" and resumed:
        raise RuntimeError("Preflight artifacts already exist")
    run=Run(home,load_initial=not resumed)
    if args.mode=="probe-before":
        probe_before(run)
    elif args.mode=="probe-resume":
        probe_resume(run)
    else:
        if resumed:
            run.restore()
        start_info=ROOT/"start.json"
        if not start_info.exists():
            json_file(start_info,dict(started_at=dt.datetime.now().isoformat(timespec="seconds"),
                      cuda_runtime=torch.version.cuda,torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),
                      python=sys.version,source_commit=SOURCE,initial_resources=upfront))
        run.train_all()


if __name__=="__main__":
    main()

"""Bounded continuation of a saved Full-BERT MINER; no automatic extension."""
import os,sys,json,time,types,traceback,subprocess,ctypes,gc
from pathlib import Path
from project_paths import resolve
O=Path(resolve('assets/continuation'))
os.environ.update(MINER_PREFLIGHT_ROOT=str(O),MINER_FULL_ROOT=str(O),PYTHONDONTWRITEBYTECODE='1',MPLCONFIGDIR=str(O/'cache/matplotlib'),HF_HUB_OFFLINE='1')
sys.path.insert(0,resolve('code/fullbert'))
sys.path.insert(1,str(Path(__file__).resolve().parent))
import engine
import recovery as r
from miner import FullMINER
from scoring import evaluate,bootstrap
import psutil
np,torch=r.np,r.torch
CFG=json.loads((O/'protocol.json').read_text());START=time.perf_counter();t=None;safe=True;step=0;last_checkpoint=None;summaries=[];evaluation_metrics={};update_gpu_ms=0.;update_wall=0.
def elapsed():return time.perf_counter()-START
def atomic(name,value):r.atomic_json(O/name,value)
def status(phase,**kw):atomic('status.json',dict(phase=phase,additional_updates=step,global_optimizer_step=7405+step,elapsed_seconds=elapsed(),last_checkpoint=last_checkpoint,**kw))
def check():
 if elapsed()>CFG['machine_limit_seconds']-45:raise TimeoutError('Machine budget: reserving 45 seconds for safe shutdown')
 if (O/'STOP').exists():raise InterruptedError('Explicit stop file')
 if psutil.virtual_memory().available<CFG['critical_RAM_MiB']*2**20:raise MemoryError('Critical available system RAM')
class Schedule:
 def __init__(self):self.completed=0
 def value(self,k):return CFG['peak_lr']*k/50 if k<=50 else CFG['peak_lr']-(CFG['peak_lr']-CFG['final_lr'])*(k-50)/450
 def apply(self,opt):
  assert self.completed<500
  for p in opt.param_groups:p['lr']=self.value(self.completed+1)
 def state_dict(self):return dict(completed=self.completed,warmup=50,total=500,peak_lr=2e-6,final_lr=1e-6)
class Stream:
 def __init__(self):self.groups=np.load(O/'groups_continuation.npy');self.order=np.load(O/'order_continuation.npy');self.cursor=0;self.epoch=5
 def next_batch(self):
  ix=self.order[self.cursor:self.cursor+128];assert len(ix)==128;return self.groups[ix],ix.copy()
 def commit(self,n):self.cursor+=n
 def state_dict(self):return dict(epoch=self.epoch,cursor=self.cursor,order=self.order,group_file=str(O/'groups_continuation.npy'))
def save(label):
 global last_checkpoint
 assert safe and not t.progress['accumulation_microsteps']
 path=O/'checkpoints'/f'{label}_additional{step:04d}.pt';tmp=path.with_suffix('.partial');stamp=time.perf_counter()
 state=dict(schema='miner-continuation-v1',protocol=CFG,base_protocol=r.PROTOCOL,model=t.model.state_dict(),optimizer=t.optimizer.state_dict(),schedule=t.schedule.state_dict(),progress=dict(t.progress,additional_updates=step),stream=t.stream.state_dict(),rng=r.capture_rng(),parameter_order=[n for n,p in t.model.named_parameters()],elapsed_seconds=elapsed())
 with tmp.open('wb') as f:torch.save(state,f);f.flush();os.fsync(f.fileno())
 os.replace(tmp,path);last_checkpoint=str(path);atomic('latest.json',dict(file=str(path),additional_updates=step,global_optimizer_step=7405+step));print('SAVED',path.name,round(time.perf_counter()-stamp,2),flush=True)
def run_evaluation():
 status('evaluating');mm,ss=evaluate(t,O/'evaluations'/f'update{step:04d}',step,check);evaluation_metrics[step]=mm;summaries.append(ss);atomic('evaluations.json',summaries)
 if step==0:
  ref=np.load(Path(CFG['base_run'])/'validation_epoch5.npz')['metrics'];err=float(np.abs(mm['full']-ref).max());assert np.allclose(mm['full'].mean(0),ref.mean(0),atol=1e-5,rtol=0),('Baseline mismatch',err);atomic('baseline_comparison.json',dict(max_per_impression_metric_error=err,mean_delta=(mm['full'].mean(0)-ref.mean(0)).tolist()))
 return mm
try:
 assert not (O/'run_started.json').exists(),'Experiment already started; no automatic restart'
 initial_RAM_MiB=psutil.virtual_memory().available/2**20
 atomic('startup_resources.json',dict(available_RAM_MiB=initial_RAM_MiB,minimum_RAM_MiB=CFG['minimum_start_RAM_MiB']))
 assert initial_RAM_MiB>=CFG['minimum_start_RAM_MiB'],'Insufficient initial RAM'
 assert torch.cuda.is_available();free,total=torch.cuda.mem_get_info();assert free/2**20>=CFG['minimum_start_free_GPU_MiB'],'Insufficient free GPU memory'
 q=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu','--format=csv,noheader,nounits'],text=True);assert float(q.strip())<=20,'GPU busy before run'
 processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader,nounits'],text=True)
 for line in processes.splitlines():
  fields=line.split(',',1)
  if len(fields)==2 and fields[0].strip().isdigit():assert int(fields[0])==os.getpid() or Path(fields[1].strip()).name.lower() not in ['python.exe','pythonw.exe','torchrun.exe'],'Other GPU training process'
 class Power(ctypes.Structure):_fields_=[('ac',ctypes.c_ubyte),('flag',ctypes.c_ubyte),('percent',ctypes.c_ubyte),('reserved',ctypes.c_ubyte),('life',ctypes.c_ulong),('full',ctypes.c_ulong)]
 power=Power();assert ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(power)) and power.ac==1,'AC power required'
 atomic('run_started.json',dict(pid=os.getpid(),available_RAM_MiB=psutil.virtual_memory().available/2**20,free_GPU_MiB=free/2**20,protocol=CFG));status('loading')
 t=engine.Trainer.__new__(engine.Trainer);t.variant='optimized';t.data=json.loads(Path(resolve('assets/frozen/full_data.json')).read_text(encoding='utf-8'));assert set(t.data['events'])=={'train','validation'}
 t.token_ids=torch.from_numpy(np.load(resolve('assets/fullbert_inputs/title_ids.npy'))).long();t.token_masks=torch.from_numpy(np.load(resolve('assets/fullbert_inputs/title_masks.npy'))).long()
 cats=torch.from_numpy(np.load(resolve('assets/frozen/news_category.npy'))).long().cuda();cv=torch.from_numpy(np.load(resolve('assets/frozen/category_glove.npy'))).cuda();t.model=FullMINER(cats,cv,checkpointing=True).cuda()
 t.model.register_buffer('_token_gpu',t.token_ids.cuda(),persistent=False);t.model.register_buffer('_mask_gpu',t.token_masks.cuda(),persistent=False);t.model.forward=types.MethodType(engine.device_token_forward,t.model)
 t.optimizer=torch.optim.Adam(t.model.parameters(),lr=2e-5,betas=(.9,.999),eps=1e-8,weight_decay=0,foreach=False)
 s=torch.load(Path(CFG['base_run'])/'checkpoints'/CFG['base_checkpoint'],map_location='cpu',weights_only=False,mmap=True)
 assert [n for n,p in t.model.named_parameters()]==s['parameter_order'];t.model.load_state_dict(s['model'],strict=True);t.optimizer.load_state_dict(s['optimizer']);adam_steps=[int(v['step'].item()) for v in t.optimizer.state.values()];assert set(adam_steps)=={7405};assert len(adam_steps)==201
 t.progress=dict(optimizer_step=7405,accumulation_microsteps=0,training_elapsed_seconds=0.,fixture=False);t.trace=[];t.schedule=Schedule();t.stream=Stream();r.restore_rng(s['rng']);del s;gc.collect();torch.cuda.empty_cache()
 atomic('restored_state.json',dict(parameter_count=201,Adam_steps=sorted(set(adam_steps)),strict_model_load=True,RNG_restored=True,old_schedule_completed=7405,new_schedule=t.schedule.state_dict(),training_groups=len(t.stream.groups)))
 baseline=run_evaluation();users=np.array([e['user'] for e in t.data['events']['validation']]);lowmem=0;status('training')
 while step<CFG['max_additional_updates']:
  check()
  if elapsed()>CFG['training_soft_limit_seconds']:raise TimeoutError('Training soft limit: evaluation/save reserve')
  if step%10==0:
   lowmem=lowmem+1 if psutil.virtual_memory().available<CFG['low_RAM_MiB']*2**20 else 0
   if lowmem>=3:raise MemoryError('Sustained low available RAM')
   assert ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(power)) and power.ac==1,'AC power lost'
  before=time.perf_counter();ev1=torch.cuda.Event(enable_timing=True);ev2=torch.cuda.Event(enable_timing=True);ev1.record();safe=False;rec=t.update();safe=True;ev2.record();torch.cuda.synchronize();gpu_ms=ev1.elapsed_time(ev2);torch.cuda.empty_cache();wall=time.perf_counter()-before
  step+=1;assert t.progress['optimizer_step']==7405+step and t.schedule.completed==step;update_gpu_ms+=gpu_ms;update_wall+=wall
  rec.update(additional_update=step,device_interval_ms=gpu_ms,wall_update_including_cache_seconds=wall,elapsed_seconds=elapsed())
  with (O/'steps.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(rec)+'\n');f.flush()
  if step%10==0:status('training',loss=rec['loss'],lr=rec['lr'],last_update_seconds=wall);print('PROGRESS',step,'loss',round(rec['loss'],5),'lr',rec['lr'],'elapsed',round(elapsed(),1),flush=True)
  if step%CFG['save_interval']==0:save('continuation')
  if step in [250,500]:
   current=run_evaluation()
   if step==250:
    delta=current['full'][:,3]-baseline['full'][:,3];ci=bootstrap(delta,users,reps=1500,seed=CFG['bootstrap_seed'])[0];atomic('midpoint_decision.json',dict(delta=float(delta.mean()),CI95=ci,threshold=-.001,stop=bool(delta.mean()<=-.001 and ci[1]<0)))
    if delta.mean()<=-.001 and ci[1]<0:status('stopped_predefined_degradation',update_wall_seconds=update_wall,device_interval_seconds=update_gpu_ms/1000);break
   status('training')
 else:status('completed',update_wall_seconds=update_wall,device_interval_seconds=update_gpu_ms/1000)
 atomic('execution_summary.json',dict(additional_updates=step,global_optimizer_step=7405+step,wall_seconds=elapsed(),update_wall_seconds=update_wall,device_interval_seconds=update_gpu_ms/1000,evaluation_points=sorted(evaluation_metrics),last_checkpoint=last_checkpoint,peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,final_Adam_steps=sorted(set(int(v['step'].item()) for v in t.optimizer.state.values()))))
 print('FINISHED',json.dumps(json.loads((O/'status.json').read_text())),flush=True)
except BaseException as exc:
 try:
  if t is not None and safe and step>0:save('stopped')
 except BaseException as save_exc:print('SAVE_ERROR',str(save_exc),flush=True)
 status('stopped_error_or_resource',error=repr(exc),safe_boundary=safe,update_wall_seconds=update_wall,device_interval_seconds=update_gpu_ms/1000)
 (O/'error.txt').write_text(traceback.format_exc(),encoding='utf-8');print(traceback.format_exc(),flush=True);sys.exit(1)

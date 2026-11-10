"""Deserialize and load complete states, without a single training update."""
from project_paths import resolve as _project_path
import os,sys,json,random,gc
from pathlib import Path
O=Path(_project_path('assets/audit'));R=Path(_project_path('assets/fullbert_run'));B=Path(_project_path('assets/frozen'))
os.environ.update(MINER_PREFLIGHT_ROOT=str(O),PYTHONDONTWRITEBYTECODE='1');sys.path.insert(0,_project_path('code/fullbert'))
import recovery as r
torch,np=r.torch,r.np;torch.set_grad_enabled(False)
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
model=r.FullMINER(torch.from_numpy(np.load(B/'news_category.npy')).long(),torch.from_numpy(np.load(B/'category_glove.npy')),checkpointing=False)
results=[]
for label,entry in [('final',read(R/'checkpoints/latest.json')['generations'][0]),('best',read(R/'best.json'))]:
 s=torch.load(R/'checkpoints'/entry['file'],map_location='cpu',weights_only=False,mmap=True);model.load_state_dict(s['model'],strict=True)
 optimizer=torch.optim.Adam(model.parameters(),lr=2e-5,foreach=False);optimizer.load_state_dict(s['optimizer'])
 schedule=r.StepSchedule();schedule.load_state_dict(s['schedule']);stream=r.GroupStream([np.load(B/f'groups_epoch{k}.npy') for k in range(5)]);stream.load_state_dict(s['stream'])
 assert s['parameter_order']==[n for n,p in model.named_parameters()]
 assert len(optimizer.state)==201 and schedule.completed==7405 and stream.epoch==4 and stream.cursor==189519
 old=r.capture_rng();r.restore_rng(s['rng']);a=r.peek_rng();r.restore_rng(s['rng']);b=r.peek_rng();r.restore_rng(old);assert a==b
 results.append(dict(label=label,strict_model_load=True,Adam_load=True,scheduler_load=True,stream_load=True,RNG_restore_repeatable=True,optimizer_updates=schedule.completed,training_complete=s['progress'].get('training_complete',False)))
 del optimizer,s;gc.collect()
(O/'recovery_load_test.json').write_text(json.dumps(results,indent=2),encoding='utf-8');print('RECOVERY_LOAD_OK',flush=True)

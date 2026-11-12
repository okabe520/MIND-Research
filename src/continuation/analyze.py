"""Summarize the bounded continuation's saved scores; never launches a model."""
import os,json,csv,sys
from pathlib import Path
from project_paths import resolve
O=Path(resolve('assets/continuation'));os.environ['MPLCONFIGDIR']=str(O/'cache/matplotlib');sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from scoring import bootstrap,METHODS
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
D=json.loads(Path(resolve('assets/frozen/full_data.json')).read_text(encoding='utf-8'));users=np.array([e['user'] for e in D['events']['validation']]);del D
ss=json.loads((O/'evaluations.json').read_text());points=[s['additional_update'] for s in ss];data={n:dict(np.load(O/'evaluations'/f'update{n:04d}'/'metrics.npz')) for n in points};base=data[0];out={}
for n in points:
 m=data[n];gap=m['full']-m['category'];original_gap=base['full']-base['category'];contrasts=np.concatenate([m['full']-base['full'],m['category']-base['category'],gap,gap-original_gap],axis=1);ci=np.array(bootstrap(contrasts,users,reps=1500,seed=11112026))
 out[str(n)]={'metrics':{k:m[k].mean(0).tolist() for k in METHODS},'full_minus_category':gap.mean(0).tolist(),'full_minus_category_CI95':ci[8:12].tolist(),'full_gain_vs_update0':(m['full']-base['full']).mean(0).tolist(),'full_gain_CI95':ci[:4].tolist(),'category_gain_vs_update0':(m['category']-base['category']).mean(0).tolist(),'category_gain_CI95':ci[4:8].tolist(),'gap_change_vs_update0':(gap-original_gap).mean(0).tolist(),'gap_change_CI95':ci[12:16].tolist()}
with (O/'metrics.csv').open('w',encoding='utf-8',newline='') as f:
 w=csv.writer(f);w.writerow(['additional_updates','global_optimizer_step','method','AUC','MRR','nDCG@5','nDCG@10'])
 for n in points:
  for k in METHODS:w.writerow([n,7405+n,k,*out[str(n)]['metrics'][k]])
rows=[json.loads(line) for line in (O/'steps.jsonl').read_text().splitlines()] if (O/'steps.jsonl').exists() else []
resources={k:max(r['resources'].get(k,0) for r in rows) for k in ['peak_cuda_allocated_MiB','cuda_reserved_MiB','process_peak_working_set_MiB']}
summary={'metric_order':['AUC','MRR','nDCG@5','nDCG@10'],'evaluation_points':points,'comparisons':out,'bootstrap':{'unit':'paired user cluster; impression-macro metric with resampled denominator','reps':1500,'seed':11112026,'qualification':'conditional exploratory intervals for one continuation; no training-seed uncertainty or multiplicity correction'},'training':{'updates':len(rows),'first_lr':rows[0]['lr'],'max_lr':max(r['lr'] for r in rows),'last_lr':rows[-1]['lr'],'first50_loss':float(np.mean([r['loss'] for r in rows[:50]])),'last50_loss':float(np.mean([r['loss'] for r in rows[-50:]])),'mean_update_wall_seconds':float(np.mean([r['wall_update_including_cache_seconds'] for r in rows])),'resources':resources}}
(O/'analysis_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.18})
x=np.array([r['additional_update'] for r in rows]);loss=np.array([r['loss'] for r in rows]);lr=np.array([r['lr'] for r in rows]);fig,ax=plt.subplots(1,2,figsize=(12,4),layout='constrained');ax[0].scatter(x,loss,s=7,alpha=.25,color='#176B9A',label='Observed batches')
if len(rows)>=25:ax[0].plot(x[24:],np.convolve(loss,np.ones(25)/25,'valid'),lw=2,color='#176B9A',label='25-update trailing mean')
ax[0].set_ylabel('CE + 0.8 disagreement');ax[0].set_title('Continuation training loss');ax[0].legend(fontsize=9);ax[1].plot(x,lr*1e6,lw=2,color='#B65E20');ax[1].set_ylabel('Learning rate (x 1e-6)');ax[1].set_title('Fixed 50-update warmup, then linear decay')
for q in ax:q.set_xlabel('Additional optimizer updates')
fig.savefig(O/'continuation_training.png',dpi=160);plt.close(fig)
colors={'full':'#176B9A','category':'#B65E20','shared':'#287A53','uniform':'#7A5893'};fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained')
for j,q in enumerate(axes.flat):
 for k in METHODS:q.plot(points,[out[str(n)]['metrics'][k][j] for n in points],marker='o',label=k.capitalize(),color=colors[k])
 q.set_title(summary['metric_order'][j]);q.set_xlabel('Additional optimizer updates');q.set_xticks(points)
axes[0,0].legend(fontsize=9);fig.suptitle('Same updated BERT vectors for four scoring methods at each point');fig.savefig(O/'continuation_validation.png',dpi=160);plt.close(fig)
g=np.array([out[str(n)]['full_minus_category'][3] for n in points]);ci=np.array([out[str(n)]['full_minus_category_CI95'][3] for n in points]);fig,ax=plt.subplots(figsize=(8,4),layout='constrained');ax.errorbar(points,g,yerr=np.maximum(0,np.array([g-ci[:,0],ci[:,1]-g])),fmt='o-',capsize=5,color=colors['full']);ax.axhline(0,color='#777777',lw=.8);ax.set_xticks(points);ax.set_xlabel('Additional optimizer updates');ax.set_ylabel('Full minus Category, nDCG@10');ax.set_title('Pooling quality gap with paired user-cluster 95% intervals');fig.savefig(O/'pooling_gap.png',dpi=160);plt.close(fig)
print(json.dumps(summary,indent=2))

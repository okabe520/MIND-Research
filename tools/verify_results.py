"""Recalculate reported aggregate numbers from shipped per-impression metrics."""
from pathlib import Path
import json,numpy as np
P=Path(__file__).resolve().parents[1]
def main():
 d=json.loads((P/'figures/source_data/verified_chart_data.json').read_text());r=json.loads((P/'figures/source_data/verified_revision_values.json').read_text());checks={}
 def check(k,v,w):
  err=float(np.max(np.abs(np.asarray(v)-np.asarray(w))));assert err<1e-11,(k,err);checks[k]={'value':np.asarray(v).tolist(),'max_abs_error':err}
 with np.load(P/'results/01_fullbert/metrics_epoch5.npz') as z:check('fullbert',z['metrics'].mean(0),list(d['baseline'].values()))
 with np.load(P/'results/04_simplified_training/metrics_epoch5.npz') as z:check('independent_simplified',z['metrics'][:,3].mean(),r['independent'])
 with np.load(P/'results/05_scoring_methods/metrics.npz') as z:
  for k in ['full','uniform','category']:check(k,z[k][:,3].mean(),r[k])
 with np.load(P/'results/05_scoring_methods/shared_metrics.npz') as z:check('shared',z['metrics'][:,3].mean(),r['shared'])
 with np.load(P/'results/07_empty_history/metrics.npz') as z:check('empty_fallback',z['empty_fallback'][:,3].mean(),r['fallback'])
 rows=json.loads((P/'results/02_dynamic_k/summary.json').read_text())
 for k in ['32','dynamic']:
  selected=[x['metrics'][3] for x in rows if x.get('mode')==k and x.get('regularization')=='pair' and not x.get('pilot',False)]
  assert len(selected)==3;check('frozen_'+k,np.mean(selected),d['dynamic'][k]['ndcg'])
 status=json.loads((P/'results/01_fullbert/status.json').read_text());assert status['state']=='completed'
 # Completion schema is preserved verbatim; use verified report identity separately.
 checks['training_identity']={'epochs':d['epochs'],'updates':d['updates'],'status':status['state']};assert d['epochs']==5 and d['updates']==7405
 print(json.dumps({'passed':True,'checks':checks},indent=2));return checks
if __name__=='__main__':main()

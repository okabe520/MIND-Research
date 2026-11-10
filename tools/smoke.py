"""Small CPU tests of the portable head, masking and cached matching adapter."""
import os,sys,json,ast
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'src/analysis')]
os.environ['MINER_INFERENCE_BENCH_OUT']=str(ROOT/'outputs/smoke')
import inference_bench_common as c

def main():
 torch=c.torch;torch.manual_seed(20261024)
 V=torch.randn(12,8);V[0]=0;cat=torch.tensor([0,1,2,1,2,1,2,1,2,1,2,1]);head=c.m.MINERHead(torch.randn(3,4),dimension=8,context=4,k=3).eval();hi=torch.tensor([[1,2,0],[0,0,0],[3,0,0]]);ci=torch.tensor([[4,5],[6,7],[8,9]])
 with torch.inference_mode():
  direct,reg=head(V[hi],V[ci],cat[hi],cat[ci],hi!=0);cache=c.prepare('A',head,V);pooled=c.match_A(head,cache,c.history_A(head,cache,hi,cat),ci,cat)
  assert torch.allclose(direct,pooled,atol=2e-6,rtol=2e-6)
  assert torch.isfinite(direct).all() and torch.isfinite(reg).all();assert torch.equal(direct[1],torch.zeros(2));assert torch.allclose(direct[2],V[3]@V[ci[2]].T,atol=2e-6)
  shorter,_=head(V[hi[:1,:2]],V[ci[:1]],cat[hi[:1,:2]],cat[ci[:1]],hi[:1,:2]!=0);assert torch.allclose(shorter,direct[:1],atol=2e-6)
 for p in [ROOT/'run.py',*list((ROOT/'src').rglob('*.py')),*list((ROOT/'tools').glob('*.py')),*list((ROOT/'figures').glob('*.py'))]:compile(p.read_text(encoding='utf-8-sig'),str(p),'exec')
 entries=json.loads((ROOT/'experiments/entrypoints.json').read_text())
 for x in entries:assert (ROOT/x['file']).is_file(),x
 manifest=json.loads((ROOT/'experiments/manifest.json').read_text())
 for x in manifest['experiments']:
  for f in x['configs']+x['figures']+[x['results']]:assert (ROOT/f).exists(),f
 print(json.dumps({'passed':True,'tests':['direct vs category-cached full MINER','finite empty history and zero scores','single history dot product','padding invariance','compile all source','entry/config/result/figure paths'],'entries':len(entries)},indent=2))
if __name__=='__main__':main()

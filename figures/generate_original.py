import json,math,html
from pathlib import Path
import os
O=Path(__file__).resolve().parent;F=Path(os.environ.get('MINER_FIGURE_OUT',O/'generated'));F.mkdir(parents=True,exist_ok=True);D=json.loads((O/'source_data/verified_chart_data.json').read_text(encoding='utf-8'))
BLUE='#173E66';GREEN='#238368';ORANGE='#CE8435';RED='#B86A6B';GRAY='#647487';INK='#172738';LIGHT='#DDE4EA'
def esc(x):return html.escape(str(x))
def text(x,y,s,size=22,color=INK,anchor='start',weight='normal'):
 return f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{size}" fill="{color}" text-anchor="{anchor}" font-weight="{weight}">{esc(s)}</text>'
def rect(x,y,w,h,c):return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>'
def line(x,y,x2,y2,c=LIGHT,width=1):return f'<line x1="{x}" y1="{y}" x2="{x2}" y2="{y2}" stroke="{c}" stroke-width="{width}"/>'
def svg(name,body,w=1100,h=320):
 (F/(name+'.svg')).write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">'+rect(0,0,w,h,'white')+body+'</svg>',encoding='utf-8')
def pipeline(name,labels):
 n=len(labels);box=(1060-36*(n-1))/n;s=''
 for i,label in enumerate(labels):
  x=20+i*(box+36);s+=rect(x,12,box,66,'#EEF3F7')+text(x+box/2,52,label,18,anchor='middle')
  if i<n-1:s+=text(x+box+18,53,'+' if name=='diagram_task' and i<2 else '→',24,GRAY,anchor='middle')
 svg(name,s,h=90)
pipeline('diagram_task',['News Information','Reading History','Candidate Articles','Click Prediction'])
pipeline('diagram_original',['News Title','BERT','32 Interest Heads','Weighted Predictor','Scores'])
# Comparison is architectural because evaluation protocols differ.
s=text(0,27,'What was reproduced',26,weight='bold')
cols=[(20,'Original paper'),(575,'Our reproduction')]
for x,title in cols:
 s+=text(x,74,title,24,BLUE,weight='bold')
 for j,value in enumerate(['BERT title encoder · 32 interest heads','Category-aware attention + Weighted Predictor']):s+=text(x,110+j*27,value,20)
s+=line(550,58,550,145)+text(20,175,'Published MIND-small protocol',19,GRAY)+text(575,175,'Internal validation · 30,270 impressions',19,GRAY)
svg('fig01_reproduction',s,h=190)
def bars(name,title,labels,values,colors,ymax=.45,h=330,display=None,foot=''):
 w=1100;left=90;right=1060;top=62;bottom=h-85;area=right-left;n=len(values);bw=min(170,area/n*.58);s=text(0,28,title,26,weight='bold')
 for t in [0,ymax/2,ymax]:
  y=bottom-(bottom-top)*t/ymax;s+=line(left,y,right,y)+text(left-14,y+7,f'{t:.2f}',18,GRAY,anchor='end')
 for i,(label,value,color) in enumerate(zip(labels,values,colors)):
  x=left+area*(i+.5)/n-bw/2;y=bottom-(bottom-top)*value/ymax;s+=rect(x,y,bw,bottom-y,color)+text(x+bw/2,y-12,(display[i] if display else f'{value:.6f}'),23,color,anchor='middle',weight='bold')
  for j,lab in enumerate(label.split('\n')):s+=text(x+bw/2,bottom+29+j*24,lab,19,anchor='middle')
 if foot:s+=text(left,h-4,foot,17,GRAY)
 svg(name,s,h=h)
# Two matched pairs, not four interchangeable architectures.
dy=D['dynamic'];s=text(0,28,'Adaptive K did not establish a reliable gain',26,weight='bold')
for offset,keys,title in [(0,['32','dynamic'],'History-length allocation'),(560,['reconstruct_32','reconstruct_adaptive090'],'Spectral reconstruction')]:
 left=offset+55;bottom=240;top=80;right=offset+510;s+=text(offset+275,63,title,21,anchor='middle')
 for t in [0,.15,.3]:
  y=bottom-(bottom-top)*t/.34;s+=line(left,y,right,y)+text(left-9,y+5,f'{t:.2f}',16,GRAY,anchor='end')
 for j,k in enumerate(keys):
  r=dy[k];x=left+90+j*205;v=r['ndcg'];y=bottom-(bottom-top)*v/.34;s+=rect(x-55,y,110,bottom-y,BLUE if j==0 else RED)+text(x,y-12,f'{v:.6f}',21,anchor='middle',color=BLUE if j==0 else RED,weight='bold')
  err=(bottom-top)*r['SD']/.34;s+=line(x,y-err,x,y+err,INK,2)+line(x-7,y-err,x+7,y-err,INK,2)+line(x-7,y+err,x+7,y+err,INK,2)
  s+=text(x,271,'Fixed K=32' if j==0 else 'Adaptive K',18,anchor='middle')
s+=text(20,310,'nDCG@10 · early frozen-BERT proxies · mean ± seed SD, 3 seeds per configuration',18,GRAY)
svg('fig02_dynamic',s,h=325)
bars('fig03_paper_k','Original paper: K=1 versus K=32',['K=1','K=32'],[.6892,.6961],[GRAY,BLUE],ymax=.75,display=['0.6892','0.6961'],foot='AUC on the original paper’s MIND-small experiment. Absolute gain: 0.0069 (~1.00% relative).')
# Scalar evidence is available; a fabricated 32x32 matrix is deliberately not used.
r=D['head_diagnostics']['interest_pair_cosine'];s=text(0,27,'Different heads produced very similar interest vectors',25,weight='bold')+text(40,107,f"{r['median']:.6f}",70,BLUE,weight='bold')+text(480,78,'Median pairwise cosine similarity',24)+text(480,112,'1.0 means the same direction',22,GRAY)+text(480,146,f"Existing diagnostic · {r['n']:,} impressions with H > 1",19,GRAY)
svg('fig04_head_similarity',s,h=170)
bars('fig05_three_configs','Training a simpler model is different from simplifying inference',['Full MINER','Independently trained\nsimplified model','Full training +\nsimplified inference'],[D['baseline']['nDCG10'],D['independent'],D['simplified']],[BLUE,ORANGE,GREEN],foot='nDCG@10 · same internal validation split · category pooling is not a faithfully retrained K=1 MINER.')
# Nine bars summarize all 27 cells; whiskers expose history-length range.
s=text(0,29,'Speedup grows with batch size and candidate count',26,weight='bold');left=80;right=1070;top=80;bottom=320;colors=[GRAY,BLUE,GREEN]
for t in [0,4,8,12,14]:
 y=bottom-(bottom-top)*t/14;s+=line(left,y,right,y)+text(left-15,y+6,f'{t}×',18,GRAY,anchor='end')
for b,color,x in zip([1,16,64],colors,[240,500,760]):s+=rect(x,48,19,19,color)+text(x+29,65,f'Batch {b}',19)
for j,c in enumerate([5,20,100]):
 center=left+(right-left)*(j+.5)/3;s+=text(center,bottom+31,f'{c} candidates',21,anchor='middle')
 for k,(b,color) in enumerate(zip([1,16,64],colors)):
  vals=sorted(r['speedup'] for r in D['grid'] if r['batch']==b and r['C']==c);v=vals[1];x=center+(k-1)*73;y=bottom-(bottom-top)*v/14;s+=rect(x-27,y,54,bottom-y,color)
  lo=bottom-(bottom-top)*vals[0]/14;hi=bottom-(bottom-top)*vals[-1]/14;s+=line(x,hi,x,lo,INK,2)+line(x-6,hi,x+6,hi,INK,2)+line(x-6,lo,x+6,lo,INK,2)
s+=text(80,388,'Bars: median across H = 5, 20, 50. Whiskers: min–max across those three histories.',18,GRAY)
svg('fig06_workload',s,h=405)
s=text(0,28,'Matching gains do not transfer directly to the full pipeline',25,weight='bold')+text(270,127,'2.57×',86,GREEN,anchor='middle',weight='bold')+text(825,127,'1.09×',86,BLUE,anchor='middle',weight='bold')+text(270,172,'Cached Matching',26,anchor='middle')+text(825,172,'End-to-End Inference',26,anchor='middle')+text(270,206,'News embeddings already cached',20,GRAY,anchor='middle')+text(825,206,'BERT encoding included',20,GRAY,anchor='middle')+line(550,68,550,215)
svg('fig07_scopes',s,h=235)
bars('fig08_shared','Shared content attention retains the useful scoring signal',['Full MINER','Shared content\nattention intervention','Category-aware\npooling'],[D['baseline']['nDCG10'],D['shared'],D['simplified']],[BLUE,GRAY,GREEN],foot='nDCG@10 · fixed original checkpoint · shared-content scoring intervention, not a retrained single-head model.')
print('FIGURES_SVG_READY')

for obsolete in ['fig01_reproduction.svg','fig08_shared.svg']:
    p=F/obsolete
    if p.exists():p.unlink()

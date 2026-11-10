import json,html,os
from pathlib import Path
O=Path(__file__).resolve().parent
F=Path(os.environ.get('MINER_FIGURE_OUT',O/'generated'));F.mkdir(parents=True,exist_ok=True)
values=json.loads((O/'source_data/verified_revision_values.json').read_text(encoding='utf-8'))
uniform=values['uniform'];shared=values['shared'];base=values['full']

esc=lambda s:html.escape(str(s));w,h=1100,340
def tx(x,y,s,size=21,c='#172738',anchor='start',bold=False):return f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{size}" fill="{c}" text-anchor="{anchor}" font-weight="{"bold" if bold else "normal"}">{esc(s)}</text>'
def line(x,y,x2,y2):return f'<line x1="{x}" y1="{y}" x2="{x2}" y2="{y2}" stroke="#DDE4EA"/>'
s='<rect width="1100" height="340" fill="white"/>'+tx(0,29,'History weighting matters more than head-specific differences',25,bold=True)
left,right,top,bottom=90,1060,65,245
for v in [0,.225,.45]:
 y=bottom-(bottom-top)*v/.45;s+=line(left,y,right,y)+tx(left-14,y+6,f'{v:.2f}',18,'#647487','end')
labels=['Uniform history\naveraging','Category-aware\npooling','Shared content\nattention','Full MINER'];vals=[uniform,values['category'],shared,base];colors=['#8A969F','#238368','#5E7E99','#173E66']
for i,(lab,v,c) in enumerate(zip(labels,vals,colors)):
 x=left+(right-left)*(i+.5)/4;y=bottom-(bottom-top)*v/.45;s+=f'<rect x="{x-66}" y="{y}" width="132" height="{bottom-y}" fill="{c}"/>'+tx(x,y-12,f'{v:.6f}',22,c,'middle',True)
 for j,t in enumerate(lab.split('\n')):s+=tx(x,bottom+27+j*24,t,18,anchor='middle')
s+=tx(left,330,'nDCG@10 · fixed original checkpoint · scoring interventions, not newly trained models',17,'#647487')
(F/'fig08_attention_four_methods.svg').write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}">{s}</svg>',encoding='utf-8')

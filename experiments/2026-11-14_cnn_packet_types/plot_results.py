"""Export a figure with individual paired seeds, not only aggregate bars."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

O=Path(__file__).resolve().parent;s=json.loads((O/'summary.json').read_text())
fig,axes=plt.subplots(1,3,figsize=(11.5,3.8),sharey=False)
arms=['raw','shuffled','typed'];colors=['#64748b','#e69f00','#0072b2']
names=['Original CNN','Shuffled types','True types']
for ax,(key,w) in zip(axes,s['windows'].items()):
    v=np.array([w['arms'][a]['per_seed_f1'] for a in arms])
    for seed in range(5):ax.plot(range(3),v[:,seed],color='#cbd5e1',lw=.8,zorder=1)
    for j,a in enumerate(arms):
        ax.scatter(j+np.linspace(-.06,.06,5),v[j],color=colors[j],s=24,zorder=3)
        ax.plot([j-.15,j+.15],[v[j].mean()]*2,color=colors[j],lw=3,zorder=4)
    d=w['comparisons']['all_typed_minus_raw'];ds=w['comparisons']['all_typed_minus_shuffled']
    ax.set_xticks(range(3),names,rotation=14,ha='right');ax.grid(axis='y',alpha=.18)
    ax.spines[['top','right']].set_visible(False)
    title=f"{str(w['source'])[:4]}-{str(w['source'])[4:]} → {str(w['target'])[:4]}-{str(w['target'])[4:]}"
    role='Previously inspected' if w['target']==202504 else 'Held out from method selection'
    ax.set_title(title+'\n'+role,fontsize=10)
    ax.set_ylabel('Macro-F1 (%)')
    ax.text(.02,.03,f"True − original: {d['mean_pp']:+.2f} pp\nTrue − shuffled: {ds['mean_pp']:+.2f} pp",transform=ax.transAxes,fontsize=8,va='bottom',bbox={'facecolor':'white','alpha':.85,'edgecolor':'none'})
    lo,hi=ax.get_ylim();ax.set_ylim(lo-(hi-lo)*.35,hi+(hi-lo)*.08)
fig.suptitle('Retaining every packet: do correctly aligned QUIC types help?',fontsize=12)
fig.text(.5,.01,'Five matched seeds; lines connect the same seed. Tick marks show means. One collection site; retrospective evaluation.',ha='center',fontsize=8)
fig.tight_layout(rect=[0,.05,1,.91]);fig.savefig(O/'comparison.png',dpi=180);fig.savefig(O/'comparison.pdf');plt.close(fig)
print(O/'comparison.png')

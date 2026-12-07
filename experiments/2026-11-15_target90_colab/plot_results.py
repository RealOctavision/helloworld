from pathlib import Path
import csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
r=Path(__file__).resolve().parent;out=r/'figures';out.mkdir(exist_ok=True)
rows=list(csv.DictReader((r/'final_overview.csv').open()));cohort='confirmation';tags=['reference_ensemble_no_ipt','first30_no_ipt','whole_flow_no_ipt','reference_ensemble_with_ipt','first30_with_ipt','whole_flow_with_ipt'];labels=['Previous best\nno timing','First30\nno timing','Whole flow\nno timing','Previous best\nwith timing','First30\nwith timing','Whole flow\nwith timing']
lookup={a['model']:a for a in rows if a['cohort']==cohort};v=[float(lookup[t]['macro_f1_pct']) for t in tags]
fig,ax=plt.subplots(figsize=(10,4.6));ax.scatter(np.arange(6),v,c=['#8393a2','#4088b8','#166577']*2,s=70,zorder=3)
ax.axhline(90,color='#bd5144',ls='--',lw=1,label='90% target');ax.set_ylim(min(80,int(min(v))-1),92);ax.set_ylabel('Ordinary 53-class Macro-F1 (%)');ax.set_xticks(np.arange(6),labels);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
for i,value in enumerate(v):ax.text(i,value+.2,f'{value:.2f}',ha='center',fontsize=10)
ax.set_title('Fixed confirmation split: all 53 classes, natural frequencies');ax.legend(loc='upper left');fig.tight_layout()
for suffix in ['png','svg']:fig.savefig(out/f'overall.{suffix}',dpi=180)
plt.close(fig)
services=list(csv.DictReader((r/'final_services.csv').open()));sv={(a['model'],a['service']):float(a['f1_pct']) for a in services if a['cohort']==cohort};classes=json.loads((r/'data/manifest.json').read_text())['classes'];order=sorted(classes,key=lambda s:sv[('reference_ensemble_with_ipt',s)])
for name,selected in [('all_services',order),('weak_services',order[:15])]:
 mat=np.array([[sv[(t,s)] for t in tags] for s in selected]);fig,ax=plt.subplots(figsize=(11,max(5,len(selected)*.24)))
 im=ax.imshow(mat,vmin=35,vmax=100,cmap='YlGnBu',aspect='auto');ax.set_yticks(range(len(selected)),selected);ax.set_xticks(range(6),labels);ax.xaxis.tick_top()
 for i in range(len(selected)):
  for j in range(6):ax.text(j,i,f'{mat[i,j]:.1f}',ha='center',va='center',color='white' if mat[i,j]>80 else 'black',fontsize=8)
 fig.colorbar(im,ax=ax,label='Per-service F1 (%)',shrink=.7);ax.set_title('Same confirmation rows; sorted by previous time-aware F1',pad=42);fig.tight_layout()
 for suffix in ['png','svg']:fig.savefig(out/f'{name}.{suffix}',dpi=180)
 plt.close(fig)
mr=list(csv.DictReader((r/'final_months.csv').open()));months=sorted({a['month'] for a in mr if a['cohort']==cohort});fig,ax=plt.subplots(figsize=(11,4.5))
for t in ['first30_no_ipt','first30_with_ipt','whole_flow_no_ipt','whole_flow_with_ipt']:
 v=[float(next(a['fixed53_macro_f1_pct'] for a in mr if a['cohort']==cohort and a['model']==t and a['month']==m)) for m in months];ax.plot(months,v,'o-',label=t)
ax.axhline(90,ls='--',color='#bd5144',lw=1);ax.set_ylabel('Fixed 53-class Macro-F1 (%)');ax.set_title('Per-month interpolation test (all months were used for training)');ax.tick_params(axis='x',rotation=45);ax.grid(alpha=.2);ax.legend(fontsize=8);fig.tight_layout()
for suffix in ['png','svg']:fig.savefig(out/f'months.{suffix}',dpi=180)
print('PLOTS_SAVED',out)

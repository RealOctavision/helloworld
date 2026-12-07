import os,sys,csv
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/google-analysis-mpl')
sys.path.insert(0,'/private/tmp/midterm-report-plot')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent
def read(n):return list(csv.DictReader((HERE/n).open(encoding='utf-8-sig')))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42})
def save(fig,name):
 for ext in ['png','svg','pdf']:fig.savefig(HERE/f'{name}.{ext}',dpi=200,bbox_inches='tight',facecolor='white')
 plt.close(fig)

rr=read('prefix_summary.csv');colors=['#007f86','#c97b28','#3d536c']
fig,axs=plt.subplots(1,3,figsize=(13,4.2),sharey=True)
for ax,mo in zip(axs,['202501','202504','202505']):
 for rep,label,col in zip(['exact_PPI','exact_DIR_SIZE','coarse_DIR_SIZE'],['Exact IPT+DIR+SIZE','Exact DIR+SIZE','Coarse DIR+SIZE'],colors):
  r=sorted([r for r in rr if r['month']==mo and r['representation']==rep],key=lambda r:int(r['packets']))
  ax.plot([int(z['packets'])for z in r],[100*float(z['cross_service_collision_macro'])for z in r],marker='o',label=label,color=col,lw=2)
 ax.set_xticks([4,8,16,30]);ax.set_xlabel('Observed prefix length');ax.set_title({'202501':'January','202504':'April','202505':'May'}[mo]);ax.grid(alpha=.2);ax.set_ylim(0,105)
axs[0].set_ylabel('Rows sharing a prefix with another service (%)')
axs[1].legend(loc='upper right',fontsize=9)
fig.suptitle('Google services share early packet patterns; later packets add distinctions',fontsize=14)
fig.text(.5,-.02,'Equal weight per service; up to 500 rows/service/month. Collision is descriptive, not classifier accuracy.',ha='center',fontsize=10)
fig.tight_layout();save(fig,'prefix_collision')

rr=read('aligned_motif.csv');fig,axs=plt.subplots(1,2,figsize=(11,4.4))
for s,col in zip(['google-authentication','google-calendar','google-www'],colors):
 r=[next(z for z in rr if z['service']==s and z['month']==mo)for mo in ['202501','202504','202505']]
 for ax,key in zip(axs,['following_position_median','following_size_median']):ax.plot([1,4,5],[float(z[key])for z in r],marker='o',label=s,color=col,lw=2)
for ax in axs:ax.set_xticks([1,4,5],['Jan','Apr','May']);ax.grid(alpha=.2)
axs[0].set_ylabel('Next packet position (median)');axs[1].set_ylabel('Next packet SIZE, bytes (median)');axs[1].legend(fontsize=9)
axs[0].set_title('Absolute position shifts');axs[1].set_title('Conditional SIZE remains similar')
fig.suptitle('Align to the short pattern, not only the packet number',fontsize=14)
fig.text(.5,-.025,'Condition: [-613, -121/-137, +31, +50/+54] followed by a forward packet. First match per flow.',ha='center',fontsize=9)
fig.tight_layout();save(fig,'motif_alignment')

rr=[r for r in read('service_summary.csv')if r['month']=='202504'];names=[r['service']for r in rr]
values=np.array([[100*float(r[k])for k in ['M2_recall','M3_recall','embedding_KD_recall','full_stats_recall']]for r in rr])
fig,ax=plt.subplots(figsize=(9,9));im=ax.imshow(values,aspect='auto',vmin=0,vmax=100,cmap='YlGnBu');ax.set_yticks(range(len(names)),names);ax.set_xticks(range(4),['M2 teacher','M3 student','Embedding KD','Full stats student'])
for i in range(len(names)):
 for j in range(4):ax.text(j,i,f'{values[i,j]:.1f}',ha='center',va='center',color='white'if values[i,j]>60 else'#203344',fontsize=10)
ax.set_title('April service recall (%) — mean of 5 matched seeds',pad=15);fig.colorbar(im,ax=ax,shrink=.65,label='Recall (%)')
fig.text(.5,.0,'Per-service support ranges from 62 to 58,866. Recall alone does not describe precision or overall Macro-F1.',ha='center',fontsize=9)
fig.tight_layout();save(fig,'service_recall')

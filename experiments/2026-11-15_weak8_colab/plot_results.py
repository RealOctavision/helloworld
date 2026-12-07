"""Export measured all53 / weak8 comparison on the untouched ORIG-row test."""
from pathlib import Path
import csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
H=Path(__file__).resolve().parent
def main():
    rows=list(csv.DictReader((H/'overall_results.csv').open()));services=list(csv.DictReader((H/'service_results.csv').open()));ci=json.loads((H/'uncertainty.json').read_text())
    tracks=['first30_no_ipt','first30_with_ipt','whole_flow_no_ipt','whole_flow_with_ipt'];labels=['First 30 / no IPT','First 30 / with IPT\n+ packet types (new)','Whole flow / no IPT\n+ header summary (new)','Whole flow / with IPT']
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.grid':True,'grid.alpha':.18,'axes.axisbelow':True})
    fig,axs=plt.subplots(1,2,figsize=(14,6),gridspec_kw={'width_ratios':[1,1.35]})
    ax=axs[0];y=np.arange(4)
    for version,offset,color,label in [('legacy',-.12,'#8694aa','Previous frozen model'),('new',.12,'#147d92','New frozen challenger')]:
        scores=[float(next(r for r in rows if r['cohort']=='natural_confirmation' and r['track']==t and r['version']==version)['macro_f1_pct']) for t in tracks]
        limits=[next(v for v in ci if v['cohort']=='natural_confirmation' and v['track']==t and v['group']=='all53') for t in tracks]
        low=np.array([v[version+'_low95_pct'] for v in limits]);high=np.array([v[version+'_high95_pct'] for v in limits])
        ax.hlines(y+offset,low,high,color=color,lw=2);ax.scatter(scores,y+offset,color=color,s=45,label=label,zorder=3)
        for i,score in enumerate(scores):ax.text(score+.18,i+offset,f'{score:.2f}',va='center',fontsize=9,color=color)
    ax.axvline(90,ls='--',color='#b83a42',lw=1,label='90 target');ax.set_yticks(y,labels);ax.invert_yaxis();ax.set_xlim(80,94);ax.set_xlabel('All 53 classes: Macro-F1 (%)');ax.set_title('All 53 classes (95% capture-day intervals)',loc='left',fontweight='bold',fontsize=12)
    fig.legend(*ax.get_legend_handles_labels(),loc='upper left',bbox_to_anchor=(.02,.92),ncol=3,fontsize=10,frameon=False)
    ax=axs[1];names=['usercentrics','google-imasdk','google-drive','facebook-messenger','google-translate','joinhoney','google-docs','google-fonts'];short=['Usercentrics','Google IMA SDK','Google Drive','Facebook Messenger','Google Translate','Joinhoney','Google Docs','Google Fonts']
    selected=[next(r for r in services if r['cohort']=='natural_confirmation' and r['track']=='whole_flow_with_ipt' and r['service']==s) for s in names]
    a=np.array([float(r['legacy_f1_pct']) for r in selected]);b=np.array([float(r['new_f1_pct']) for r in selected]);y=np.arange(8)
    ax.hlines(y,np.minimum(a,b),np.maximum(a,b),color='#c2cbd5',lw=3);ax.scatter(a,y,color='#8694aa',s=42,zorder=3);ax.scatter(b,y,color='#147d92',s=42,zorder=3)
    for i,(old,new) in enumerate(zip(a,b)):ax.text(max(old,new)+.7,i,f'{old:.1f} → {new:.1f}',va='center',fontsize=9)
    ax.set_yticks(y,[f'{s} (n={int(r["support"]):,})' for s,r in zip(short,selected)]);ax.invert_yaxis();ax.set_xlim(max(0,min(a.min(),b.min())-5),100);ax.set_xlabel('Per-service F1 (%)');ax.set_title('Weak eight: whole-flow / with IPT',loc='left',fontweight='bold',fontsize=12)
    n=next(r['rows'] for r in rows if r['cohort']=='natural_confirmation');fig.suptitle('QUIC metadata classification — held-out ORIG source rows',x=.02,ha='left',fontweight='bold',fontsize=16)
    overlap=json.loads((H/'confirmation_overlap_audit.json').read_text())['natural_confirmation']
    fig.text(.02,.02,f'{int(n):,} rows; all 53 labels retained; models frozen before test. Same collection environment, not an external-network test.\n{overlap["historical_selection_pattern_pct"]:.2f}% share size/direction patterns with historical validation; none with the current supervised-training pool.\nIntervals resample capture days, excluding seed uncertainty. Time tracks were selected separately; their difference is not an IPT-only effect.',fontsize=8.5,color='#475466')
    fig.tight_layout(rect=[0,.13,1,.94]);fig.savefig(H/'results_comparison.png',dpi=180);fig.savefig(H/'results_comparison.pdf');plt.close(fig)
    print('RESULT_FIGURES_WRITTEN')
if __name__=='__main__':main()

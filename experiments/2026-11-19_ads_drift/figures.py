"""Render outcome counts and the strictly forward monthly comparison."""
from shared import *
from deployment import R
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
def run():
    lock=json.loads((P/'final_lock.json').read_text());model=lock['canonical'];test=P/'scores/test'
    after=json.loads((test/(model+'.json')).read_text());old=after['baseline']
    font=Path('/System/Library/Fonts/AppleSDGothicNeo.ttc')
    if font.exists():plt.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
    plt.rcParams['axes.unicode_minus']=False
    fig,(a,b)=plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
    y=np.arange(3);off=.18
    for vals,pos,color,lab in [(old['direction'],y-off,'#a6b5bf','기존'),(after['direction'],y+off,'#245a75','최종')]:
        bars=a.barh(pos,vals,.32,color=color,label=lab);a.bar_label(bars,labels=[f'{v:,}' for v in vals],padding=3,fontsize=9)
    a.set(yticks=y,yticklabels=['Ads → 일반 배경','Google 배경 → Ads','일반 배경 → Ads'],xlabel='잘못 분류한 흐름 수',title='기존 시험에서 반복된 세 가지 혼동')
    a.invert_yaxis();a.set_xlim(0,1.23*max(old['direction']+after['direction']));a.legend(frameon=False)
    strong=json.loads((P/'strong500/results.json').read_text())['natural']
    held=P/'strong500_transfer/natural.json';extra=json.loads(held.read_text()) if held.is_file() else {}
    dates=sorted(strong);ii=np.arange(len(dates));labels=[m[-2:]+'월' for m in dates]
    series=[('기존 미래 시험',-.10,'#245a75',[(m,v['matched']['f1']-v['plain']['f1'],v['matched']['vs_plain_day95']) for m,v in strong.items()])]
    if extra:series.append(('새 패킷 모양 표본',.10,'#a35b23',[(m,q['metrics']['matched']['vs_plain']['delta_pp'][1],q['metrics']['matched']['vs_plain']['day95_pp'][1]) for m,q in extra.items()]))
    for label,off,color,data in series:
        pts=np.array([dates.index(m)+off for m,_,_ in data]);value=np.array([v for _,v,_ in data]);ci=np.array([c for _,_,c in data])
        b.errorbar(pts,value,yerr=np.maximum(0,np.vstack([value-ci[:,0],ci[:,1]-value])),fmt='o',capsize=5,markersize=6,color=color,label=label)
    b.axhline(0,linewidth=.8,color='#555555')
    b.set(xticks=ii,xticklabels=labels,xlim=(-.45,len(ii)-.55),ylabel='단순 업데이트 대비 Macro-F1 변화 (%p)',title='직전 달 500건으로 업데이트한 다음 달 성능')
    b.legend(frameon=False,fontsize=9)
    for ax in (a,b):
        for sp in ('top','right'):ax.spines[sp].set_visible(False)
        ax.set_axisbelow(True)
    b.grid(axis='y',alpha=.2);a.grid(axis='x',alpha=.2)
    fig.savefig(R/'오류와_시간강건성.png',dpi=170);plt.close(fig)
if __name__=='__main__':run()

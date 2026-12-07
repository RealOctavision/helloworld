"""Plot coverage, longitudinal failure and error direction using the actual scoring files."""
from report import read,P,R
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from pathlib import Path
def run():
    font=Path('/System/Library/Fonts/AppleSDGothicNeo.ttc')
    if font.is_file():plt.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
    plt.rcParams['axes.unicode_minus']=False
    got=read('flow_history/test_teacher_guard_results.json')['metrics'];original=read('scores/test/base.json')
    fig,(a,b)=plt.subplots(1,2,figsize=(11.4,4.25),constrained_layout=True);s=np.arange(3);styles=[('#acb9c3','기존 모델',original),('#dd9255','서버 이력 전부 적용',got['unrestricted']),('#174f75','방향별 제한',got['chosen'])]
    for j,(color,name,x) in enumerate(styles):
        vals=x['direction'];bars=a.barh(s+(j-1)*.23,vals,.21,color=color,label=name);a.bar_label(bars,labels=[f'{v:,}' for v in vals],padding=2,fontsize=8)
    a.invert_yaxis();a.set(yticks=s,yticklabels=['Ads → 일반 배경','Google 배경 → Ads','일반 배경 → Ads'],xlim=(0,13000),xlabel='잘못 분류한 흐름 수',title='95%를 넘긴 뒤에도 남는 오분류');a.legend(fontsize=8,loc='lower right',frameon=False)
    dates=['202503','202504','202505'];v=read('flow_history/forward/utc_results.json')
    for m,col,lab in [('base','#798896','단일 흐름'),('host','#174f75','같은 서버의 과거 예측 추가')]:
        vals=[100*v[k]['metrics'][m]['acc'] for k in dates];b.plot(s,vals,color=col,marker='o',linewidth=2,label=lab)
        for i,n in enumerate(vals):b.text(i,n+(.42 if m=='host' else -.8),f'{n:.1f}%',ha='center',color=col,fontsize=9)
    monthly=read('flow_history/forward/monthly_update/results.json')
    updated=[100*monthly[k]['metrics']['matched_rare']['acc'] for k in dates[1:]]
    b.plot(s[1:],updated,color='#956126',marker='s',linewidth=2,label='직전 달 라벨 500건으로 보정 + 이력')
    for i,n in enumerate(updated,1):b.text(i,n+.48,f'{n:.1f}%',ha='center',color='#956126',fontsize=9)
    b.set(xticks=s,xticklabels=['3월','4월','5월'],xlim=(-.3,2.3),ylim=(67,92),ylabel='정확도 (%)',title='과거에 학습하고 미래 월에 평가한 결과');b.legend(frameon=False,loc='lower left',fontsize=8)
    for ax in (a,b):
        for side in ('top','right'):ax.spines[side].set_visible(False)
        ax.set_axisbelow(True)
    b.grid(axis='y',alpha=.15);fig.savefig(R/'서버이력_오분류와_미래성능.png',dpi=170);plt.close(fig)
if __name__=='__main__':run()

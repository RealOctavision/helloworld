"""Draw the paired seed contrasts and teacher-temperature scores for the presentation."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

HERE = Path(__file__).resolve().parent
CAMP = HERE.parent
OUT = CAMP.parents[1] / "reports/2026-11-06_혼합20_최종실험"
FONT = Path("/System/Library/Fonts/AppleSDGothicNeo.ttc")
if FONT.exists():
    font_manager.fontManager.addfont(FONT)
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=FONT).get_name()
plt.rcParams.update({"font.size": 14, "axes.unicode_minus": False,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.spines.bottom": False,
                     "savefig.facecolor": "white", "figure.facecolor": "white"})
COLORS = ("#16676D", "#B65136")
def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))
def save(fig, name):
    fig.savefig(OUT / name, dpi=160, bbox_inches="tight", pad_inches=.32)
    plt.close(fig)
def paired():
    data = read(CAMP / "evaluation/paired_seed.csv")
    labels = ["전체 평균 → 연속 구간  (정답 학습)", "전체 평균 → 연속 구간  (기존 교사 증류)",
              "전체 평균 학생에 기존 교사 증류 추가", "연속 구간 학생에 기존 교사 증류 추가",
              "같은 4천 개 개선 교사와 기존 교사의 차이", "추가 라벨 확장 교사와 기존 교사의 차이"]
    contrasts = ["position_with_CE", "position_with_old_KD", "KD_on_global", "KD_on_position",
                 "strict_vs_original_KD", "expanded_vs_original_KD"]
    fig, axes = plt.subplots(1, 2, figsize=(12,5), sharey=True)
    for ax,month,color in zip(axes, ("202504","202505"), COLORS):
        ax.axvline(0,color="#A9B2B7",lw=1)
        for i,(name,label) in enumerate(zip(contrasts,labels)):
            rows = sorted([r for r in data if r["split"]=="school_full" and r["month"]==month and r["contrast"]==name and r["metric"]=="natural_f1"], key=lambda x:x["seed"])
            assert len(rows)==5
            vals=np.array([float(r["delta_pp"]) for r in rows])
            ax.hlines(i,vals.min(),vals.max(),color="#C9D4D7",lw=2)
            ax.scatter(vals,np.arange(-2,3)*.038+i,s=29,color=color,alpha=.66,edgecolor="white",linewidth=.5,zorder=3)
            ax.plot(vals.mean(),i,"D",color="#192E36",ms=5.7,zorder=4)
            ax.text(4.48,i,f"{vals.mean():+.2f}",va="center",ha="right",size=12,weight="bold")
        ax.set_xlim(-1.8,4.64);ax.set_xticks([-1,0,1,2,3,4]);ax.grid(axis="x",alpha=.16)
        ax.set_title(month[-1]+"월",loc="left",weight="bold",fontsize=18)
        ax.set_yticks(range(6),labels);ax.tick_params(length=0);ax.set_xlabel("일반 Macro-F1 차이 (%p)")
    axes[0].invert_yaxis()
    fig.subplots_adjust(left=.30,right=.98,wspace=.10)
    fig.text(.30,-.04,"원은 개별 학습 시드, 마름모와 오른쪽 값은 5개 시드 평균. 증류 온도 T=1.",size=12,color="#45575E")
    save(fig,"그림1_시드별효과.png")
def teachers():
    rows=read(CAMP/"teachers/temperature_sensitivity/summary.csv")
    fig,axes=plt.subplots(1,2,figsize=(11,4.8),sharey=True)
    sources=[("B_oldKD","기존 M2","#485F83"),("B_strictKD","4천 개 개선","#167E75"),
             ("B_newKD","추가 라벨 확장","#B55232")]
    for ax,month in zip(axes,("202504","202505")):
        for source,label,color in sources:
            values=[]
            for policy in ("fixed_T1","feb_per_seed"):
                row,=[r for r in rows if r["source"]==source and r["month"]==month
                      and r["split"]=="school_full" and r["policy"]==policy]
                values.append(float(row["natural_f1_mean_pct"]))
            ax.plot([0,1],values,marker="o",color=color,lw=2.4,label=label,ms=7)
            ax.text(-.05,values[0],f"{values[0]:.2f}",va="center",ha="right",color=color,size=13)
            ax.text(1.05,values[1],f"{values[1]:.2f}",va="center",ha="left",color=color,size=13)
        ax.set_xlim(-.40,1.41);ax.set_ylim(39.45,42.75);ax.set_yticks([40,41,42])
        ax.set_xticks([0,1],["온도 1 고정","2월에서 온도 선택"])
        ax.tick_params(length=0);ax.grid(axis="y",alpha=.18)
        ax.set_title(month[-1]+"월",loc="left",weight="bold",fontsize=18)
    axes[0].set_ylabel("학생의 일반 Macro-F1 (%)")
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=3,loc="upper center",frameon=False,bbox_to_anchor=(.50,1.04))
    fig.subplots_adjust(top=.80,bottom=.17,wspace=.12)
    fig.text(.10,.01,"학생 49,308개 파라미터 고정. 오른쪽은 교사별·시드별로 2월에서 T=1·2·4 중 선택.",size=12,color="#45575E")
    save(fig,"그림2_교사와온도.png")


def goals():
    rows=read(CAMP/"factorized_control/school_kpi.csv")
    results={}
    for month in ("202504","202505"):
        selected=[r for r in rows if r["split"]=="school_full" and r["month"]==month and r["arm"]=="D_KD"]
        assert len(selected)==5
        gap_key=next(k for k in selected[0] if "gap" in k and "pp" in k)
        results[month]=[float(row[gap_key]) for row in sorted(selected,key=lambda x:int(x["seed"]))]
    fig,ax=plt.subplots(figsize=(10.8,4.3))
    ax.axhspan(-1.5,2.0,color="#E9F3F1");ax.axhline(2.0,ls="--",color="#326865",lw=1.2)
    ax.text(5.62,2.17,"목표 2%p",ha="right",size=12,color="#326865")
    ax.axhline(0,color="#81898D",lw=.65)
    for j,(month,color) in enumerate(zip(results,COLORS)):
        vals=np.array(results[month]);vals=np.append(vals,vals.mean())
        xx=np.arange(6)+(j-.5)*.19
        ax.scatter(xx,vals,s=95,marker="o" if j==0 else "s",color=color,
                   label=month[-1]+"월",edgecolor="white",linewidth=1.1,zorder=4)
        for x,y in zip(xx,vals):
            ax.text(x,y+(.30 if j==0 else -.40),f"{y:.2f}",ha="center",va="center",size=10.5,color=color)
    ax.set_xticks(range(6),["201","202","203","204","205","5시드 평균"])
    ax.set_ylabel("기존 교사 F1 - 압축 학생 F1 (%p)")
    ax.set_xlim(-.55,5.70);ax.set_ylim(-1.65,5.50);ax.tick_params(length=0)
    ax.legend(frameon=False,ncol=2,loc="upper left")
    fig.text(.12,-.035,"연한 영역은 F1 손실 2%p 이내. 5개 학생 모두 파라미터 기준 5배 축소를 충족.",color="#45575E",size=12)
    save(fig,"그림3_원목표시드별판정.png")

def repeat_goals():
    factor=CAMP/"factorized_control"
    values={}
    for row in read(factor/"init_control/full_teacher_continuation/kpi.csv"):
        if row["split"]=="school_full" and row["student"]=="I_KD_50":
            values[row["month"],int(row["seed"]),row["teacher"]]=float(row["gap_pp"])
    for row in read(factor/"new_seed_replication/full_teacher_continuation/readout/kpi.csv"):
        if row["split"]=="full" and row["source"] in ("202504","202505"):
            values[row["source"],int(row["seed"]),row["reference"]]=float(row["gap_pp"])
    if len(values)!=40:
        raise ValueError("Every seed and month needs two teacher comparisons.")
    fig, axes=plt.subplots(1,2,figsize=(11.5,6.3),sharey=True)
    for ax,month in zip(axes,("202504","202505")):
        ax.axvspan(-6.5,2,color="#EDF5F0")
        ax.axvline(2,color="#306259",ls="--",lw=1.3)
        ax.axvline(0,color="#85998E",lw=.8)
        ax.axhline(4.5,color="#899793",ls=":",lw=1)
        for i,seed in enumerate(range(201,211)):
            original=values[month,seed,"M2"]
            continued=values[month,seed,"M2_KD_50"]
            ax.plot([original,continued],[i,i],color="#C3C7C2",lw=2,zorder=2)
            ax.scatter([original],[i],marker="D",s=62,color=COLORS[0],zorder=3,label="원 교사 기준" if i==0 else None)
            ax.scatter([continued],[i],marker="o",s=68,color=COLORS[1],zorder=4,label="추가 학습 교사 기준" if i==0 else None)
        ax.set(xlim=(-5.6,3.6),ylim=(9.7,-.8),yticks=range(10),yticklabels=[str(s) for s in range(201,211)])
        ax.set_title(month[-1]+"월",fontsize=18,loc="left")
        ax.set_xlabel("기준 교사 F1에서 장기 학생 F1을 뺀 값 (%p)",fontsize=12)
        ax.tick_params(length=0)
    axes[0].set_ylabel("훈련 시드")
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="upper right",ncol=2,frameon=False,bbox_to_anchor=(.97,.99),fontsize=12)
    fig.suptitle("같은 학생도 기준 교사에 따라 통과가 갈렸다",x=.06,ha="left",fontsize=19,fontweight="bold")
    fig.text(.065,.015,"왼쪽 연두색은 손실 2%p 이내. 음수는 학생이 앞선 경우다. 점선 위는 원 시드, 아래는 새 시드다.",fontsize=12,color="#52605B")
    fig.tight_layout(rect=(0,.038,1,.91))
    save(fig,"그림4_원시드와_재현시드.png")


if __name__=="__main__":
    paired()
    teachers()
    goals()
    repeat_goals()

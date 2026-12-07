"""Describe original, already-confirmed XS traffic shapes, without training or new holdouts."""
from hcore import *
from collections import defaultdict


def quantile(v,w):
    ix=np.argsort(v,kind="stable")
    c=np.cumsum(w[ix],dtype="f8")
    return v[ix][np.searchsorted(c,c[-1]*np.array([.25,.5,.75]))]


def overlap(a,b,wa,wb,n):
    left=np.bincount(a,weights=wa,minlength=n);right=np.bincount(b,weights=wb,minlength=n)
    return float(np.minimum(left/left.sum(),right/right.sum()).sum())


def main():
    origin=[];shapes=[];shared=[]
    for pop in ("xs_202504","xs_202505"):
        d=load(HERE/f"data/{pop}.npz");y=d["y"];x=d["X"];w=d["weight"].astype("f8")
        active=x[:,1]!=0;packets=active.sum(1);idx=active.argmax(1);assert np.all(idx==0)
        direction=x[:,1,0];size=x[:,2,0];iat=x[:,0]*active
        assert np.all(np.isin(direction,[-1,1]))
        sign_bin=(direction==1).astype("i8")*7
        categorical={"first_signed_size":sign_bin+np.digitize(size,[160,600,1100,1200,1280,1400],right=False),
                     "observed_count":np.digitize(packets,[11,21,30],right=False),
                     "observation_ms":np.digitize(iat.sum(1),[1,10,100,1000,10000],right=False)}
        values=dict(first_bytes=size,first_signed_bytes=size*direction,first_IPT_ms=iat[:,0],n_observed=packets,
                    first5_ms=iat[:,:5].sum(1),first10_ms=iat[:,:10].sum(1),tail20_ms=iat[:,10:].sum(1),
                    all30_ms=iat.sum(1),first10_bytes=(x[:,2,:10]*active[:,:10]).sum(1),
                    tail20_bytes=(x[:,2,10:]*active[:,10:]).sum(1))
        for seed in SEEDS:
            scores=load(HERE/f"data/{pop}_{seed}.npz");np.testing.assert_array_equal(d["id"],scores["id"])
            for model in MODELS:
                raw,_,margin=basics(scores[model]);yes=raw==H;tp=yes&(y==H);fp=yes&(y!=H)
                grou={"H_all":y==H,"H_TP":tp,"H_FN":(~yes)&(y==H),"FP_all":fp,"FP_three":fp&np.isin(y,RIVALS)}
                for c in RIVALS:
                    z=y==c;f=fp&z;label=p.core.CLASSES[c]
                    grou["FP_"+label]=f;grou["ordinary_"+label]=z&(raw==c);grou["all_"+label]=z
                    mass=w[z].sum();neg=w[f].sum();wt=w.sum()
                    a=mass/wt;err=neg/mass
                    assert abs(neg/wt-a*err)<1e-14
                    origin.append(dict(population=pop,model=model,seed=seed,source=label,source_n=int(z.sum()),
                        source_weight=mass,source_fraction=a,fp_raw=int(f.sum()),fp_mass=neg,
                        whole_population_FPs=neg/wt*1e5,within_source_FPs=err*1e5,
                        fp_share=neg/w[fp].sum(),total_n=len(y),total_weight=wt,H_true_n=int((y==H).sum()),
                        H_true_per100k=w[y==H].sum()/wt*1e5,total_FP_n=int(fp.sum()),total_FP_weight=w[fp].sum()))
                for label,sel in grou.items():
                    if not sel.any():continue
                    context=dict(population=pop,model=model,seed=seed,group=label,n=int(sel.sum()),weight=float(w[sel].sum()))
                    for k,v in (values|{"raw_H_vs_best_log_margin":margin}).items():
                        q25,q50,q75=quantile(v[sel],w[sel]);shapes.append(dict(**context,feature=k,q25=q25,q50=q50,q75=q75,
                                                                              mean=np.average(v[sel],weights=w[sel])))
                    for k,v in (("first_dir_plus",direction==1),("first_bytes_1200plus",size>=1200),
                                 ("full_30_positions",packets==30),("first_IPT_zero",iat[:,0]==0)):
                        shapes.append(dict(**context,feature=k,q25="",q50="",q75="",mean=np.average(v[sel],weights=w[sel])))
                    if label.startswith("FP") or label.startswith("all_") or label.startswith("ordinary"):
                        for prop,v in categorical.items():
                            shared.append(dict(**context,reference="H_TP",reference_n=int(tp.sum()),feature=prop,
                                               overlap=overlap(v[tp],v[sel],w[tp],w[sel],int(v.max())+1)))
    table(HERE/"source_prevalence_decomposition.csv",origin);table(HERE/"first_packets_weighted.csv",shapes)
    table(HERE/"first_packets_binned_overlap.csv",shared)
    return origin,shapes,shared


def brief(rs,sh,co):
    lines=["# 같은 흐름에서 확인한 Hangouts 오탐의 출처와 첫 패킷",
      "이 표는 이미 평가한 2025년 4·5월 XS strict의 53종 흐름에서 나왔다. 각 표의 분모·실제 T/F 표적은 동일한 교사 또는 학생의 원 경보다. 서비스 구성을 자연 빈도에 맞추기 위해 해당 행의 역표집확률을 사용했다. 두 시드는 동일 흐름의 반복 모델이므로 구성비 표에서 원 행 수를 두 배 표본으로 해석하지 않는다."]
    def subset(xs,**kw):return [r for r in xs if all(r[k]==v for k,v in kw.items())]
    def box(head,rows):return "\n".join(["| "+" | ".join(head)+" |","| "+" | ".join(["---"]*len(head))+" |",*["| "+" | ".join(map(str,r))+" |" for r in rows]])
    rows=[]
    for pop in ("xs_202504","xs_202505"):
        for m in MODELS:
            for s in RIVALS:
                g=subset(rs,population=pop,model=m,source=p.core.CLASSES[s])
                avg=lambda k:np.mean([r[k] for r in g])
                frac=sum(r["fp_mass"] for r in g)/sum(r["total_FP_weight"] for r in g)
                rows.append((pop,m,p.core.CLASSES[s],f'{100*avg("source_fraction"):.2f}',f'{avg("within_source_FPs"):.1f}',
                             f'{avg("whole_population_FPs"):.1f}',f'{100*frac:.1f}'))
    lines.extend(["## 흔한 서비스라 많이 틀리는지, 그 서비스 자체에서 자주 틀리는지",
      "전체 10만 흐름당 이 출처 오탐은 그 서비스의 실제 출현 비율과, 서비스 내부 10만 흐름당 Hangouts 오탐률의 곱이다. 마지막 열은 해당 구간 모든 Hangouts 오탐에서 이 서비스가 차지하는 몫이다.",
      box(["표본","모델","실제 서비스","트래픽 구성 %","출처 10만당 오탐","전체 10만당 기여","모든 FP 중 %"],rows)])
    rows=[]
    for m in MODELS:
        for groupname in ("H_TP","FP_all","FP_google-www","FP_google-background","FP_youtube","ordinary_google-www","ordinary_google-background","ordinary_youtube"):
            xs=subset(sh,population="xs_202505",model=m,group=groupname,seed=501)
            by={r["feature"]:r for r in xs}
            if not xs:continue
            def form(k):return f'{by[k]["q50"]:.0f} [{by[k]["q25"]:.0f}, {by[k]["q75"]:.0f}]'
            rows.append((m,groupname,xs[0]["n"],f'{100*by["first_dir_plus"]["mean"]:.1f}',form("first_bytes"),
                         form("n_observed"),form("first10_ms"),form("all30_ms")))
    lines.extend(["## 정탐과 오탐이 실제로 공유하는 관찰값",
        "5월 XS 시드 501의 가중 중앙값 [25%, 75%]다. ordinary는 해당 출처를 올바르게 분류한 사례다. 관찰 패킷 수는 최대 30이라 30으로 기록된 흐름의 실제 총길이는 알 수 없다. 시간은 각 유효 위치의 데이터셋 패킷 간격(ms)을 앞 10개 또는 최대 30개까지 더한 값으로 전체 세션 지속시간과 구분한다.",
        box(["모델","실제 그룹","관측 건","첫 방향 +1 %","첫 패킷 B","관찰 패킷 수","앞 10개 ms","최대 30개 ms"],rows)])
    rows=[]
    for m in MODELS:
        for groupname in ("FP_all","FP_google-www","FP_google-background","FP_youtube"):
            ob=subset(co,population="xs_202505",group=groupname,model=m)
            if not ob:continue
            vals=[]
            for key in ("first_signed_size","observed_count","observation_ms"):
                samples=sorted(subset(ob,feature=key),key=lambda r:r["seed"])
                vals.append("/".join(f'{100*r["overlap"]:.1f}' for r in samples))
            rows.append((m,groupname,*vals))
    lines.extend(["## 겹침을 수치로 본 방법",
        "각 TP와 FP 그룹에서 따로 계산한 가중 분포에 대해, 구간별로 작은 비중을 골라 더했다. 100%는 해당 구간별 분포가 같다는 뜻이다. 첫 패킷은 방향을 구분하고 크기 <160, 160–599, 600–1099, 1100–1199, 1200–1279, 1280–1399, 1400 이상으로 나눴다. 관찰 수는 ≤10/11–20/21–29/30, 관찰 ms는 0/1–9/10–99/100–999/1,000–9,999/10,000 이상이다. 5월 시드 501/502의 결과를 같이 적었다.",
        box(["모델","정탐과 비교한 FP","방향·첫 크기 겹침 %","관찰 수 겹침 %","관찰 ms 겹침 %"],rows),
        "이 비교는 모델이 이미 틀린 행과 맞힌 행을 조건으로 한 기술통계다. 메타데이터만 보면 초기 모양이 비슷하고 오탐이 특정 출처에 몰리는 정도는 알 수 있지만, TLS 안의 실제 요청이나 특정 공유 서버가 그 원인인지는 확인되지 않았다. 실제 관측 FP가 한 자릿수인 칸은 특히 불확실하다. 모든 4·5월·시드·그룹의 수와 1·5·10·30패킷 시간, 크기, 점수차는 first_packets_weighted.csv, source_prevalence_decomposition.csv, first_packets_binned_overlap.csv에 있다. 1패킷 시간 열은 첫 패킷의 데이터셋 간격이다."])
    (HERE/"WHY_HANGOUTS.md").write_text("\n\n".join(lines)+"\n")
if __name__=="__main__":brief(*main())

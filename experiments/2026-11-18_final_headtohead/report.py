"""Recompute all scores from row-level predictions and publish the paired comparisons."""
from pathlib import Path
import csv, hashlib, html, json
import numpy as np

H=Path(__file__).resolve().parent
OLD=H.parent/"2026-11-18_report_followup/remote"
BUNDLE=H.parent/"2026-11-15_weak8_colab/model_bundle"
REPORT=H.parents[1]/"reports/2026-11-18_final_headtohead"
REPORT.mkdir(exist_ok=True)
def read(p):return json.loads(p.read_text())
def digest(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def per(c):
    return 2*c.diagonal(axis1=-2,axis2=-1)/np.maximum(c.sum(-1)+c.sum(-2),1)
def printed_bound(value):
    pp=100*value
    return f"{pp:+.3f}" if 0<abs(pp)<.005 else f"{pp:+.2f}"
def table(headers,rows):
    esc=lambda v:html.escape(str(v))
    tr=lambda tag,row:"<tr>"+"".join(f"<{tag}>{esc(v)}</{tag}>" for v in row)+"</tr>"
    return "<div class='table'><table><thead>"+tr("th",headers)+"</thead><tbody>"+"".join(tr("td",r) for r in rows)+"</tbody></table></div>"
def page(title,body):
    style="""*{box-sizing:border-box}body{margin:0;color:#192f37;background:#f5f7f6;font:16px/1.75 -apple-system,BlinkMacSystemFont,'Apple SD Gothic Neo',sans-serif;word-break:keep-all}main{max-width:950px;margin:0 auto;background:white;padding:48px clamp(18px,5vw,58px) 70px}h1{font-size:2rem;letter-spacing:-.04em;line-height:1.3;margin:0 0 20px}h2{font-size:1.38rem;color:#145b56;margin:38px 0 10px;border-top:1px solid #cfdcd8;padding-top:22px}p{margin:10px 0 15px}.table{overflow-x:auto;margin:12px 0}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:.94rem}th,td{text-align:left;padding:8px 12px;border-bottom:1px solid #dce4e1}th{background:#eff5f2}a{color:#17615d}strong{color:#123d38}small{color:#495e60} @media print{main{max-width:none;padding:0}h2{break-after:avoid}tr{break-inside:avoid}}"""
    return f'<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title><style>{style}</style><main><h1>{title}</h1>{body}</main></html>'
def ucd():
    r=read(H/"ucd/results.json");rows=r["runs"];spl=np.load(H/"ucd/splits.npz")
    for row in rows:
        with np.load(H/"ucd"/f'{row["model"]}_seed{row["seed"]}.npz') as pred:
            for part in ("human","script"):
                y=spl["y"][spl[part]]
                cm=np.bincount(5*y+pred[part],minlength=25).reshape(5,5)
                assert np.array_equal(cm,row[part]["confusion"]) and abs(per(cm).mean()-row[part]["f1"])<1e-12
    averages={}
    for name in ["team","flowclip501","flowclip502","flowclip"]:
        subset=[x for x in rows if x["model"].startswith(name)]
        averages[name]=[np.mean([x[k]["f1"] for x in subset])*100 for k in ["human","script"]]
    t=table(["첫 30패킷에서 특징을 뽑은 모델","사람이 사용한 83건","스크립트 150건"],
            [[label,*[f"{v:.2f}%" for v in averages[k]]] for k,label in
             [("team","우리 최종 CNN의 패킷 부분"),("flowclip501","FlowCLIP 팀 구현 · 학습 시드 501"),
              ("flowclip502","FlowCLIP 팀 구현 · 학습 시드 502"),("flowclip","FlowCLIP 팀 구현 · 두 가중치 평균")]])
    b="<h2>UC Davis에서는 사람이 직접 쓴 트래픽이 더 어려웠다</h2>"+t
    b+="<p>두 모델 모두 UC Davis의 다섯 서비스를 분류했다. 공개 학습 파일 6,439건 중 5,795건으로 선형 분류층을 학습하고, 나머지 644건에서 손실이 가장 낮은 시점을 골랐다. 패킷에서 특징을 뽑는 부분은 고정했다. 두 모델에 같은 파일, 같은 패킷 방향, 같은 세 학습 시드와 조기 종료 기준을 적용했다. 시각이 수 마이크로초 되돌아간 학습 파일 9건은 패킷 순서를 보존하고 시각을 앞 패킷 시각까지 올려 사용했다.</p>"
    service=[]
    for i,label in enumerate(r["classes"]):
        scores=[np.mean([per(np.asarray(x["human"]["confusion"]))[i] for x in rows if x["model"].startswith(name)])*100 for name in ["team","flowclip"]]
        service.append([label,*[f"{v:.2f}%" for v in scores],f"{scores[0]-scores[1]:+.2f}%p"])
    b+="<p>사람이 검색한 파일 15건 중 우리 모델은 세 번의 학습에서 평균 11건을 Drive로 분류했다. 반대로 YouTube는 우리 모델이 더 잘 구분했다. FlowCLIP도 어느 가중치에서 출발했는지에 따라 사람 시험 성적이 10%p 넘게 달라졌다.</p>"+table(["사람 시험 · 서비스별 F1","우리 모델","FlowCLIP 팀 구현 평균","우리 모델의 차이"],service)
    if (H/"ucd/overlap_sensitivity.json").exists():
        b+="<p>학습·검증 파일과 크기·방향·시간 간격이 모두 같은 시험 파일은 0건이었다. 시간 간격을 빼면 스크립트 시험에서 한 건의 패턴이 겹친다. 이 파일을 제외한 149건에서도 우리 모델은 98.01%, FlowCLIP 팀 구현 평균은 99.67%였다.</p>"
    b+='<p>FlowCLIP 저자는 사람 시험 82.09%, 스크립트 시험 91.89%를 보고했다. 저자 가중치를 확보하지 못해 직접 비교에는 팀이 논문 방식으로 미리 학습한 가중치 두 개를 사용했다. 팀 구현은 CESNET-QUICEXT-25의 패킷과 도메인 이름으로 배치 128에서 24,000회 학습했다. 저자는 CESNET-QUIC22로 사전학습했다. 위 표의 세 시드는 각 가중치를 고정하고 분류층을 다시 학습한 횟수다. <a href="https://arxiv.org/html/2606.17746v4#S5.SS4">FlowCLIP 원문 표 V</a></p>'
    return b,averages

def build():
    ub,ua=ucd()
    if not (H/"v2/result.json").exists() or not (H/"remote/tree_result.json").exists():
        (REPORT/"UC_Davis.html").write_text(page("UC Davis에서 같은 파일로 두 모델을 비교한 결과",ub))
        return
    fresh=OLD/"fresh";meta=read(fresh/"ready.json")
    classes=read(BUNDLE/"manifest.json")["classes"]
    for k in ["id","y","day","bytes"]:assert digest(fresh/(k+".npy"))==meta["files_sha256"][k]
    y=np.load(fresh/"y.npy").astype("i8");days,day=np.unique(np.load(fresh/"day.npy"),return_inverse=True)
    w=np.load(fresh/"bytes.npy").astype("f8");n=len(y);c=len(classes)
    truth=np.bincount(y,weights=w,minlength=c)/w.sum()
    paths=[OLD/"fresh_results/always.npy",H/"v2/test_predictions.npy",H/"remote/tree_predictions.npy"]
    checks=[read(OLD/"fresh_results/complete.json")["prediction_sha256"]["always"],read(H/"v2/result.json")["predictions_sha256"],read(H/"remote/tree_result.json")["predictions_sha256"]]
    models=["팀 최종 모델","공개 MM-CESNET-v2 미세조정","LightGBM"]
    results=[];cms=[];cs=[]
    for p,check in zip(paths,checks):
        assert digest(p)==check
        pred=np.load(p).astype("i8");assert len(pred)==n and pred.min()>=0 and pred.max()<c
        mat=np.bincount((day*c+y)*c+pred,minlength=len(days)*c*c).reshape(-1,c,c)
        cm=mat.sum(0);cs.append(cm);cms.append(mat)
        results.append(dict(macro_f1=per(cm).mean(),accuracy=cm.trace()/n,
                   bytes_error=np.abs(np.bincount(pred,weights=w,minlength=c)/w.sum()-truth).sum()/2))
    assert abs(results[0]["macro_f1"]-.8980560881203827)<1e-10
    for i,rec in enumerate([read(H/"v2/result.json"),read(H/"remote/tree_result.json")],1):
        assert abs(results[i]["macro_f1"]-rec["macro_f1"])<1e-10
    seed=181126;boot=2000
    rng=np.random.default_rng(seed);diffs=[];service_diffs=[]
    for _ in range(0,boot,25):
        count=rng.multinomial(len(days),np.full(len(days),1/len(days)),size=25)
        vals=[per((count@mat.reshape(len(days),-1)).reshape(-1,c,c)) for mat in cms]
        sampled=np.stack([vals[0]-v for v in vals[1:]],axis=1)
        service_diffs.append(sampled)
        diffs.extend(sampled.mean(-1))
    intervals=np.quantile(np.asarray(diffs),[.025,.975],axis=0).T
    by_class_interval=np.quantile(np.concatenate(service_diffs),[.025,.975],axis=0)
    scores=np.array([per(m) for m in cs])
    body=f"<p><strong>53종 시험에서 팀 모델의 서비스별 F1은 공개 v2보다 {int(np.count_nonzero(scores[0]>scores[1]))}개, LightGBM보다 {int(np.count_nonzero(scores[0]>scores[2]))}개 범주에서 높았다.</strong> UC Davis에서 학습한 다섯 서비스를 구분할 때는 FlowCLIP 팀 구현이 앞섰다. 표의 Macro-F1은 각 서비스의 F1에 같은 비중을 준 평균이다.</p><h2>53종 QUIC 전체 흐름 분류</h2>"
    body+=table(["모델","Macro-F1","정확도","바이트 점유율 오차"],[[name,*[f"{100*r[k]:.2f}%" if k!="bytes_error" else f"{100*r[k]:.2f}%p" for k in ["macro_f1","accuracy","bytes_error"]]] for name,r in zip(models,results)])
    body+="<p>바이트 점유율 오차는 서비스마다 예측한 통신량 비중과 실제 비중이 얼마나 다른지 보여 준다. 서비스별 차이의 절댓값을 더해 2로 나눈 값으로, 낮을수록 좋다.</p><p>수집일 361개에서 중복을 허용해 날짜 361개를 뽑고, 그날의 모든 흐름으로 세 모델을 다시 채점했다. 이 과정을 2,000번 반복했다. 아래 구간은 이번에 학습한 가중치를 고정했을 때의 점수 차이다.</p>"
    body+=table(["우리 모델과 비교한 대상","Macro-F1 차이","수집일 기준 95% 구간"],[[models[i],f'{100*(results[0]["macro_f1"]-results[i]["macro_f1"]):+.2f}%p',f"{100*lo:+.2f} ~ {100*hi:+.2f}%p"] for i,(lo,hi) in enumerate(intervals,1)])
    body+="<p>최종 모델은 처음 338만 8,608건에서 패킷 CNN을 학습한 뒤, 473만 4,409건에서 전체 흐름 통계를 함께 학습했다. 공개 v2에도 두 단계에서 똑같은 미니배치를 같은 순서로 제시했다. LightGBM은 확장된 전체 학습 자료로 240라운드를 학습했다. 두 기준 모델도 보정용 992,158건에서 서비스별 판정 기준을 조정하고, 별도 3,990,508건으로 설정을 골랐다. 마지막에는 이 설정을 고정하고, 팀이 89.81%를 보고했던 시험 자료 2,371,448건을 그대로 채점했다.</p>"
    parity=read(H/"team_parity.json")
    body+=f'<p>팀 점수는 보관한 전체 예측과 정답으로 다시 계산했다. 53종에서 뽑은 {parity["compared"]:,}건은 배포용 모델로 다시 분류했고, {parity["agreement"]:,}건 모두 보관한 예측과 일치했다.</p>'
    body+='<p>팀 모델은 CNN과 XGBoost의 점수를 합친다. 공개 v2는 저자가 배포한 모델의 가중치에서 시작해 출력층의 이름이 일치하는 50개 서비스를 이어받았다. 저자의 전처리를 적용했고, 나머지 세 출력도 함께 학습했다. LightGBM에는 첫 30패킷에서 계산한 특징과 전체 흐름 통계를 모두 주었다. 비교 결과에는 사전학습, 입력 표현, 여러 모델의 결합 효과가 함께 들어 있다. 세 모델이 시험을 치른 곳은 학습과 같은 망이다. <a href="https://cesnet.github.io/cesnet-models/getting_started/">CESNET 공식 모델 안내</a></p>'
    with (REPORT/"서비스별_F1.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.writer(f);writer.writerow(["서비스","시험 흐름 수",*models,"팀-v2 (%p)","팀-LightGBM (%p)",
                     "팀-v2 95% 하한 (%p)","팀-v2 95% 상한 (%p)","팀-LightGBM 95% 하한 (%p)","팀-LightGBM 95% 상한 (%p)"])
        for i,label in enumerate(classes):
            writer.writerow([label,int(cs[0][i].sum()),*[round(s[i]*100,5) for s in scores],
                             *[round((scores[0,i]-s[i])*100,5) for s in scores[1:]],
                             *np.round(by_class_interval[:,:,i].T.ravel()*100,5)])
    for j in [1,2]:
        delta=scores[0]-scores[j]
        body+=f"<h2>{html.escape(models[j])}과 차이가 큰 서비스</h2>"
        ranked=np.argsort(delta);ix=[*ranked[-3:][::-1],*ranked[:3]]
        body+=table(["서비스","시험 흐름 수","우리 모델 F1",models[j]+" F1","차이","차이의 95% 구간 (%p)"],[[classes[i],f"{cs[0][i].sum():,}",f"{scores[0,i]*100:.2f}%",f"{scores[j,i]*100:.2f}%",f"{delta[i]*100:+.2f}%p",f"{printed_bound(by_class_interval[0,j-1,i])} ~ {printed_bound(by_class_interval[1,j-1,i])}"] for i in ix])
    body+="<p>각 서비스의 구간은 해당 서비스 한 개에 대해 계산했다. 표본이 적거나 차이가 작으면 순위가 바뀔 여지가 있으므로 흐름 수와 구간을 함께 읽는 편이 좋다.</p>"
    weak_names=["usercentrics","google-imasdk","google-drive","facebook-messenger","google-translate","joinhoney","google-docs","google-fonts"]
    weak=np.isin(classes,weak_names);assert weak.sum()==8
    groups={name:np.mean(scores[:,ix],axis=1) for name,ix in [("기존에 자주 틀렸던 8종",weak),("나머지 45종",~weak)]}
    body+="<h2>기존에 자주 틀렸던 8개 서비스는 얼마나 나아졌나</h2><p>팀이 앞선 실험에서 정해 둔 8종은 Usercentrics, Google IMA SDK, Drive, Messenger, Translate, JoinHoney, Docs, Fonts다. 같은 53종 시험의 예측에서 이 서비스들의 F1을 따로 평균냈다.</p>"
    body+=table(["서비스 묶음",*models],[[k,*[f"{v*100:.2f}%" for v in vals]] for k,vals in groups.items()])
    body+=ub+'<h2>수치와 실험 기록</h2><p><a href="서비스별_F1.csv">53종 서비스별 점수와 구간</a> · <a href="결과.json">전체 점수와 예측 파일 지문</a></p>'
    evidence="../../experiments/2026-11-18_final_headtohead/"
    body+='<p>'+ ' · '.join(f'<a href="{evidence}{path}">{label}</a>' for label,path in [
        ("최종 학습 흐름 목록의 지문","train/ready.json"),("v2 첫 학습의 배치 순서","v2/base.json"),
        ("v2 추가 학습의 배치 순서","v2/train.json"),("LightGBM 학습 설정","remote/tree_fit.json"),
        ("UC Davis 반복별 혼동행렬","ucd/results.json")])+'</p>'
    (REPORT/"결과.html").write_text(page("같은 자료로 비교한 QUIC 서비스 분류 성능",body))
    (REPORT/"결과.json").write_text(json.dumps(dict(models=models,rows=n,days=len(days),metrics=results,
        team_minus_baselines_day_bootstrap95=intervals.tolist(),replicates=boot,seed=seed,ucd_percent=ua,
        subgroup_macro_f1={k:v.tolist() for k,v in groups.items()},prediction_sha256=checks),ensure_ascii=False,indent=2))
    print(models,results,intervals,flush=True)
if __name__=="__main__":build()

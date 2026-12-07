"""Render measured external results without changing training or selection."""
import csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

H=Path(__file__).resolve().parent
p=json.loads((H/'protocol.json').read_text());s=json.loads((H/'evaluation/summary.json').read_text())
scores=json.loads((H/'evaluation/scores.json').read_text());training=json.loads((H/'training/results.json').read_text())
overall={r['environment']:r for r in s['overall'] if r['subset']=='all'}
services=list(csv.DictReader((H/'evaluation/services.csv').open()))
pooled=[r for r in services if r['environment']=='pooled' and r['subset']=='all']
fig,axes=plt.subplots(1,2,figsize=(11,4.5));colors=['#4878a8','#e69f00']
for ax,labels,rows,title in [(axes[0],['B (n=196)','E (n=109)','Pooled (n=305)'],[overall[x] for x in ['B','E','pooled']],'Held-out environments: Macro-F1'),
                             (axes[1],['Google Play','Instagram','YouTube'],pooled,'Pooled per-app F1')]:
    x=np.arange(3);key='macro_f1' if ax==axes[0] else 'f1'
    for k,a in enumerate(['no_ipt','with_ipt']):
        vals=[100*float(r[f'{a}_{key}']) for r in rows]
        bars=ax.bar(x+(k-.5)*.36,vals,.36,color=colors[k],label=['Without IPT','With IPT'][k])
        ax.bar_label(bars,fmt='%.1f',padding=3,fontsize=9)
    ax.set_xticks(x,labels);ax.set_ylim(0,108);ax.set_ylabel('F1 (%)');ax.set_title(title);ax.spines[['top','right']].set_visible(False)
axes[0].legend(loc='lower left');fig.suptitle('ITC: 3 apps, 29 training connections/app, 2 seeds',fontsize=12)
fig.tight_layout();fig.savefig(H/'comparison.png',dpi=180);plt.close(fig)

def pct(x):return f'{100*float(x):.2f}'
text=['# 외부 데이터 IPT 포함/제외 비교','',
      '2026-11-15. ITC-Net-Blend-60에서 실제 학습·평가를 완료했다. 기존 CESNET 20종 모델의 무적응 전이가 아니라 **외부 3종 앱 과제에서 같은 입력 비교를 재현한 소규모 실험**이다.','',
      '**판단: 제한된 투트랙을 유지한다.** 외부 B에서는 IPT 제외가 높고 E에서는 포함이 소폭 높았다. 합산은 제외 82.11%, 포함 80.98%로 포함−제외 −1.13%p지만, 대응 캡처 구간 [−5.31, +2.24]%p가 0을 포함한다. 사전 기준에 따라 어느 쪽의 일관된 외부 우위도 확정하지 않는다. 기존 CESNET에서 우세했던 포함 모델은 분류 성능 기준선으로, 제외 모델은 시간 민감도·외부 환경 비교군으로 유지한다.','',
      '## 조건','',
      f'- 앱: Google Play Store, Instagram, YouTube. A 환경에서 앱당 {p["train_per_class"]}개, 총 87개 학습. 별도 A 캡처 72개로 모델 선택.',
      '- B 환경 196개, E 환경 109개는 학습과 모델 선택에 사용하지 않았다. 연결을 1초 단위 또는 여러 창으로 잘라 표본 수를 늘리지 않았다.',
      '- 첫 최대 30패킷의 UDP payload 크기·방향 ±1·인접 시간간격(ms)을 사용했다. 10개 미만 연결은 제외하고 짧은 입력은 0 패딩했다. 내용 복호화, IP·포트·도메인·QUIC 버전 입력은 없다.',
      '- 동일 공개 pretrained CNN+새 3종 헤드, 시드 701·702, 군당 2,000 updates, batch64, AdamW 1e-4, 50회 동일 검증. 시작 가중치·표본·배치 순서가 같은 짝이며 제외군은 학습 시작부터 IPT=0.',
      f'- Colab L4에서 새 4회 학습. 적합 시간 합 {sum(r["elapsed_seconds"] for r in training):.1f}초(자료 수집·세션 준비 제외). 선택한 모델을 내려받아 동일 로컬 CPU에서 외부 시험을 평가했다.','',
      '## 전체 성능','',
      '두 시드 점수의 산술평균이다. 예측 앙상블 점수가 아니다. A는 선택에 사용한 검증 성적이므로 독립 시험 성적으로 해석하지 않는다.','',
      '| 평가 집합 | N | 제외 F1 | 포함 F1 | 차이(%p) | 제외 정확도 | 포함 정확도 |','|---|---:|---:|---:|---:|---:|---:|']
for env in ['A_validation','B','E','pooled']:
    r=overall[env];text.append(f'| {env} | {r["n"]} | {pct(r["no_ipt_macro_f1"])}% | {pct(r["with_ipt_macro_f1"])}% | {r["f1_delta_pp"]:+.2f} | {pct(r["no_ipt_accuracy"])}% | {pct(r["with_ipt_accuracy"])}% |')
text+=['','![외부 비교](comparison.png)','','## 앱별 합산 외부 결과','','| 앱 | N | 제외 F1 | 포함 F1 | 차이(%p) | 제외 P/R | 포함 P/R |','|---|---:|---:|---:|---:|---|---|']
for r in pooled:
    text.append(f'| {r["app"]} | {r["support"]} | {pct(r["no_ipt_f1"])}% | {pct(r["with_ipt_f1"])}% | {float(r["f1_delta_pp"]):+.2f} | {pct(r["no_ipt_precision"])}/{pct(r["no_ipt_recall"])} | {pct(r["with_ipt_precision"])}/{pct(r["with_ipt_recall"])} |')
text+=['','P/R은 정밀도/재현율(%)이다. B/E 각각의 앱별 정밀도·재현율·F1은 [전체 CSV](evaluation/services.csv)에 있다.','','## 시드와 불확실성','','| 환경 | 시드701 차이 | 시드702 차이 | 대응 캡처 bootstrap 95% 구간 |','|---|---:|---:|---|']
for env in ['B','E','pooled']:
    deltas=[]
    for seed in p['seeds']:
        pair={r['arm']:r for r in scores if r['seed']==seed and r['environment']==env and r['subset']=='all'}
        deltas.append(100*(pair['with_ipt']['macro_f1']-pair['no_ipt']['macro_f1']))
    lo,hi=s['uncertainty'][env]['delta_pp_interval95'];text.append(f'| {env} | {deltas[0]:+.2f}%p | {deltas[1]:+.2f}%p | [{lo:+.2f}, {hi:+.2f}]%p |')
text+=['','1,000회 대응 bootstrap에서 앱·환경별로 캡처 전체를 재표집했다. 같은 재표집을 두 군·두 시드에 적용했다. 이는 **현재 캡처들에 조건부인 불확실성**이며, 여러 국가·ISP 전체에 대한 신뢰구간이 아니다. 캡처 수와 학습 시드가 적다.','','## 동일 SIZE/DIR 입력 점검','']
for r in s['overall']:
    if r['environment']=='pooled' and r['subset']=='size_dir_unseen':text.append(f'두 학습 시드와 검증의 SIZE/DIR와 같은 입력을 제외한 공통 외부 {r["n"]}개: 제외 F1 {pct(r["no_ipt_macro_f1"])}%, 포함 {pct(r["with_ipt_macro_f1"])}%, 차이 {r["f1_delta_pp"]:+.2f}%p.')
text+=['','## 해석 한계','',
       '- 20개 서비스·앱당 1,000/2,000개 조건을 검증한 것이 아니다. 확보 가능한 독립 연결이 적어 3개 앱·29개 학습의 외부 예비 근거로 둔다.',
       '- ITC 정답은 발생 앱이다. CESNET의 도메인/연결 서비스 라벨과 동일하지 않다. 기존 20종 모델의 외부 정확도를 이 수치로 주장할 수 없다.',
       '- 환경마다 기기·사용자·ISP·위치·앱 버전·QUIC 버전 구성이 함께 바뀐다. Instagram에는 v1과 mvfst가 포함되고 E는 mvfst다. 따라서 순수 네트워크 위치 효과, 또는 IPT만의 인과 효과로 해석할 수 없다.',
       '- Instagram은 두 군·두 시드에서 모두 100%였지만 이 작은 과제의 결과다. 합산 오분류는 Google Play와 YouTube 사이에서 발생했다. 높은 평균으로 모든 앱의 분류 문제가 해결됐다고 해석하지 않는다.',
       '- 포함 모델과 제외 모델 모두 공개 사전학습 출발점을 사용한다. 사전학습 없이 처음부터 학습한 구조에 대한 일반적 결론은 아니다.',
       '- 시험 후 성적을 높이기 위한 재학습이나 설정 변경은 하지 않았다. 이후 이 시험을 보고 수정하면 신규 독립 시험으로 다시 부르지 않는다.','',
       '## 재현 자료','',
       '- [후보 점검·원출처](CANDIDATES.md), [고정 설정](protocol.json), [추출·제외 사유](data/extraction.json), [프로토콜 버전별 표본](data/coverage.json)',
       '- [전체 성능](evaluation/overall.csv), [앱별 성능](evaluation/services.csv), [시드별 성능](evaluation/per_seed.csv), [조건부 불확실성](evaluation/summary.json)',
       '- [실행 검증](evaluation/verification.json): 짝별 초기값·표본·순서·업데이트 일치, 선택 기록, 내려받은 가중치 해시, CPU/GPU 검증 예측 일치, IPT 제외군 불변성, 평가 중 가중치 불변.',
       '- `training/`에 4개 선택 체크포인트와 전체 검증 이력, `evaluation/`에 외부 예측을 보존했다.']
(H/'REPORT.md').write_text('\n'.join(text)+'\n')

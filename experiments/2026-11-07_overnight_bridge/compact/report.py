"""Summarize actual frozen artifacts only. Run after confirmation and again after sensitivity checks."""
import csv
from pathlib import Path
import numpy as np
from shared import HERE,DATA,SEEDS,replay
from selection import MONTHS,TEACHER_PARAMS,timestamp

def records(p):
    with p.open() as f:return list(csv.DictReader(f))


def md_table(cols,rows):
    return ['| '+' | '.join(cols)+' |','| '+' | '.join(['---']*len(cols))+' |',
            *['| '+' | '.join(map(str,row))+' |' for row in rows],'']


def nums(rows,tag,field):
    return '/'.join(f'{float(next(r[field] for r in rows if r["month"]==tag and int(r["seed"])==s)):.2f}' for s in SEEDS)


def matrix(rows,arms,field):
    out=[]
    for a,title in arms:
        subset=[r for r in rows if r['arm']==a]
        out.append([title,int(subset[0]['parameters']),*[nums(subset,k,field) for k in MONTHS]])
    return out


def main():
    lock=replay.read(HERE/'confirm_lock.json')
    ready=replay.read(HERE/'results/receipt.json')
    assert ready['lock_sha256']==replay.sha(HERE/'confirm_lock.json')
    scores=records(HERE/'results/scores.csv')
    raw=[r for r in scores if r['exposure']=='raw']
    mainrow=lock['representative'];tiny=lock['arms']['tiny_representative']
    arms=[('teacher','기존 다월 강한 교사'),('prefix3','기존 다월 3블록 학생'),('prefix2_q1','기존 Q1 2블록 학생'),
          ('prefix2_winner','새 다월 2블록'),('rank227_winner','3블록 반응 압축 ≤227,592'),
          ('rank139_winner','3블록 반응 압축 ≤139,118'),('representative','개발선택 주 compact'),
          ('cnn33','기존 다월 32,956 학생'),('tiny_representative','새 32,528 학생')]
    report=['# 혼합20 · 작은 학생이 강한 교사의 월간 성적을 유지하는가','',
        f'주 compact의 잠근 구조는 **{mainrow["family"]}**, 학습 설정은 **{mainrow["setting"]}**다. '
        f'32,956개 이하 보조 비교에서는 **{tiny["family"]} · {tiny["setting"]}**를 골랐다. '
        '표의 왼쪽/오른쪽은 각각 실제 고정 교사·데이터 시드 301/302다. F1 단위는 %다.','',
        '## 전체 결과','',
        '일반 Macro-F1은 각 서비스의 F1을 똑같이 평균한다. 정밀도를 계산할 때 해당 월의 실제 서비스 구성을 반영한다. '
        'S는 서비스별 추출확률의 역수로 보정한 5월 별도 표본이다.','']
    report+=md_table(['모델','신경망 파라미터(301)','4월','5월','별도 5월 S'],matrix(raw,arms,'natural'))
    report+=['동일 결과를 각 서비스가 똑같이 자주 등장한다고 가정해 다시 계산하면 다음과 같다.','']
    report+=md_table(['모델','신경망 파라미터(301)','4월 균등 F1','5월 균등 F1','S 균등 F1'],matrix(raw,arms,'uniform'))
    report+=['## 5배·2%p의 분모와 판정','',
        '여기서 교사의 신경망 파라미터는 2,547,814개다. 두 인코더, 과제 분류기, 두 시기 읽기층을 배치하고 별도 트리도 함께 사용한다. '
        '이 연구의 5배는 이 신경망 크기를 각 학생 신경망 크기로 나눈 값이다. 중간발표의 5배·2%p 목표는 학교 교사 695,593개와 훈련행 4,000개 조건에서 별도로 판정한다.','']
    kpi=[]
    for m in MONTHS:
        for s in SEEDS:
            r=next(r for r in raw if r['arm']=='representative' and r['month']==m and int(r['seed'])==s)
            kpi.append([m,s,f"{float(r['ratio']):.2f}×",f"{float(r['teacher_gap_pp']):.2f}","통과" if r['both_goals']=='True' else "미달"])
    report+=md_table(['월','시드','신경망 크기 비','교사−학생 %p','동시 판정'],kpi)
    report+=['## 무엇을 바꿔 얻은 차이인가','',
        '1. 동일 Q1 2블록에서 시작해 같은 학습행 '+ '/'.join(str(replay.read(HERE/'training'/f'prefix2_s{s}_ce.json')['train_n']) for s in SEEDS) +'개, 월별 표본질량·강도·학습순서·가중치 이동평균을 사용했다. '
        '정답만 배운 CE와 정답 65%+강한 교사 확률 35%의 KD를 대조했다.',
        '2. 전체를 두 블록으로 잘라내는 방법과, 이미 배운 세 블록 각각의 반응을 축소하는 방법을 대조했다. '
        '각 시드 fit 자료 서비스당 32개, 총 640개의 내부 층 반응만으로 PCA·릿지회귀를 맞춘 뒤 전체 fit에서 CE/KD 했다.',
        '3. 양 시드의 원래 2블록 부모보다 역사월 균등 F1 손실 0.5%p 이내를 우선 보존한 뒤 3월 일반 F1의 두 시드 최저를 최대화했다. '
        '모든 시드에서 교사 손실 ≤2%p면 가장 작은 조건을 우선했다. 시험 후보를 채점하기 전에 코드와 설정을 잠갔다.',
        '4. 기본 계열이 3월 목표를 통과하지 못하면 대표 기본 학생은 고정한 채, 중간 표현의 위치별 반응 512개, 패킷 통계 370개, 기존 로짓 20개를 받는 작은 잔차 읽기층을 학습하도록 정했다. '
        '입력군과 정답/증류를 교차했다. 이 CE조차 상속한 기본 모델의 증류 이력은 보유한다.',
        '5. 32,528개 예산에서는 사전학습 가중치 없이 4차원 패킷크기 임베딩과 370개 통계로 48→40차원 분류기를 새로 학습했다. 이 CE 대조는 과제 교사의 표적과 가중치를 모두 쓰지 않는다.','',
        '동일 횟수·보간율의 직접 대조다. **KD − CE 일반 Macro-F1**가 양수면 같은 학생에서 그 단계에 교사 확률을 추가한 효과가 양수다. 모델별 개발선택 CE/KD 비교와 구분한다.','']
    arms_compare=[(f'{f}_ce_1500_w75',f'{f}_kd_1500_w75',f+' 1500회·75%') for f in ('prefix2','rank227','rank139')]
    if 'residual_both_ce_4000_s100' in lock['arms']:
        arms_compare += [(f'residual_{g}_ce_4000_s100',f'residual_{g}_kd_4000_s100',f'잔차 {g} 4000회') for g in ('phase','tap','both')]
    arms_compare += [('tiny_both_ce_10000','tiny_both_kd_10000','32,528 통계+크기 10000회')]
    diff=[]
    for ce,kd,name in arms_compare:
        out=[]
        for m in MONTHS:
            vs=[]
            for s in SEEDS:
                point=lambda arm:float(next(r['natural'] for r in raw if r['arm']==arm and r['month']==m and int(r['seed'])==s))
                vs.append(f'{point(kd)-point(ce):+.2f}')
            out.append('/'.join(vs))
        diff.append([name,*out])
    report+=md_table(['완전히 맞춘 처리 조건','4월 %p','5월 %p','S %p'],diff)
    sup=[]
    for family in ('rank227','rank139'):
        for s in SEEDS:
            info=replay.read(HERE/'checkpoints'/f'{family}_s{s}_initial.json')
            weakest=min(info['response_energy'],key=info['response_energy'].get)
            sup.append([family,s,info['capacity'],weakest,f"{100*info['response_energy'][weakest]:.1f}%",
                        f"{100*info['calibration_agreement']:.1f}%",f"{info['calibration_rmse']:.2f}"])
    report+=['같은 훈련자료 640행에서 저랭크 초기화 직후 원 3블록의 출력이 얼마나 보존됐는지도 검사했다. 가장 큰 반응 분산 손실은 네 조합 모두 마지막 블록의 지름길인 b2_skip에서 관찰됐다. 이 경로의 보존분산 감소와 초기 분류 손실이 함께 관찰된 사실은, 해당 경로 하나의 인과효과를 따로 측정한 결과와 구분한다.','']
    report+=md_table(['상한','시드','실제 가중치','분산 보존 최저 경로','보존한 분산','원 결정 일치','로짓 RMSE'],sup)
    report+=['## 입력 중복과 날짜 경계','',
        '4월 376,282건, 5월 362,336건, 별도 S 65,270건의 원래 비교행을 보존했다. 두 데이터 시드의 학교/Q1/다월 훈련·개발에 대조해 ID가 일치한 행은 세 평가집합 모두 0건이었다. '
        '정규화 패킷 3×30 전체가 이전 입력과 같은 행은 4월 282건, 5월 346건, S 0건이었다. 모든 비교모델에 같은 제외를 적용했다. '
        '학교 5시드의 최대 1000/class와 rolling origin 701/702의 실제 학습행까지 합친 보수적 마스크는 369/434/0건을 제외했다. '
        '이에 양 끝 UTC 월조건을 교차하면 4월 375,197건, 5월 361,415건이다. 동일망/같은 달의 추가 수집표본과 외부기관은 구분한다.','']
    ex_rows=[]
    for m in MONTHS:
        for e in dict.fromkeys(r['exposure'] for r in scores if r['month']==m):
            ss=[r for r in scores if r['month']==m and r['exposure']==e and r['arm']=='representative']
            ex_rows.append([m,e,ss[0]['n'],nums(ss,m,'natural'),nums(ss,m,'teacher_gap_pp')])
    report+=md_table(['월','마스크','평가행','대표 일반 F1','교사−대표 %p'],ex_rows)
    ci=records(HERE/'results/paired_days.csv')
    report+=['날짜 단위 대응 재표집 2,000회로 동일한 두 모델 시드 평균에 대한 변동 범위를 계산했다. '
        '고정된 두 모델의 성적이 날짜 구성에 얼마나 민감한지를 나타낸다.','']
    report+=md_table(['월','대표−교사 %p 2.5%','97.5%'],[[r['month'],f"{float(r['q025']):.2f}",f"{float(r['q975']):.2f}"] for r in ci if r['contrast']=='representative-minus-teacher'])
    sc=records(HERE/'results/per_seed_day_gap.csv')
    report+=['각 시드에서 2%p 통과 여부는 위 표의 점추정치다. 날짜를 재추출했을 때도 손실 범위를 확보하는지 보려면 별도로 한쪽 95백분위의 상한을 본다.','']
    report+=md_table(['월','시드','교사−학생 날짜재추출 상한 %p','상한도 2 이내'],[[r['month'],r['seed'],f"{float(r['one_sided_q95_pp']):.2f}",r['q95_upper_within_2pp']] for r in sc])
    if (HERE/'deployment/cost.csv').exists():
        bench=records(HERE/'deployment/cost.csv')
        report+=['## 실제 모델 크기와 처리 시간','','CPU 한 스레드에서 같은 256개의 입력을 모델별 순서를 바꾸어 측정했다. '
            '표는 시드 301, 패킷 입력 준비 후 단건 추론이다. 패키지는 별도 가중치 파일 없이 복원한 뒤 256행의 모든 출력확률·최종 결정이 기존 모델과 일치하는지 검사했다. '
            'PyTorch·코드·플랫폼 공용 라이브러리는 크기에서 빼고, 필요한 트리·가중치·정규화·투영은 포함했다.','']
        report+=md_table(['모델','파라미터','패키지 MiB','중앙 ms','p95 ms','교사 대비 단건 속도'],[
            [r['arm'],r['neural_parameters'],f"{int(r['package_bytes'])/2**20:.2f}",f"{float(r['single_p50_ms']):.3f}",
             f"{float(r['single_p95_ms']):.3f}",f"{float(r['single_p50_speedup']):.2f}×"] for r in bench if r['seed']=='301'])
    if (HERE/'deployment/cpu_crossed.csv').exists():
        cross=records(HERE/'deployment/cpu_crossed.csv')
        report+=['처음에 시드 301, 302를 연속 측정했을 때 같은 구조의 지연 차가 2배를 넘었다. 부하 시점에 따른 차이를 줄이기 위해 둘을 같은 라운드에서 무작위 순서로 섞어 512회씩 다시 측정했다. 단일 호출 지연을 비교할 때는 다음 표를 사용한다.','']
        report+=md_table(['시드','모델','단건 p50 ms','p95 ms','교사 대비 속도','batch128 ms/흐름'],[
            [r['seed'],r['arm'],f"{float(r['p50_ms']):.3f}",f"{float(r['p95_ms']):.3f}",f"{float(r['p50_speedup']):.2f}×",f"{float(r['batch128_ms_per_flow']):.3f}"] for r in cross])
    if (HERE/'deployment/operating_latency.csv').exists():
        measured=records(HERE/'deployment/operating_latency.csv');oper=replay.read(HERE/'deployment/operating_receipt.json')
        loads=[x['loadavg'][0] for x in oper['conditions']]
        report+=['## 실물 배포 교사와 학생의 공동 판정 비용','',
                 '확장 교사의 실제 ZIP과 동결한 macro/0.03 보정기를 조합했다. 학생은 시연용 TorchScript를 그대로 읽었다. 두 모델 모두 같은 float32 [1,3,30] 한 건에서 원래 최고점 서비스와 일반 F1용 보정 서비스를 동시에 반환한다. '
                 '네트워크 대기·패킷 변환·CLI JSON 처리는 제외했다. 2025년 3월 개발자료 256행을 두 차례 사용했고 매 입력에서 네 모델·시드 순서를 섞었다. 32회 예열 후 조합별 512회를 쟀다. '
                 f'실행 중 논리 CPU {oper["logical_cpu_count"]}개에서 전체 시스템 1분 평균 부하는 {min(loads):.2f}~{max(loads):.2f}였다. CPU 및 연산 라이브러리는 1스레드다.','']
        report+=md_table(['역할','시드','전체상태 MiB','웜 p50 ms','웜 p95 ms','교사:학생 p50비',
                         '런타임 로딩 ms','모델 초기화 ms','최초 공동 호출 ms'],
                         [[r['role'],r['seed'],f"{int(r['required_state_bytes'])/2**20:.2f}",f"{float(r['p50_ms']):.3f}",
                           f"{float(r['p95_ms']):.3f}",f"{float(r['teacher_student_p50_ratio']):.2f}×",
                           f"{float(r['import_setup_median_ms']):.1f}",f"{float(r['state_load_median_ms']):.1f}",f"{float(r['first_call_median_ms']):.1f}"] for r in measured])
        report+=['초기화는 조합당 새 Python 프로세스 3회 중앙값이고 OS 디스크 캐시는 유지했다. 모든 공동 판정을 별도로 복원한 학습 체크포인트·교사 개발 예측과 대조했다. '
                 '[환경·입력·동결 가중치·검산 기록](deployment/operating_receipt.json) · [초기화 개별 측정](deployment/operating_cold.csv) · [웜 단건 원자료](deployment/operating_raw.json)','']
    if (HERE/'prefix/202505_s302_scores.csv').exists():
        table=[]
        for m in ('202504','202505'):
            for s in SEEDS:
                pp=records(HERE/'prefix'/f'{m}_s{s}_scores.csv')
                row=[m,s]
                for pol in ('full30','first10','first20','by1s_10','by1s_20','by1s_30'):
                    r=next(r for r in pp if r['arm']=='representative' and r['policy']==pol)
                    row.append(f"{float(r['natural']):.2f}")
                table.append(row)
        report+=['## 더 일찍 분류하면 어떻게 바뀌는가','','동일 체크포인트에 보이는 패킷만 제공하고 나머지 모든 채널을 0으로 채웠다. '
            '실시간 제한 없는 first10/20에서 그 수에 못 미친 흐름의 완료는 미리 알 수 없어 별도의 종료 조건이 필요하다. '
            '1초 제한은 첫 패킷부터 누적 IPT ≤1,000ms인 경우만 허용하고 K개 도달/타이머 중 먼저 오는 시점에 응답한다. 첫 1초 지표에 CPU 시간이나 패킷수 달성 대기 시간을 혼동하지 않는다. [CESNET DataZoo features](https://raw.githubusercontent.com/CESNET/cesnet-datazoo/main/docs/features.md)','']
        report+=md_table(['월','시드','원30','10개','20개','10개/1초','20개/1초','30개/1초'],table)
    if (HERE/'early_gate/scores.csv').exists():
        eg=records(HERE/'early_gate/scores.csv')
        gl=replay.read(HERE/'early_gate/locked.json')
        report += [f"10번째·20번째 패킷에서 1위−2위 확률차가 충분할 때만 먼저 응답하는 정책은 49개 사전 문턱 조합 중 {gl['allowed']}개가 개발 조건을 통과했다. "
                   f"선택된 10/20번째 문턱은 {gl['chosen']['t10']}/{gl['chosen']['t20']}다(None은 비활성). "
                   "실제 네트워크에서 측정한 응답시간과 구분하여 패킷 도착시간을 재생했다. 동일 패킷 수의 중복 호출은 재사용한다.",'']
        report+=md_table(['월','시드','정책','일반 F1','모델 호출/흐름','평균 모의 대기 ms','p95 모의 대기 ms'],[
            [r['month'],r['seed'],r['policy'],f"{float(r['natural']):.2f}",f"{float(r['mean_calls']):.2f}",
             f"{float(r['mean_wait_ms']):.1f}",f"{float(r['p95_wait_ms']):.0f}"] for r in eg])
    if (HERE/'restarts/scores.csv').exists():
        cr=records(HERE/'restarts/scores.csv')
        report+=['## 같은 교사에서 최적화 시드만 바꾸면','','학습 데이터·교사·최종 선택 구조를 고정하고 301~305 다섯 시드로 마지막 학습단계를 반복했다. '
            '같은 4·5월/S 행을 쓰는 2×5 조건이다. 교사와 수집처는 원 실험 그대로이며, 이 구간이 설명하는 변동은 마지막 학생 학습단계의 최적화 난수다.','']
        tbl=[]
        for m in MONTHS:
            for s in SEEDS:
                q=[r for r in cr if r['month']==m and int(r['data_teacher_seed'])==s]
                val=[float(r['natural']) for r in q]
                tbl.append([m,s,f"{np.mean(val):.2f}",f"{min(val):.2f}~{max(val):.2f}",sum(r['both_goals']=='True' for r in q)])
        report+=md_table(['월','데이터/교사','최적화 5시드 평균','최저~최고','동시 목표 통과/5'],tbl)
    if (HERE/'dual/scores.csv').exists():
        dual=records(HERE/'dual/scores.csv')
        lock2=replay.read(HERE/'dual/lock.json')['arms']['selected']
        report+=['## 두 인코더를 함께 압축한 조건부 보조 모델','',
            f'두 원 교사의 4블록 내부 반응을 따로 139,118개 이하로 회귀하고 공개/과제 분기를 한 학생으로 합쳤다. 개발에서 {lock2["group"]}/{lock2["mode"]}/{lock2["step"]}를 선택했다. '
            '활성치 전이, 두 분기 표현, 패킷 통계가 모두 들어간 보조 실험이다. 첫 입력 정규화 시도에서 공유 코드의 902차원 가정을 발견했다. 읽기층 학습·검증 전 같은 산식을 2,524차원에 적용해 재개했으며 [수정 영수증](dual/normalization_repair.json)에 남겼다.','']
        report+=md_table(['월','시드','가중치 수','MAC/흐름','일반 F1','교사−학생 %p','동시 목표'],[
            [r['month'],r['seed'],r['nparams'],r['macs'],f"{float(r['natural']):.2f}",f"{float(r['same_seed_teacher_gap']):.2f}",r['both_goals']] for r in dual if r['arm']=='selected'])
    if (HERE/'tiny_recovery/scores.csv').exists():
        tr=records(HERE/'tiny_recovery/scores.csv')
        report+=['## 원 33k 내부에서 읽기층 공간을 확보한 조건부 보조 모델','',
            '기존 32,956 CNN의 8차원 패킷크기 임베딩을 4차원으로 압축하고 마지막 합성곱을 랭크 24로 줄였다. '
            '그 공간에 패킷 통계와 마지막 채널의 3개 위치 구간 반응을 쓰는 읽기층을 추가했다. 이전 모델·교사 지식을 상속한다.','']
        report+=md_table(['월','시드','대표 학습','가중치','일반 F1','기존 33k 대비 %p','새 scratch 32k 대비 %p'],[
            [r['month'],r['seed'],r['setting'],r['parameters'],f"{float(r['natural']):.2f}",f"{float(r['delta_old33_pp']):+.2f}",f"{float(r['delta_scratch32_pp']):+.2f}"] for r in tr if r['arm']=='selected'])
    if (HERE/'conditional_sensitivity.csv').exists():
        tr=[r for r in records(HERE/'conditional_sensitivity.csv') if r['exposure']=='raw' and r['comparison']=='cnn33' and r['arm']=='tiny_recovery']
        report+=['원래 33k와 같은 날짜·같은 흐름을 짝지어 2,000회 날짜 재표집을 했다. 각 시드의 전체 흐름 F1 증가량과 날짜 구성에 따른 95% 구간은 다음과 같다. S는 표집 가중치를 적용했다.','']
        report+=md_table(['월','시드','복구형−원33k %p','날짜 재표집 하한','상한'],[[r['month'],r['seed'],f"{float(r['diff_pp']):+.2f}",f"{float(r['paired_day_q025_pp']):+.2f}",f"{float(r['paired_day_q975_pp']):+.2f}"] for r in tr])
    report+=['## 증거와 범위','',
        '- [모델 복원과 실행 순서](RUN.md), [원 설계](PROTOCOL.md), [절제 연구 발동 규약](ESCALATION.md), [극소형 규약](TINY.md), [초기 종료 선택 규약](EARLY_GATE.md), [최적화 재시작 규약](RESTART.md), [조건부 양쪽 인코더 규약](DUAL_CONDITION.md).',
        '- [모든 후보의 개발 성적](final_dev_ledger.csv), [최종 가중치·설정·입력 해시](confirm_lock.json), [모집단·시드·조건별 점수](results/scores.csv), [서비스별 오류·정밀도·재현율](results/services.csv), [날짜 단위 민감도](results/paired_days.csv).',
        '- [서비스별 교사 정답 보존율·추가 오탐](results/teacher_transfer.csv), [전체 혼동행렬](results/confusions.npz), [원래 행과 이전 학습 노출 감사](audit/ready.json), [모델·시드 무작위 교차 CPU 및 추론 상태 크기](deployment/cpu_crossed.csv), [배포용 비교표](STUDENT_CHOICES.md). 같은 CESNET 망에서의 X월·S 표본 재현이며 독립기관 성적은 별도 연구에 귀속한다.',
        '- 혼합20에는 Hangouts/Meet 라벨이 없다. 그 서비스의 오탐 정밀도·재현율은 해당 라벨이 있는 53개 연구에서 따로 확인해야 한다.',
        f'최종 생성 UTC {timestamp()}','']
    (HERE/'RESULTS.md').write_text('\n'.join(report))


if __name__=='__main__':main()

"""One-page Korean deployment decision table for the completed, development-frozen students."""
import csv
import numpy as np
from shared import HERE,ROOT,replay,save_json
from selection import timestamp
from report import md_table

def rows(p):
    with p.open() as f:return list(csv.DictReader(f))


def main():
    prim=[r for r in rows(HERE/'results/scores.csv') if r['exposure']=='raw']
    choices={
        '기존 다월 교사':('teacher','teacher'), '기존 3블록':('prefix3','prefix3'),
        '위치·통계 2블록':('representative','representative'),
        '원래 초소형':('cnn33','cnn33'),'신규 scratch 초소형':('tiny_representative','tiny_representative')}
    allrows={k:[r for r in prim if r['arm']==arm] for k,(arm,_) in choices.items()}
    # B/M use the sibling lane's exact row-ordered fixed model outputs.
    rep=HERE.parent/'kd/representations'
    published=rows(rep/'results/scores.csv');chosen=replay.read(rep/'lock.json')['selected']
    for display,arm,tag in [('3블록 B','B','B443'),('중간층 읽기 M',chosen,'M461')]:
        group=[]
        for r in published:
            if r['population'] not in ('202504_reference','202505_reference','S_May') or r['arm']!=arm: continue
            m=r['population'].replace('_reference','')
            group.append(dict(month=m,seed=r['source'],parameters=r['nn_parameters'],natural=r['natural'],uniform=r['uniform'],both_goals=r['passes_kpi']))
        assert len(group)==6
        choices[display]=(arm,tag);allrows[display]=group
    support=HERE.parent/'student_support'
    selected=replay.read(support/'lock.json')['selected']
    enriched=[];calibrated=[]
    for month,f in [('202504','202504_reference'),('202505','202505_reference'),('S_May','S_May')]:
        teacher={int(r['seed']):float(r['natural']) for r in allrows['기존 다월 교사'] if r['month']==month}
        for r in rows(support/f'{f}_scores.csv'):
            if r['arm'] not in (selected,selected+'__natural'):continue
            score=100*float(r['natural'])
            record=dict(month=month,seed=r['seed'],parameters=443528,natural=score,uniform=100*float(r['uniform']),
                        both_goals=str(teacher[int(r['seed'])]-score<=2 and 2547814/443528>=5))
            (enriched if r['arm']==selected else calibrated).append(record)
    assert len(enriched)==len(calibrated)==6
    choices['확장 증류 3블록']=('expanded','B443_proxy');allrows['확장 증류 3블록']=enriched
    # The source-of-truth scores for both expanded teachers and S use their joint frozen load path.
    ext=HERE.parent/'teacher/extended/scores.csv'
    policy=HERE.parent/'pair_policy'
    policy_files=[policy/f'{m}_scores.csv' for m in ('202504','202505','may_S')]
    new=[];newer={}
    for month,source in zip(('202504','202505','S_May'),policy_files):
        for r in rows(source):
            if r['role']!='champion' or r['operating']!='raw':continue
            score=100*float(r['natural'])
            new.append(dict(month=month,seed=r['seed'],natural=score,parameters=3130618,both_goals=False))
            newer[(month,int(r['seed']))]=score
    assert len(newer)==6
    choices['추가 학습 교사']=('new_teacher','new_teacher');allrows['추가 학습 교사']=new
    if ext.exists():
        for r in rows(ext):
            if r.get('family')!='champion' or r.get('split') not in ('202504','202505','MayS'):continue
            m=r['split'] if r['split']!='MayS' else 'S_May'
            f=float(r['natural']); f=f*100 if f<=1 else f
            np.testing.assert_allclose(f,newer[(m,int(r['seed']))],atol=.01)
    costs=rows(HERE/'deployment/cpu_crossed.csv') if (HERE/'deployment/cpu_crossed.csv').exists() else None
    cost_fallback=rows(HERE/'deployment/cost.csv')
    for title,name,cpuname in [('두 저랭크 인코더','dual','dual_selected'),('공간 재배분 초소형','tiny_recovery','tiny_recovered')]:
        p=HERE/name/'scores.csv'
        if not p.exists():continue
        raw=[r for r in rows(p) if r['arm']=='selected']
        if name=='tiny_recovery':
            for r in raw:r['both_goals']=str(float(r['teacher_gap_pp'])<=2 and 2547814/int(r['parameters'])>=5)
        else:
            for r in raw:r['parameters']=r['nparams']
        choices[title]=(name,cpuname);allrows[title]=raw
    table=[]
    order=['기존 다월 교사','추가 학습 교사','3블록 B','확장 증류 3블록','중간층 읽기 M','두 저랭크 인코더','위치·통계 2블록','원래 초소형','공간 재배분 초소형','신규 scratch 초소형']
    for name in order:
        if name not in choices: continue
        _model,cname=choices[name]
        rr=allrows[name]
        month=[np.mean([float(r['natural']) for r in rr if r['month']==m]) for m in ('202504','202505','S_May')]
        if cname=='B443_proxy':
            latency='B와 동일 구조¹';size=f"{(support/f'{selected}_301.pt').stat().st_size/2**20:.2f}"
        elif costs:
            obj=[r for r in costs if r['arm']==cname]
            latency='/'.join(f"{float(r['p50_ms']):.3f}" for r in obj)
            size='/'.join(dict.fromkeys(f"{int(r['state_bytes'])/2**20:.2f}" for r in obj))
        else:
            obj=[r for r in cost_fallback if r['arm']==cname]
            latency='/'.join(f"{float(r['single_p50_ms']):.3f}" for r in obj) or '후속 측정'
            size='/'.join(dict.fromkeys(f"{int(r['package_bytes'])/2**20:.2f}" for r in obj)) or '후속 측정'
        cnt=sum(r.get('both_goals')=='True' for r in rr)
        new_pass=None if not newer else sum((newer[(r['month'],int(r['seed']))]-float(r['natural'])<=2 and 3130618/int(r['parameters'])>=5) for r in rr)
        kpi=f'{cnt}/6'+(f' · {new_pass}/6' if new_pass is not None else '')
        table.append([name,f"{int(rr[0]['parameters']):,}",size,latency,*[f'{v:.2f}' for v in month],kpi if cname not in ('teacher','new_teacher') else '기준'])
    page=['# 혼합20 배포용 학생 선택','',
          '두 교사 시드 301·302를 고정하고 4월·5월 및 같은 망의 별도 5월 S에서 평가했다. '
          '일반 Macro-F1은 두 시드 평균(%), 지연은 준비된 PPI 한 건부터 예측까지 각 시드의 중앙값(ms)이다. '
          '통과 횟수는 각 시드·월에서 강한 교사보다 신경망 파라미터가 5배 이상 적고 F1 손실이 2%p 이하였던 조합 수다. 마지막 칸은 원 다월 교사, 추가 학습 교사의 순서다.','']
    page+=md_table(['모델','가중치 수(301)','모델 MiB','CPU ms 301/302','4월','5월','별도 S','5배·2%p 원/새'],table)
    if costs:
        speed=[]
        for label,cpu in [('B','B443'),('M','M461'),('322k','representative'),('원 33k','cnn33'),('복구 32.5k','tiny_recovered')]:
            rr=[r for r in costs if r['arm']==cpu]
            if rr:speed.append(label+' '+ '/'.join(f"{float(r['p50_speedup_vs_new_teacher']):.1f}×" for r in rr))
        page+=['새 교사 대비 단건 속도비(301/302, 높을수록 빠름)는 '+', '.join(speed)+'다.','']
        page+=['비교의 모든 모델과 두 시드를 각 라운드에 섞어 같은 입력 512회·CPU 1스레드로 측정했다. 교사 두 모델은 같은 압축 트리 포맷 ZIP, 학생은 실제 복원한 학습상태 파일이다.','']
    else:
        page+=['지연은 예비 계측이다. 모델과 시드를 모두 섞은 교차 재측정이 끝나면 B/M·새 교사를 포함해 동일 조건의 수치로 갱신한다.','']
    def monthly(group,metric):
        return '/'.join(f"{np.mean([r[metric] for r in group if r['month']==m]):.2f}" for m in ('202504','202505','S_May'))
    paired_files=[support/f'{m}_goals.csv' for m in ('202504_reference','202505_reference','S_May')]
    paired=[r for p in paired_files for r in rows(p) if r['subset']=='all' and r['rule']=='teacher__natural' and r['metric']=='natural']
    assert len(paired)==6
    pass_point=sum(r['goal_point']=='True' for r in paired); pass_day=sum(r['goal_upper_day_ci']=='True' for r in paired)
    page+=['¹ 확장 증류 3블록은 B와 같은 443,528개 구조다. 지연 직접측정은 B 가중치로 했다. 표의 F1은 모두 각 모델의 원래 최고점 판정이다. '
           f'확장 학생에서 과거 개발 자료로 일반 F1을 위해 보정하면 4월/5월/S 일반 F1이 {monthly(enriched,"natural")}에서 {monthly(calibrated,"natural")}가 되고, '
           f'서비스 균등 F1은 {monthly(enriched,"uniform")}에서 {monthly(calibrated,"uniform")}가 된다. '
           f'확장 교사에도 같은 결정보정을 적용한 동시 목표는 일반 F1 점추정 {pass_point}/6, 차이의 날짜 구간 상한 {pass_day}/6이다. '
           '[같은 보정으로 비교한 결과](../student_support/202505_reference_goals.csv) · [443k 시연 모델](../student_support/portable/사용법.md)','',
           '**중간 크기.** 322,108개 위치·통계 2블록은 기존 다월 443,528개 아카이브에서 121,420개(27.4%) 줄였다. '
           '공식 4·5월의 네 시드×월에서 기존 3블록 손실은 0.19~0.33%p, 별도 S는 0.18~0.66%p였다. '
           '443,528개 학생 대비 보존 성과와 강한 교사 대비 2%p 목표는 별개로 판정한다.','']
    operating=HERE/'deployment/operating_latency.csv'
    if operating.exists():
        observed=rows(operating)
        def per_seed(role,field,digits):
            return '/'.join(f"{float(r[field]):.{digits}f}" for r in observed if r['role']==role)
        teacher,student='expanded_teacher','expanded_student'
        page+=[f'**실제 시연 파일의 두 판정.** 같은 입력에서 일반 최고점과 보정 결정을 함께 반환하는 경로를 다시 쟀다. '
               f'교사 p50 {per_seed(teacher,"p50_ms",3)}ms, p95 {per_seed(teacher,"p95_ms",3)}ms이고, '
               f'학생 TorchScript p50 {per_seed(student,"p50_ms",3)}ms, p95 {per_seed(student,"p95_ms",3)}ms다. '
               f'양 시드의 중앙 지연은 {per_seed(student,"teacher_student_p50_ratio",2)}배 빨라졌다. '
               '[실물 파일·웜 지연·새 프로세스 초기화 원표](deployment/operating_latency.csv)','']
    if '두 저랭크 인코더' in choices:
        rr=allrows['두 저랭크 인코더'];gap=np.array([float(r['same_seed_teacher_gap']) for r in rr])
        page+=[f'**두 인코더 압축.** 공개·Q1 두 인코더를 합친 모델은 약 499k로 더 크고 여섯 조합 모두 322k의 F1이 높았다. '
               f'두 인코더의 기존 교사와의 격차는 {gap.min():.2f}~{gap.max():.2f}%p였다. 이 비교에서는 322k를 선택한다.','']
    if '공간 재배분 초소형' in choices:
        rr=allrows['공간 재배분 초소형'];delta=np.array([float(r['delta_old33_pp']) for r in rr])
        advantage=sum(delta>0)
        page+=[f'**33,000개 이하.** 원 CNN에서 임베딩과 마지막 합성곱을 줄이고 위치·통계 읽기층에 다시 배분한 모델은 기존 32,956개 대비 '
               f'{delta.min():+.2f}~{delta.max():+.2f}%p, {advantage}/6 상승이다. '
               '33k 이하에서 F1이 우선이면 복구형, 0.10ms 미만 중앙 지연과 F1을 함께 원하면 원 CNN, 절대 지연이 우선이면 scratch가 맞는다.','']
    else:
        page+=['**33,000개 이하.** 기존 32,956개 CNN이 새 32,528개 scratch 학생보다 여섯 조합 모두 일반 Macro-F1이 높았다.','']
    if (HERE/'early_gate/scores.csv').exists():
        eg=rows(HERE/'early_gate/scores.csv'); cond=rows(HERE/'conditional_prefix.csv') if (HERE/'conditional_prefix.csv').exists() else []
        tbl=[]
        for m in ('202504','202505'):
            for tag in ('fixed_30_or_1s','validation_selected'):
                q=[r for r in eg if r['month']==m and r['policy']==tag]
                mean=lambda k:np.mean([float(r[k]) for r in q])
                tbl.append([m,'322k 30개/1초' if tag.startswith('fixed') else '322k 20개 신뢰종료',f"{mean('natural'):.2f}",
                            f"{mean('mean_wait_ms'):.1f}",f"{mean('mean_calls'):.2f}"])
        page+=['**첫 패킷 후 1초 제한.** 20번째 패킷에서 상위 두 확률 차가 0.90 이상이면 종료하고, 나머지는 30개 또는 1초에서 분류한다. '
               '아래 대기시간은 네트워크 패킷의 누적 도착시간 재생이고, 모델 단건 CPU 비용은 위 표에서 따로 측정했다.','']
        page+=md_table(['월','정책','일반 F1 평균','평균 대기 ms','평균 호출 수'],tbl)
        if cond:
            follow=[]
            for a in dict.fromkeys(r['arm'] for r in cond):
                follow.append(a+' '+ '/'.join(f"{np.mean([float(r['natural']) for r in cond if r['arm']==a and r['month']==m and r['policy']=='by1s_30']):.2f}" for m in ('202504','202505')))
            page+=['동일 고정 30개/1초 조건의 후속 모델 일반 F1(4월/5월)은 '+', '.join(follow)+'이다.','']
    page+=['시드별·서비스별 결과와 날짜 재표집 범위는 [상세 결과](RESULTS.md), 가중치 로딩 예제는 [재현 안내](RUN.md)에 있다. 학교 4,000행·695,593개 교사에서 출발한 중간발표 목표는 그 별도 조건에서 평가한다.','']
    (HERE/'STUDENT_CHOICES.md').write_text('\n'.join(page))
    files=[HERE/'choices.py',HERE/'report.py',HERE/'RESULTS.md',HERE/'STUDENT_CHOICES.md',HERE/'results/scores.csv',
           HERE/'early_gate/scores.csv',HERE/'deployment/cpu_crossed.csv',HERE/'conditional_prefix.csv',HERE/'conditional_sensitivity.csv',
           HERE/'dual/scores.csv',HERE/'tiny_recovery/scores.csv',rep/'results/scores.csv',rep/'lock.json',ext,support/'lock.json',
           operating,HERE/'deployment/operating_receipt.json',*policy_files,*paired_files,
           *[support/f'{m}_scores.csv' for m in ('202504_reference','202505_reference','S_May')]]
    save_json(HERE/'publication.json',dict(utc=timestamp(),new_teacher_joined=bool(newer),
              sources={str(p.relative_to(ROOT)):replay.sha(p) for p in files if p.exists()}))

if __name__=='__main__':main()

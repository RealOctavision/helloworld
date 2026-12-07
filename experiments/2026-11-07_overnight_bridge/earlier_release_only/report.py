from datetime import datetime,timezone
import numpy as np
from sklearn.metrics import f1_score,accuracy_score
from w47_utils import *

def rows(path):
    with path.open() as f:return list(csv.DictReader(f))
def sel(r,**kw):return [v for v in r if all(v[k]==str(a) for k,a in kw.items())]
def pct(rr,k):
    assert len(rr)==2
    return np.mean([100*float(v[k]) for v in rr])
ROLE=[('champion','혼합20 교사'),('expanded_KD','혼합20 KD 학생'),('fusion','53출력 교사'),('student447','53출력 큰 학생')]

def main():
    receipt=load(HERE/'score_receipt.json')
    for p,h in receipt['files'].items():assert sha(HERE/p)==h
    summary=rows(HERE/'summary.csv');svc=rows(HERE/'services.csv');hang=rows(HERE/'hangouts.csv')
    days=rows(HERE/'days.csv');cov=rows(HERE/'cohort_coverage.csv')
    walk=rows(HERE/'crosswalk.csv');aud=load(HERE/'exposure.json');design=load(HERE/'design.json')
    curr=names('all53')
    with np.load(HERE/'design.npz') as d,np.load(HERE/'masks.npz') as mask:
        ids=d['id'];strict=mask['strict'];y20=d['y20'];y53=d['y53']
    checked=0
    for r in sel(summary,view='strict',stratum='both'):
        m=r['role'];s=int(r['seed']);op=r['operating']
        y=y20 if r['task']=='mixed20' else y53
        with np.load(HERE/f'pred_{m}_{s}.npz') as pred:
            ix=pred['rows'];k=strict[ix]&(y[ix]>=0);yy=y[ix][k];yp=pred[op][k];labels=np.unique(yy)
            assert np.array_equal(ids[ix],pred['id'])
            weights=1/np.bincount(yy,minlength=len(names(r['task'])))[yy]
            expected=[f1_score(yy,yp,labels=labels,average='macro',zero_division=0),
                f1_score(yy,yp,labels=labels,average='macro',zero_division=0,sample_weight=weights),accuracy_score(yy,yp)]
            np.testing.assert_allclose(expected,[float(r[j]) for j in ['sample_macro_f1','service_uniform_macro_f1','sample_accuracy']],rtol=1e-10)
            checked+=1
    with np.load(HERE/'confusion.npz') as c:
        for r in sel(summary,stratum='both'):
            key='_'.join(r[k] for k in ['role','seed','operating','view'])
            np.testing.assert_array_equal(c[key+'_both'],c[key+'_old_known20']+c[key+'_old_outside'])
    out=['# CESNET-QUIC22 W47에서 최종 운영 페어를 다시 재생한 결과','',
       '2024~2025년 QUICEXT25에서 학습·선정한 모델을 2022년 11월 21~27일 같은 CESNET 망의 다른 릴리스에 그대로 적용했다. 혼합20은 실제 배포 champion 교사 ZIP와 expanded_KD 443,528개 학생 TorchScript의 seed 301·302다. 배포 파일이 내는 원 판정과 2025년 개발자료로 고정한 공통 자연 보정(macro/0.03)을 모두 확인했다. 53출력 모델은 동결 fusion 교사와 archived student447 큰 학생 seed 501·502다. W47이 기존 프로젝트에서 이미 평가된 점, 공개 W46 사전학습 바로 다음 주라는 점을 함께 고려해야 한다.','',
       '## 비교 분모와 이름 대응','',
       f"원래 W47 표본 200,000행 중 배포 모델의 양방향 조건을 만족한 행은 {design['bidirectional_n']:,}개였다. W47 APP 문자열로 매핑하면 정답을 아는 혼합20은 {design['supported_mixed_rows']:,}개, 53종은 {design['supported_53_rows']:,}개다. 2025년 53종에 없는 W47 APP 이름 {len(design['unmapped_source_labels_present'])}종 {design['unmapped_source_rows']:,}개는 별도로 유지했다. 숫자코드를 그대로 연결하지 않았다. 예를 들어 W47의 14번은 Gmail이고 15번은 YouTube이지만 EXT25의 14번은 YouTube다.",'',
       '|PPI 비노출 표본|모든 입력|혼합20 대상·종수|53 대상·종수|53에 없는 정답|Hangouts 정답|',
       '|---|---:|---:|---:|---:|---:|']
    for r in sel(cov,view='strict'):
        out+=[f"|{r['stratum']}|{int(r['eligible']):,}|{int(r['mixed_mapped']):,} · {r['mixed_classes']}종|{int(r['mapped53']):,} · {r['classes53']}종|{int(r['unmapped53']):,}|{r['hang_truth']}|"]
    out+=['','원래 선정한 20종 층에서 10만 건, 그 밖의 층에서 10만 건을 뽑았다. 이 두 층은 현재 혼합20과 목록이 다르다. 따라서 합친 표본에서의 정밀도·일반 Macro-F1·accuracy를 W47 실제 트래픽의 자연 빈도 성적으로 인용할 수 없다. 원천 saved 44,187,841건 중 시작 날짜 범위 밖 149,826건이 있고, 입력 품질은 순위상 경쟁 가능한 일부만 검사해 층별 적격 모집단 크기를 확정할 수 없다. 원래 층별 점수와 동일 서비스 비중의 점수를 함께 기록했다. 날짜는 원천 TIME_FIRST 문자열 기준이며 시간대를 추정하지 않았다.','',
       '## W47 결과와 2025년 기존 평가 비교','',
       'W47 세 점수는 보수적인 공통 PPI 마스크 뒤 판정한 각 모델의 두 시드 평균이다. 서비스 균등은 관측 서비스가 같은 비중으로 나타나도록 혼동행렬의 실제 정답 행을 정규화한 Macro-F1이다. 두 가지 일반 Macro-F1의 분모 혼합이 다르기 때문에 2025년 XS 참조는 균등 Macro-F1만 표시했다. 같은 CESNET 안에서도 수집 시점·서비스 동작·표집기·도메인 규칙의 차이가 함께 작용할 수 있다.','',
       '|모델·판정|W47 표본 Macro-F1|W47 서비스 균등 Macro-F1|W47 표본 accuracy|동일 모델 2025 XS 4월 / 5월 균등 F1|','|---|---:|---:|---:|---:|']
    comparison=[];bindings={}
    for role,name in ROLE:
        for op in (['raw','natural'] if role in ['champion','expanded_KD'] else ['raw']):
            rr=sel(summary,role=role,operating=op,view='strict',stratum='both')
            ref=[]
            for t in (202504,202505):
                if role=='champion':
                    f=D/f'pair_policy/{t}_scores.csv';old=sel(rows(f),role='champion',operating=op)
                elif role=='expanded_KD':
                    f=D/f'student_support/{t}_reference_scores.csv';old=sel(rows(f),arm='expanded_KD'+('__natural' if op=='natural' else ''))
                else:
                    f=D/'all53/confirmation.csv';old=sel(rows(f),population=f'xs_{t}',model='teacher_fusion' if role=='fusion' else 'student447_archived')
                bindings[str(f.relative_to(ROOT))]=sha(f);ref.append(pct(old,'uniform'))
            a=pct(rr,'sample_macro_f1');b=pct(rr,'service_uniform_macro_f1');c=pct(rr,'sample_accuracy')
            comparison.append(dict(role=role,operating=op,w47_sample_macro_f1_pct=a,w47_uniform_macro_f1_pct=b,w47_accuracy_pct=c,
                april25_uniform_f1_pct=ref[0],may25_uniform_f1_pct=ref[1],w47_minus_may25_uniform_pp=b-ref[1]))
            out+=[f'|{name} {op}|{a:.2f}|{b:.2f}|{c:.2f}|{ref[0]:.2f} / {ref[1]:.2f}|']
    table(HERE/'vintage_comparison.csv',comparison)
    out+=['','W47 원래 두 표본층을 각각 조건부로 계산한 결과다. 각 셀은 관측 서비스에 대한 표본 Macro-F1 / 서비스 균등 Macro-F1 두 시드 평균이다. 일부 층만 선택하면 그 층에 없는 범주로 경보한 행도 원래 모델의 오분류로 포함한다.','',
       '|모델·판정|원 known20 안|원 outside 안|전체(마스크 전) 표본 / 균등|','|---|---:|---:|---:|']
    for role,name in ROLE:
        for op in (['raw','natural'] if role in ['champion','expanded_KD'] else ['raw']):
            text=[name+' '+op]
            for view,g in [('strict','old_known20'),('strict','old_outside'),('deployable','both')]:
                rr=sel(summary,role=role,operating=op,view=view,stratum=g)
                text.append(f"{pct(rr,'sample_macro_f1'):.2f} / {pct(rr,'service_uniform_macro_f1'):.2f}")
            out+=['|'+'|'.join(text)+'|']
    out+=['','## Hangouts 실제 경보 수','',
       'Hangouts는 원래 W47 표본의 바깥 층에 속한다. 매칭된 53종에 한정한 정밀도와, W47 전체에서 공식 APP 문자열이 Hangouts 이외인 모든 경보를 오탐으로 세는 정밀도를 구분한다. 둘 다 해당 표본의 값이다.','',
       '|모델·시드|Hangouts 정답|맞춘 경보|53종 내 모든 H 경보|53종 밖 추가 H 경보|전체 H 경보|정밀도 53내 / 전체|재현율|','|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in sel(hang,view='strict',stratum='both'):
        def display(k):return f"{100*float(r[k]):.2f}" if r[k] else 'NA'
        out += [f"|{r['role']} {r['seed']}|{r['hang_truth']}|{r['tp']}|{r['mapped_alerts']}|{r['unmapped_w47_alerts']}|{r['all_alerts']}|{display('ppv_mapped')} / {display('ppv_all_w47_tags')}|{display('recall')}|"]
    out+=['','다른 월에서 거론한 Google 웹·Google 배경·YouTube가 차지한 W47 오탐 비율도 실제 건수로 확인했다.','',
           '|모델·시드|Google 웹|Google 배경|YouTube|세 서비스 / 전체 오탐|','|---|---:|---:|---:|---:|']
    origins=rows(HERE/'hangouts_origins.csv')
    for r in sel(hang,view='strict',stratum='both'):
        w=sel(origins,role=r['role'],seed=r['seed'],view='strict',stratum='both')
        ct={v['source_service']:int(v['hang_alerts']) for v in w}
        a,b,c=[ct.get(k,0) for k in ['google-www','google-background','youtube']]
        fp=int(r['fp_all_w47_tags']);out+=[f"|{r['role']} {r['seed']}|{a}|{b}|{c}|{a+b+c}/{fp} ({100*(a+b+c)/fp:.1f}%)|"]
    out+=['','## 한 날짜를 빼면 결과가 얼마나 달라지나','',
       '각 날짜를 뺀 6일의 점수를 계산하고 두 고정 시드 평균의 7개 값 중 최솟값과 최댓값을 표시했다. 원래 한 주에 대한 민감도다. 개별 날짜의 표본 크기·관측 서비스 수·점수도 days.csv에 있다.','',
       '|모델·판정|6일 표본 Macro-F1 범위|6일 균등 Macro-F1 범위|6일에 관측한 서비스 수 범위|','|---|---:|---:|---:|']
    for role,name in ROLE:
        for op in (['raw','natural'] if role in ['champion','expanded_KD'] else ['raw']):
            rr=sel(days,view='strict',stratum='both',subset='leave_one_day_out',role=role,operating=op)
            fields=[]
            for key in ['sample_macro_f1','service_uniform_macro_f1']:
                vs=[pct(sel(rr,day=day),key) for day in np.arange(20221121,20221128)]
                fields.append(f'{min(vs):.2f}~{max(vs):.2f}')
            obs=[int(r['observed_classes']) for r in rr];out+=['|'+'|'.join([name+' '+op,*fields,f'{min(obs)}~{max(obs)}'])+'|']
    changed=[r['service'] for r in walk if r['ext25_code']!='' and r['domain_rule']=='changed']
    out+=['','## 출처와 해석','',
       f"면밀히 비교한 2025 XS 전체와 모델 계보 후보 {aud['input_index_rows']:,}행의 정확한 정규화 PPI가 원래 W47 표본 {aud['wide_ppi']:,}행과 일치했다. 두 시드 혼합20 적합·선택 후보군에서 동일 PPI를 가진 W47 행은 {aud['same_family_ppi_rows']['mixed']:,}, 53종 계보에서는 {aud['same_family_ppi_rows']['all53']:,}개였다. 후보군에는 최적화 중 실제 추출하지 않은 예시도 포함될 수 있다. 같은 PPI 자체는 같은 네트워크 연결을 뜻하지 않는다. 서로 다른 식별자 공간에서 우연히 숫자가 일치한 광역 인덱스 행 {aud['wide_numeric_id_hits']:,}개는 이를 이유로 제외하지 않았다.",'',
       '53종의 공식 태그 문자열은 모두 일치했고 하나의 W47 코드가 두 이름에 대응되는 사례는 0건이다. 그러나 공식 서비스맵의 도메인 집합이 달라진 태그는 '+', '.join(changed)+'이다. default-background의 직접 대응 도메인 목록은 제공되지 않는다. 그 밖에 명시된 47종은 비교한 도메인 문자열 집합이 같았다. 이 결과만으로 이름이 같은 서비스의 실제 의미가 연도 간 완전히 같다고 결론 내릴 수 없다.','',
       'W46 공개 가중치는 바로 전주의 2022 자료로 학습했다. W46 사전학습 행의 PPI·ID를 받아 확인할 수 없고, W47은 10월 시점에 실제 프로젝트가 이미 평가했다. 이전 혼합20 cross_vintage 실험에서도 이 표본을 사용했다. 따라서 시간상 미래 2025 배포 견고성, 새로운 연구망으로의 독립 재현, 새 SOTA의 증거로 해석할 수 없다.','',
       '재현 근거는 lock.json(아카이브/원천 추출본과 실제 모델·보정 파일 SHA), crosswalk.csv(W47 공식 태그·각 층 지원과 두 연도 도메인 차이), exposure_sources.csv 및 exposure.json(중복), summary.csv와 services.csv(시드와 정답·경보·혼동), hangouts.csv 및 hangouts_origins.csv(경보 출처), unsupported_53_outputs.csv(미지원 W47 정답의 강제 출력), days.csv(7일 및 날짜 제외), paired_models.csv(교사−학생 격차), vintage_comparison.csv(이미 저장된 2025 XS 참조)에 있다. 원천 날짜의 시간대 표기는 SCHEMA_NOTE.md에 정정했다.','']
    if (HERE/'definition_receipt.json').exists():
        out+=['','후속 질문에서 도메인 표기가 바뀐 다섯 서비스를 평균 대상에서만 제외했다. 53출력과 모든 정밀도 분모를 유지해도 나머지 48종은 W47에서 2025년 5월보다 교사 균등 F1 −28.29%p, 큰 학생 −35.59%p였다. 공식 문자열 규칙이 같다고 확인된 47종에서도 각각 −27.70, −35.10%p였다. [5종의 규칙 변경 방향과 48·47종 민감도](DOMAIN_RULES.md)','']
    (HERE/'RESULTS.md').write_text('\n'.join(out))
    dump(HERE/'verification.json',dict(verified_utc=datetime.now(timezone.utc).isoformat(),all_model_seed_operating_cells_rechecked=checked,
        exact_stratum_confusions_sum=True,source_sha=sha(SOURCE),lock_sha=sha(HERE/'lock.json'),summary_sha=sha(HERE/'score_receipt.json'),
        w47_source_timezone_correction_sha=sha(HERE/'SCHEMA_NOTE.md'),reference_metric_files=bindings,comparison=sha(HERE/'vintage_comparison.csv')))
    print('Verified and reported',checked,'model-policy cells.',flush=True)

if __name__=='__main__':main()

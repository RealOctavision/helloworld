"""Final frozen-test tables, plots and Korean report; no model selection."""
import csv
from datetime import datetime,timezone
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from core import *


def write_csv(path,rows):
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|',
        *['| '+' | '.join(map(str,r))+' |' for r in rows]])


def selection_score(name):
    folder=HERE/'full_selection'/name
    if (folder/'selection.json').exists():
        scores=[json.loads((folder/'selection.json').read_text())['selected']['macro_f1']]
        if (folder/'length_selection.json').exists():scores.append(json.loads((folder/'length_selection.json').read_text())['selected']['macro_f1'])
        return f'{100*max(scores):.2f} (전체)'
    run=HERE/'runs'/name
    if (run/'complete.json').exists():
        r=json.loads((run/'best_metrics.json').read_text())
        return f'{100*r["corrected"]["macro_f1"]:.2f} (probe)'
    return '미완료/미실행'


def main():
    fr=json.loads((HERE/'frozen_selection.json').read_text());meta=json.loads((DATA/'manifest.json').read_text())
    names=meta['classes'];results={};overview=[];all_service_rows=[];all_subset_rows=[]
    for rec in fr['candidates']:
        n=rec['run'];folder=HERE/'full_test'/n
        if not (folder/'evaluation.json').exists():continue
        ev=json.loads((folder/'evaluation.json').read_text())
        assert ev['checkpoint_sha256']==rec['checkpoint_sha256'] and ev['bias_sha256']==rec['bias_sha256']
        result=json.loads((folder/'metrics.json').read_text());results[n]=result
        cfg=json.loads((Path(rec['run_path'])/'protocol.json').read_text());r=result['overall']
        for filename,target in [('services.csv',all_service_rows),('overall.csv',all_subset_rows)]:
            with (folder/filename).open() as f:
                target.extend(dict(run=n,arm=cfg['arm'],decision=rec['decision'],**row) for row in csv.DictReader(f))
        best=json.loads((Path(rec['run_path'])/'best_metrics.json').read_text())
        overview.append(dict(run=n,arm=cfg['arm'],architecture=cfg.get('architecture','cnn'),
            train_rows=cfg.get('train_rows','ensemble'),cap=cfg.get('cap','ensemble'),updates=cfg.get('steps','ensemble'),
            selected_step=best.get('step','component checkpoints'),
            seed=cfg.get('seed','ensemble'),parameters=cfg.get('parameters',''),decision=rec['decision'],
            selection_macro_f1_pct=100*rec['selection_macro_f1'],test_macro_f1_pct=100*r['macro_f1'],
            test_accuracy_pct=100*r['accuracy'],test_macro_recall_pct=100*r['macro_recall'],rows=r['rows']))
    no=fr['primary']['no_ipt'];with_=fr['primary']['with_ipt'];tracks=[no,with_]
    assert all(n in results for n in tracks)
    out=HERE/'final_results';out.mkdir(exist_ok=True);write_csv(out/'all_test_models.csv',overview)
    write_csv(out/'all_test_services.csv',all_service_rows);write_csv(out/'all_test_subsets.csv',all_subset_rows)
    services=[];months=[]
    for subset in ['all',*results[no]['by_month']]:
        rr=[results[n]['overall'] if subset=='all' else results[n]['by_month'][subset] for n in tracks]
        assert rr[0]['support']==rr[1]['support']
        for c,name in enumerate(names):
            row=dict(subset=subset,service=name,support=rr[0]['support'][c])
            for tag,r in zip(['no_ipt','with_ipt'],rr):
                for field in ['precision','recall','f1']:row[f'{tag}_{field}_pct']=100*r[field][c]
                base_name=f'base_{tag}_s815'
                if base_name in results:
                    base=results[base_name]['overall'] if subset=='all' else results[base_name]['by_month'][subset]
                    row[f'base_{tag}_f1_pct']=100*base['f1'][c]
                    row[f'{tag}_gain_vs_base_pp']=100*(r['f1'][c]-base['f1'][c])
            row['with_minus_no_f1_pp']=100*(rr[1]['f1'][c]-rr[0]['f1'][c]);services.append(row)
        if subset!='all':
            months.append(dict(month=subset,rows=rr[0]['rows'],supported_classes=sum(s>0 for s in rr[0]['support']),
                no_ipt_macro_f1_53_pct=100*rr[0]['macro_f1'],with_ipt_macro_f1_53_pct=100*rr[1]['macro_f1'],
                no_ipt_supported_macro_f1_pct=100*rr[0]['supported_macro_f1'],with_ipt_supported_macro_f1_pct=100*rr[1]['supported_macro_f1'],
                no_ipt_accuracy_pct=100*rr[0]['accuracy'],with_ipt_accuracy_pct=100*rr[1]['accuracy']))
    write_csv(out/'services_comparison.csv',services);write_csv(out/'months_comparison.csv',months)
    confusions=[]
    for tag,n in fr['primary'].items():
        cm=np.asarray(results[n]['overall']['confusion']);errors=cm.copy();np.fill_diagonal(errors,0)
        for c,name in enumerate(names):
            for direction,counts in [('missed_as',errors[c]),('false_positive_from',errors[:,c])]:
                total=int(counts.sum())
                for other in np.argsort(-counts,kind='stable')[:3]:
                    if counts[other]:confusions.append(dict(track=tag,service=name,direction=direction,
                        other_service=names[other],rows=int(counts[other]),share_of_this_error_type_pct=100*counts[other]/total))
    write_csv(out/'service_confusions.csv',confusions)
    stress=[];stress_services=[]
    for suite,prefix in [('base','stress_test'),('measurement','stress_test_measurement')]:
        folders=[HERE/prefix/n for n in tracks]
        if not all((f/'summary.json').exists() for f in folders):continue
        summaries=[json.loads((f/'summary.json').read_text()) for f in folders]
        assert [r['condition'] for r in summaries[0]['results']]==[r['condition'] for r in summaries[1]['results']]
        for aa,bb in zip(summaries[0]['results'],summaries[1]['results']):
            condition=aa['condition'];stress.append(dict(suite=suite,condition=condition,
                no_ipt_macro_f1_pct=100*aa['macro_f1'],with_ipt_macro_f1_pct=100*bb['macro_f1'],
                no_ipt_delta_pp=aa['delta_pp'],with_ipt_delta_pp=bb['delta_pp']))
            ms=[json.loads((f/condition/'metrics.json').read_text()) for f in folders]
            for subset in ['all',*ms[0]['by_month']]:
                rr=[m['overall'] if subset=='all' else m['by_month'][subset] for m in ms]
                assert rr[0]['support']==rr[1]['support']
                for c,name in enumerate(names):
                    row=dict(suite=suite,condition=condition,subset=subset,service=name,support=rr[0]['support'][c])
                    for tag,r in zip(['no_ipt','with_ipt'],rr):
                        for field in ['precision','recall','f1']:row[f'{tag}_{field}_pct']=100*r[field][c]
                    stress_services.append(row)
    if stress:
        write_csv(out/'stress_comparison.csv',stress);write_csv(out/'stress_services_comparison.csv',stress_services)
    clean_gap=100*(results[with_]['overall']['macro_f1']-results[no]['overall']['macro_f1'])
    worst=min(stress,key=lambda r:r['with_ipt_macro_f1_pct']) if stress else None
    recommendation=(f'이번 시험분포에서 시간 포함의 정상 입력 이득은{clean_gap:.2f}%p다. '
        f'시간 포함의 가장 낮은 합성 교란 결과는{worst["suite"]}/{worst["condition"]}에서{worst["with_ipt_macro_f1_pct"]:.2f}%였다. '
        '시간값의 배율·측정 조건이 불확실한 경우를 위한 기준선으로 시간 제외 트랙을 유지하고, '
        '시간 포함 트랙은 해당 환경에서 검증한 뒤 정상 성능의 추가 이득을 활용하는 선택지로 둔다. '
        '추론 코드의 기본값도 시간 제외다. 이 판단은 시간채널에 관한 실험 결과이며, '
        '새 네트워크에서 크기·방향·서비스 구성까지 달라질 때의 성능은 별도 검증이 필요하다.') if worst else ''
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(figsize=(10,4.8));xx=np.arange(len(months))
    for tag,label in [('no_ipt','No IPT'),('with_ipt','With IPT')]:ax.plot(xx,[r[f'{tag}_macro_f1_53_pct'] for r in months],'o-',label=label)
    ax.axhline(80,color='gray',ls='--',lw=1,label='80% target')
    ax.set_xticks(xx,[str(r['month'])[:4]+'-'+str(r['month'])[4:] for r in months],rotation=45)
    ax.set_ylabel('Macro-F1 over fixed 53 classes (%)');ax.set_title('Frozen test: all-month mixed training, test grouped by month')
    ax.legend();ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(out/'monthly_f1.png',dpi=180);plt.close(fig)
    values=np.array([results[n]['overall']['f1'] for n in tracks]).T*100;order=np.argsort(values[:,0])
    fig,ax=plt.subplots(figsize=(7.2,14.5));im=ax.imshow(values[order],aspect='auto',vmin=0,vmax=100,cmap='YlGnBu')
    ax.set_xticks([0,1],['No IPT','With IPT']);ax.set_yticks(np.arange(53),[names[c] for c in order])
    for i,c in enumerate(order):
        for j in range(2):ax.text(j,i,f'{values[c,j]:.1f}',ha='center',va='center',fontsize=8,color='white' if values[c,j]>70 else 'black')
    ax.set_title('Frozen test: service F1 (%)');fig.colorbar(im,ax=ax,fraction=.04,pad=.04)
    fig.tight_layout();fig.savefig(out/'service_f1.png',dpi=160);plt.close(fig)
    headline=[]
    labels={'no_ipt':'시간 제외 · 주모델','with_ipt':'시간 포함 · 주모델',
        'single_no_ipt':'시간 제외 · 단일 CNN','single_with_ipt':'시간 포함 · 단일 CNN'}
    for track,n in {**fr['primary'],**fr.get('singles',{})}.items():
        r=results[n]['overall'];headline.append([labels[track],f'{100*r["macro_f1"]:.2f}',f'{100*r["accuracy"]:.2f}'])
    achieved=[labels[tag] for tag,n in fr['primary'].items() if results[n]['overall']['macro_f1']>=.8]
    target_note=('두 트랙 모두 전체 일반 Macro-F1 80% 목표를 넘었다.' if len(achieved)==2 else
        ('전체80% 목표를 넘긴 구성: '+', '.join(achieved)+'.' if achieved else '이번 최종 구성은 전체80% 목표에 미달했다.'))
    components=[]
    for track,n in fr['primary'].items():
        rec=next(r for r in fr['candidates'] if r['run']==n)
        cfg=json.loads((Path(rec['run_path'])/'protocol.json').read_text())
        if cfg.get('architecture')=='ensemble':
            for weight,member in zip(cfg['weights'],cfg['members']):
                pc=json.loads((HERE/'runs'/member['run']/'protocol.json').read_text())
                best=json.loads((HERE/'runs'/member['run']/'best_metrics.json').read_text())
                components.append([track,member['run'],weight,pc['train_rows'],pc['steps'],best['step']])
        else:
            best=json.loads((Path(rec['run_path'])/'best_metrics.json').read_text())
            components.append([track,n,1.0,cfg['train_rows'],cfg['steps'],best['step']])
    first3=[]
    for prefix,label in [('base','기본 CNN'),('mlp','MLP 읽기층'),('position','3구간 위치 읽기층'),('random','무작위 교체 대조'),('hard','Hard-negative 교체')]:
        row=[label]
        for arm in ['no_ipt','with_ipt']:
            n=f'{prefix}_{arm}_s815';sel=HERE/'full_selection'/n
            if n in results:score=results[n]['overall']['macro_f1'];cohort='test'
            else:
                scores=[json.loads((sel/'selection.json').read_text())['selected']['macro_f1']]
                if (sel/'length_selection.json').exists():scores.append(json.loads((sel/'length_selection.json').read_text())['selected']['macro_f1'])
                score=max(scores);cohort='selection'
            row.append(f'{100*score:.2f} ({cohort})')
        first3.append(row)
    ca=json.loads((HERE/'calibration_ablation_test/summary.json').read_text())['rows']
    calibration_rows=[]
    for variant,label in [('raw_argmax','보정 없음'),('training_prior','train prior 보정'),('selected_decision','선택한 class/길이 보정')]:
        calibration_rows.append([label,*[f"{next(r['macro_f1_pct'] for r in ca if r['run']==f'base_{arm}_s815' and r['variant']==variant):.2f}" for arm in ['no_ipt','with_ipt']]])
    weak=sorted([r for r in services if r['subset']=='all'],key=lambda r:r['with_ipt_f1_pct'])[:8]
    controls=[]
    for stem,label in [('medium10k','LR1e-4 · BN고정 · linear'),('public_frozenbn_lr5_medium10k','LR5e-4 · BN고정 · linear'),
                       ('public_trainbn_medium10k','LR5e-4 · BN적응 · linear'),('public_trainbn_mlp_medium10k','LR5e-4 · BN적응 · MLP')]:
        row=[label]
        for arm in ['no_ipt','with_ipt']:
            folder=HERE/'full_selection'/f'{stem}_{arm}_s815'
            score=json.loads((folder/'selection.json').read_text())['selected']['macro_f1']
            if (folder/'length_selection.json').exists():score=max(score,json.loads((folder/'length_selection.json').read_text())['selected']['macro_f1'])
            row.append(f'{100*score:.2f}')
        controls.append(row)
    uncertainty=[];cost=[]
    families=[]
    for stem,label,budget in [
        ('scratchcnn_medium10k','새 초기화 CNN','1만 cap /24k update'),
        ('scratchcnn_medium30k','새 초기화 CNN 확대','3만 cap /48k update'),
        ('public_trainbn_medium30k','공개 초기화 CNN 확대','3만 cap /48k update'),
        ('public_trainbn_mlp_medium30k','공개 초기화 CNN+MLP 확대','3만 cap /48k update'),
        ('graph_medium10k','방향 관계 Graph','1만 cap /24k update'),
        ('transformer_medium10k','작은 Transformer','1만 cap /18k update'),
        ('packetmlp_medium10k','위치별 PacketMLP','1만 cap /24k update'),
        ('tree_xs2000','LightGBM','XS 2000 cap')]:
        families.append([label,budget,selection_score(stem+'_no_ipt_s815'),selection_score(stem+'_with_ipt_s815')])
    sampling=[]
    for stem,label in [('scratchcnn_divrandom10k','월·클래스 수를 맞춘 무작위'),('scratchcnn_diverse10k','입력 패턴 다양성 우선')]:
        sampling.append([label,selection_score(stem+'_no_ipt_s815'),selection_score(stem+'_with_ipt_s815')])
    expanded_test=[]
    for stem,label in [('scratchcnn_medium30k','새 초기화 · 선형층'),('public_trainbn_medium30k','공개 초기화 · 선형층'),('public_trainbn_mlp_medium30k','공개 초기화 · MLP층')]:
        pair=[stem+'_'+arm+'_s815' for arm in ['no_ipt','with_ipt']]
        if all(n in results for n in pair):expanded_test.append([label,*[f"{100*results[n]['overall']['macro_f1']:.2f}" for n in pair]])
    seeds=[[seed,selection_score(f'scratchcnn_medium10k_no_ipt_s{seed}'),selection_score(f'scratchcnn_medium10k_with_ipt_s{seed}')] for seed in [815,816]]
    time_rows=[]
    for n,label in [('scratchcnn_medium10k_with_ipt_s815','원래 IPT'),('scratchcnn_relative_medium10k_with_ipt_s815','상대 IPT'),('scratchcnn_timeaug_medium10k_with_ipt_s815','학습 중 배율 증강')]:
        f=HERE/'stress_selection_probe'/n/'summary.json'
        if not f.exists():continue
        rr={r['condition']:r for r in json.loads(f.read_text())['results']}
        time_rows.append([label,*[f"{100*rr[c]['macro_f1']:.2f}" for c in ['clean','scale0.25','scale4','packet_lognormal1']]])
    if (HERE/'final_uncertainty.json').exists():
        uu=json.loads((HERE/'final_uncertainty.json').read_text())
        for tag,n in fr['primary'].items():
            rr=next(r for r in uu['rows'] if r['run']==n)
            uncertainty.append([tag,f"{rr['macro_f1_pct']:.2f}",
                ' ~ '.join(f'{v:.2f}' for v in rr['input_group_ci95_pct']),
                ' ~ '.join(f'{v:.2f}' for v in rr['day_ci95_pct'])])
    for device in ['cpu','mps']:
        f=HERE/f'profile_{device}.json'
        if not f.exists():continue
        pp=json.loads(f.read_text())['rows']
        for tag in fr['primary']:
            one=next(r for r in pp if r['track']==tag and r['batch_size']==1)
            many=next(r for r in pp if r['track']==tag and r['batch_size']==256)
            cost.append([tag,device,f"{one['parameters']:,}",f"{one['checkpoint_bytes']/1024**2:.2f}",
                f"{one['end_to_end_p50_ms']:.3f}",f"{many['flows_per_second']:,.0f}"])
    report=f'''# 로컬 실험 결과 — 50서비스 + 3배경

작성: {datetime.now(timezone.utc).isoformat()}. 최종 테스트 전에 후보와 판정 보정을 `frozen_selection.json`에 고정했다. 아래는 자연 빈도 테스트 **{results[no]['overall']['rows']:,}개에서 53개 클래스 F1을 그대로 평균한 일반 Macro-F1**이다.

{target_note}

{table(['구성','일반 Macro-F1(%)','정확도(%)'],headline)}

두 기본 트랙은 selection 성능과 합성 시간 교란 결과를 보고 고른 실용 구성이다. 다른 구성의 최종 차이 전체를 시간간격 하나의 인과 효과로 해석하지 않는다. 동일 조건 시간 유무 단일 CNN 쌍을 함께 기록했다. 최종 테스트를 보고 모델/가중치를 다시 고르지 않았다.

고정 당시 선택 근거: {fr['reason']}

최종 결합은 각 모델의53차원 출력 점수를 아래 고정 비율로 더하고, calibration에서 학습한 판정 편향을 더한 뒤 가장 큰 클래스를 고른다. 길이 조건 보정을 선택한 경우 길이는 **관측한 첫30패킷 안의 유효 패킷 수**이며 전체 흐름 길이가 아니다. 서로 다른 두 모델의 오류를 보완하는 직접 구현 조합이고, 증류는 사용하지 않았다.

{table(['트랙','구성 모델','결합 비율','학습행','총update','선택checkpoint update'],components)}

## 요청한 1·2·3번

{table(['실험','시간 제외 F1(%)','시간 포함 F1(%)'],first3)}

1. **자연 빈도 판정 보정:** 클래스 균등 학습과 자연 빈도 평가의 차이를 calibration에서 조정했다. 아래 표는 서비스당 최대2000개 기본 CNN의 **동일 체크포인트·동일 최종 test**에서 판정 규칙만 바꾼 결과다. 세 규칙을 test 전에 고정했으며 test로 보정값을 학습하지 않았다. 확률 보정을 의미하지 않는다.
2. **Hard-negative:** 같은 클래스·월별 수의 무작위 대조군과 비교했다. 어려운 표본을 늘린다고 개선되지 않았고, 상충 라벨/짧은 반복 패턴이 더 많이 선택되는 현상을 확인했다. 이를 원인으로 단정하지 않는다.
3. **읽기층 개선:** linear→MLP 및 위치 구간 읽기층을 비교했다. 이후 데이터 확대, 공개/새 초기화, BatchNorm 적응, 관계 그래프, Transformer, 표본 다양성, 상대시간/시간 증강을 별도 후보로 평가했다. 전체 후보는 selection CSV에 있다.

{table(['기본 CNN 판정 규칙','시간 제외 test F1','시간 포함 test F1'],calibration_rows)}

CNN은 크기20차원·시간10차원·방향2차원의 표현을 사용하고, backbone의448차원 출력에 새53종 분류층을 학습한다. MLP 읽기층은448차원에 LayerNorm을 적용한 뒤256차원 은닉층(GELU, dropout0.1)과53차원 출력층을 둔다. 시간 제외는 시간 채널을0으로 고정해 두 트랙의 파라미터 수를 같게 했다. MLP 개선은 정규화·비선형·용량 변경을 포함한 읽기층 전체 효과이며, 비선형 하나의 효과로 분리한 실험은 아니다.

관계 그래프는 시간 순서 이웃과 같은 방향의 앞/뒤 패킷을 따로 집계하는 직접 구현 후보다. CNN과 결합해 서로 다른 오류를 보완했다. 학술적 독창성이나 최적 구조를 입증한 것은 아니다. 별도 자체 자기지도 사전학습은 수행하지 않았고, 공개 가중치 없이 새로 지도 학습한 CNN은 실제 비교했다.

서비스당 최대1만 개·총477,626개·24,000update의 추가 설정 비교는 아래와 같다. **이 표는 전체 selection 결과**이며, 각 설정의 보정 규칙도 같은 calibration/selection 절차로 선택했다.

{table(['공개 초기화 CNN 설정','시간 제외 selection F1','시간 포함 selection F1'],controls)}

학습률 대조와 BN 대조는 동일 MPS 실행 조건이다. MLP1만개 확장은 CPU에서 실행했으므로 장치 차이까지 완전히 통제한 단일 요인 비교로 주장하지 않는다. 별도의2000개 읽기층 비교와3만개 MPS 읽기층 비교를 함께 보존한다.

추가 구조·학습량 후보를 정리하면 다음과 같다. **모두 selection 결과**이며 `(전체)`는918,341행, `(probe)`는230,207행이다. 두 평가집합의 수치를 같은 순위표로 직접 비교하지 않는다. Transformer는 선별 예산18k update로 끝냈으므로 CNN보다 구조적으로 열등하다는 결론은 내리지 않는다. Graph와 Transformer는 공개 패킷 임베딩만 초기화에 사용한다.

{table(['후보','학습 예산','시간 제외 F1','시간 포함 F1'],families)}

동일 확대 학습행·48k update·MPS 조건의 단일 CNN을 최종test에서도 비교했다. 아래는 각 체크포인트와 calibration/selection에서 고정한 판정 규칙의 결과이며, 여러 학습시드 평균은 아니다.

{table(['3만 cap 단일 CNN','시간 제외 test F1','시간 포함 test F1'],expanded_test)}

표본 선택 대조는 동일1만 cap·클래스/월별 수·24k update 조건이다. 평가 데이터는 중복이나 어려운 표본을 제거하지 않았다.

{table(['표본 선택','시간 제외 selection F1','시간 포함 selection F1'],sampling)}

새 초기화 CNN1만 cap의 두 번째 학습시드 확인도 별도 보존한다. 이는 최종 조합의 여러 시드 test 평균이 아니다.

{table(['학습시드','시간 제외 selection F1','시간 포함 selection F1'],seeds)}

시간 처리 대조의 고정 모델·selection_probe 결과:

{table(['입력/학습','clean','×0.25','×4','패킷 지터σ1'],time_rows)}

상대시간3만 cap 확장은 시간 예산 때문에12,500update 부근에서 중단했고 최종 후보에서 제외했다. 이를 성능 실패로 기록하지 않았다. 10만 cap 표본은 준비했지만 학습하지 않았으며, 자체 자기지도 사전학습도 실행하지 않았다. TabM과 단순 PacketMLP는 이 선별 설정에서 CNN보다 유망하지 않았으며 해당 계열 전체의 한계로 일반화하지 않는다.

## 조건과 해석

- 2024-06~2025-05 전체12개월을 학습 모집단에 포함했다. 혼합 테스트 및 같은 테스트의 월별 결과다.
- 첫30 크기·방향의 정확한 입력 그룹을 label-blind hash로 train/calibration/selection/test에70/10/10/10 배정했다. 시간 유무는 공통 분할이며 평가 반복/상충 라벨 행을 제거하지 않았다.
- XS calibration {meta['counts']['calibration']['rows']:,}, selection {meta['counts']['selection']['rows']:,}, test {meta['counts']['test']['rows']:,}. M 확대 학습도 같은 hash의 train 구역만 사용했다. 선택 학습 데이터의 XS 중복 ID가 모두 train이며 입력/라벨이 같은지 확인했다.
- cap은 서비스별 **최대 gradient 학습 표본 수**다. 부족한 희귀 서비스는 전부 쓴다. 전체 train prior와 별도 대규모 calibration 라벨도 참고했으므로 cap만큼 라벨을 사용한 few-shot 실험이 아니다.
- 첫30패킷의 UDP 페이로드 길이·방향·선택적 IPT만 입력한다. 내용 바이트, IP, SNI, 도메인, 날짜, 전체 흐름 통계는 입력하지 않는다.
- 데이터와 update 수가 함께 증가한 비교는 각각의 인과 효과를 분리하지 못한다. 각 실행의 실제 학습행/cap/update/seed/파라미터는 `final_results/all_test_models.csv`와 `runs/*/protocol.json`에 있다.

이전20종 개발 검증과 이번53종 자연 빈도 테스트는 평가 조건이 다르므로 수치만으로 직접 비교하지 않는다. 서비스 비교 CSV의 기준선 대비 변화는 이번에 같은53종 테스트로 평가한 기본 CNN과 최종 구성 사이의 전체 개선이다.

## 월별·서비스별 결과

![월별 결과](final_results/monthly_f1.png)

{table(['월','행 수','존재 클래스','시간 제외 F1','시간 포함 F1'],[[r['month'],r['rows'],r['supported_classes'],f"{r['no_ipt_macro_f1_53_pct']:.2f}",f"{r['with_ipt_macro_f1_53_pct']:.2f}"] for r in months])}

월별 미등장 클래스도 고정53개 평균에 F1=0으로 포함한다. 등장 클래스만 평균한 보조 지표는 CSV에 분리했다. 전체80%와 모든 월/서비스80%는 다른 목표다.

낮은 서비스부터 확인한 최종 결과:

{table(['서비스','테스트 수','시간 제외 F1','시간 포함 F1'],[[r['service'],r['support'],f"{r['no_ipt_f1_pct']:.2f}",f"{r['with_ipt_f1_pct']:.2f}"] for r in weak])}

전체53서비스×12개월 precision/recall/F1/support는 [서비스 비교 CSV](final_results/services_comparison.csv), 그림은 [서비스 F1](final_results/service_f1.png)에 있다.

각 서비스의 대표 누락 대상과 잘못 유입된 다른 서비스는 [서비스별 주요 혼동](final_results/service_confusions.csv)에3개씩 기록했다. 다음 개선은 이 오류 유형을 기준으로 설계하되, 이 최종test에서 개선안을 다시 고르지 않고 새 개발/시험 구역을 확보해야 한다.

## 강건성과 남은 한계

{table(['검사','시간 제외 F1','시간 포함 F1','포함 모델 변화(%p)'],[[r['suite']+'/'+r['condition'],f"{r['no_ipt_macro_f1_pct']:.2f}",f"{r['with_ipt_macro_f1_pct']:.2f}",f"{r['with_ipt_delta_pp']:+.2f}"] for r in stress])}

`stress_test/`의 고정 모델 검사는 IPT만 바꾸고 크기·방향·패딩·가중치·판정 보정을 유지한다. 합성 배율/지터는 시간 입력 민감도 검사이며 실제 다른 네트워크/위치/기기의 검증이 아니다. 시간 제외 모델도 크기·방향을 바꾸는 패킷화/손실/재전송에는 불변이라고 할 수 없다.

최종 전체test에는 test 전에 고정한 base8조건·measurement6조건을 적용했다(각clean을 제외하면12교란). base는 배율과로그정규곱셈지터를 사용한다. measurement는 배율 후정수ms반올림 또는 가산Gaussian지터 후clip/반올림이며,가산조건에서는 관측0ms도 양수로 바뀔 수 있다. 첫IPT와 패딩은 보존한다. 후보들의selection_probe 검사와 최종test 결과는 별도폴더로 구분한다. clean은 동일 체크포인트·보정·장치·테스트행의 저장 예측을 재사용했다. 시간 포함 모델은12교란 모두 전체forward를 수행했다. 시간 제외 모델은 모든 구성원의IPT미사용, 전체행의SIZE/DIR불변, 조건별4096행 실제forward logits의완전일치를 확인한 뒤 clean예측을 재사용했다. 따라서 시간 제외의0 변화는 이 입력 제거 방식의 불변성 확인이며, 다른 네트워크에서도 성능이 그대로라는 뜻은 아니다. [교란 전체 비교](final_results/stress_comparison.csv)와 [교란 서비스별 비교](final_results/stress_services_comparison.csv)에 수치를 보존했다.

혼합 월 평가는 같은 코퍼스 안의 보간이다. 정확한 입력 그룹 분리만으로 관련 세션/수집 위치의 독립성을 보장하지 못한다. 이 코퍼스는 과거에도 분석했으므로 새로운 외부 블라인드 데이터가 아니다. 신뢰구간은 이 코퍼스의 표본 변동을 나타내며 외부 환경 성능을 보증하지 않는다.

{recommendation}

{table(['구성','test F1','입력그룹 bootstrap95%구간','일자 bootstrap95%구간'],uncertainty)}

## 실제 로컬 추론 비용

{table(['구성','장치','파라미터','가중치MiB','1흐름p50(ms)','batch256흐름/초'],cost)}

전처리·장치 전송·모델·판정 보정을 포함한30회 측정의 중앙값이다. PCAP 처리, 모델 로딩, 첫30패킷이 모일 때까지의 대기는 제외하며 실제 네트워크 회선 속도를 보증하는 값은 아니다. [모델 묶음 검증](bundle_verification.json)은 별도 프로세스의 추론 코드가 선택 데이터2048개에서 저장된 판정과 일치하는지 확인한 기록이다.

## 사용할 파일

- [모델 사용법](model_bundle/README.md): 실제 가중치·판정 보정·로컬 추론 코드.
- [최종 비교](final_results/all_test_models.csv), [월별 비교](final_results/months_comparison.csv), [서비스 비교](final_results/services_comparison.csv).
- [모든 시험 후보의 서비스별 결과](final_results/all_test_services.csv), [모든 시험 후보의 전체·월별 결과](final_results/all_test_subsets.csv): 기본/읽기층/표본선택/초기화 대조군까지 하나의 표에서 비교한다.
- [전체 selection 후보](full_selection_overview.csv), probe-only 후보는 `selection_overview.csv`.
- [연구 검토](RESEARCH.md), [프로토콜](PROTOCOL.md), `final_uncertainty.json`, `profile_cpu.json`/`profile_mps.json`.

다음 단계는 약한 서비스의 오류를 확인하고, 이 모델/판정 규칙을 고정한 상태에서 미래 월 또는 다른 수집 위치에서 검증하는 것이다. 지금 테스트를 다시 튜닝 대상으로 쓰지 않는다.
'''
    for target in ['final_results/','model_bundle/','full_selection_overview.csv','RESEARCH.md','PROTOCOL.md','bundle_verification.json']:
        report=report.replace(']('+target,']('+str(HERE)+'/'+target)
    (HERE/'RESULTS_KO.md').write_text(report,encoding='utf-8')
    dump(out/'headline.json',dict(primary={k:dict(run=n,macro_f1=results[n]['overall']['macro_f1'],
        accuracy=results[n]['overall']['accuracy']) for k,n in fr['primary'].items()},
        test_rows=results[no]['overall']['rows'],freeze_sha256=sha(HERE/'frozen_selection.json')))
    print('REPORT',str(HERE/'RESULTS_KO.md'),flush=True)


if __name__=='__main__':main()

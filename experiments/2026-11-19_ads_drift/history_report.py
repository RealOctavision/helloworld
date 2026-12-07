"""Korean results for the follow-up studies, reconstructed from independent scoring receipts."""
from report import P,read,optional,pct,pp,table,link,heading,month,rows
def results(part,model='teacher'):return read(f'flow_history/{part}_{model}_guard_results.json')['metrics']
def heads(part,key):
    q=optional(f'flow_history/{part}_{key}_head_results.json')
    return q['metrics'][q['winner']] if q else None
def paragraphs():
    old=read('scores/test/base.json');main=results('test');fresh=results('fresh2');fn=optional('flow_history/standalone_compact.json')
    chosen=main['chosen'];baseline=main['base'];aug=main['unrestricted'];new=fresh['chosen']
    out=[];add=out.append
    add(f"**최근 28일의 익명 서버별 예측 이력을 쓸 때, 53종 정확도가 기존 2,371,448건에서 {pct(chosen['accuracy'])}, 이전 확인 집단과 패킷 모양이 겹치지 않는 166,442건에서 {pct(new['accuracy'])}였다.** 기존 시험의 세 방향 오분류는 {old['three']:,}건에서 {chosen['three']:,}건으로 줄었다. 비교한 모든 방식이 각 흐름에 53개 중 하나의 답을 냈다. "+link('두 번째 새 확인 집단의 판정 기록','flow_history/fresh2_teacher_guard_results.json'))
    add('여기서 53종은 암호화된 QUIC 흐름을 발생시킨 네트워크 서비스이며, Ads·Google 배경·일반 배경을 각각 구분한다. 단말에서 실제로 실행한 앱 이름은 별도 Android 20종 실험에서 측정했다.')
    scored=read('scores/test/history_guarded_teacher.json');net=scored['correct']-old['correct'];fewer=old['three']-scored['three']
    add(f"기존 분류기보다 {scored['corrected']:,}건을 더 맞히고, 맞혔던 {scored['broken']:,}건을 새로 틀렸다. 순증한 정답은 {net:,}건이다. 오답 감소분 중 {fewer:,}건은 지정한 세 방향에서, 나머지 {net-fewer:,}건은 다른 방향에서 나왔다. 세 방향을 완벽하게 고쳐도 출발 모델의 정확도는 {(old['correct']+old['three'])/old['rows']*100:.3f}%이므로 다른 오류까지 바로잡는 것이 95% 달성에 필요했다. "+link('원래 분류기와 같은 행에서 잰 정답·오답 변화','scores/test/history_guarded_teacher.json'))
    add(heading('95%를 넘긴 조건'))
    setting=read('flow_history/teacher_guard_lock.json');src=read('flow_history/server_lock.json')
    add(f"첫 번째 분류기는 현재 흐름의 패킷 방향·크기·간격, 완결된 흐름 통계와 공개 QUIC/TLS 헤더로 네 후보의 점수를 만든다. 후속 모델은 같은 수집망에서 먼저 끝난 흐름의 **모델 예측값** {src['history']:,}개를 시간순으로 재생했다. 최근 28일 동안 전체 망, 같은 목적지 대역, 같은 서버 순으로 서비스별 빈도를 계산한다. 앞 단계의 분포가 다음 단계의 적은 표본을 보완한다. 두 서버 키는 과거 흐름을 묶는 데만 사용한다. 서버의 정답표, 실제 주소, SNI는 이력 입력에 들어가지 않는다. 수집 원본이 시작 시각을 정시로 내리므로, 공개 종료 시각에 한 시간을 더해도 현재 시작 전인 기록만 포함했다. [CESNET의 시각·주소 익명화](https://zenodo.org/records/17249078) · "+link('평가 전에 정한 조건','flow_history_plan.md'))
    add(f"전체 정확도만 보면 이력 보정을 전부 적용하는 방법이 {pct(aug['accuracy'])}로 가장 높았다. 그런데 세 방향의 오답이 헤더 모델보다 {aug['three']-baseline['three']:,}건 늘었다. 그래서 기존 답과 이력이 권하는 답 중 하나가 Ads·Google 배경·일반 배경이면, **어느 서비스를 어느 서비스로 바꾸려는지**에 따라 필요한 점수 차이를 다르게 정했다. 개발 표본의 패킷 모양을 세 구역으로 나눠 다른 구역에서 학습한 기준을 검증했다. 세 방향 각각의 오류 수가 개발 기준 이하인 후보에서 전체 정확도로 골랐다. "+link('방향별 개발 검증 및 채택 기준','flow_history/teacher_guard_lock.json'))
    loss=setting['chosen']['penalty']
    add(f"학습할 때는 각 변경 사례에 ‘정답이 늘어난 수 − {loss} × 세 방향 오답이 늘어난 수’로 점수를 매긴다. 예를 들어 세 방향에 속하는 오답 하나를 정답으로 고치면 정답 수는 1 늘고 해당 오답 수는 1 줄어든다. 같은 변경 방향에서 보정 점수 차이가 기준을 넘은 사례들의 점수를 더하고, 사례별 점수 제곱합의 제곱근에 0.45를 곱해 뺀다. 양의 점수를 주는 기준이 있는 경우에만 그 변경을 허용한다. 8건 미만인 변경 방향은 원래 답을 유지한다. 이 계산에 필요한 정답은 학습 때만 사용한다. "+link('변경 방향별 기준을 학습하는 코드','history_guard.py'))
    data=[]
    for part,title in [('test','기존 2,371,448건'),('blind','앞서 확인한 556,687건'),('fresh2','새 패턴 166,442건')]:
        q=results(part);mc=read(f'flow_history/{part}_majority_results.json')['metrics'];data.append([title,pct(q['base']['accuracy']),pct(mc['majority']['accuracy']),pct(mc['tuned_override']['accuracy']),pct(q['unrestricted']['accuracy']),pct(q['protected']['accuracy']),pct(q['chosen']['accuracy']),pct(q['chosen']['macro_f1'])])
    add(table(['평가 흐름','단일 흐름·헤더','서버 최빈값','개발에서 고른 최빈값 덮어쓰기','이력 전부 적용','세 서비스에 대한 변경 금지','방향별 제한','방향별 제한 Macro-F1'],data))
    add('첫 시험과 55만 표본은 후속 연구의 출발점으로 이미 성적을 확인했다. 166,442건은 방향별 제한을 설계한 뒤 별도로 뽑아 처음 평가했다. 세 집단 모두 53종이 관측됐다. 첫 이력 실험에만 사용했던 또 다른 새 표본 56,353건에서는 헤더 모델이 95.24%, 제한 없는 이력 보정이 96.08%였다. 집단별 정확도는 각자의 원래 분포에서 계산했다. '+link('서버 최빈값 대조군','flow_history/fresh2_majority_results.json')+' · '+link('이력 실험 첫 확인 집단','flow_history/fresh_server_results.json'))
    ci=read('flow_history/test_absolute_confidence.json')['absolute95'][0];ck=new['acc_delta_day95_pp']
    add(f"기존 시험 정확도의 날짜별 재표집 95% 구간은 {ci[0]:.3f}~{ci[1]:.3f}%였다. 166,442건에서는 단일 흐름 헤더 모델의 오답 {new['corrected']:,}건을 바로잡고 정답 {new['broken']:,}건을 새로 틀렸다. 정확도 차이의 95% 구간은 {pp(ck[0])}~{pp(ck[1])}였다. "+link('날짜별 절대 정확도 구간','flow_history/test_absolute_confidence.json'))
    add(table(['실제 → 예측','기존 분류기','단일 흐름·헤더','이력 전부 적용','방향별 제한'],[[lab,*[f"{v['direction'][i]:,}" for v in (old,baseline,aug,chosen)]] for i,lab in enumerate(['Ads → 일반 배경','Google 배경 → Ads','일반 배경 → Ads'])]+[['세 방향 합계',*[f"{v['three']:,}" for v in (old,baseline,aug,chosen)]]]))
    add(f"기존 시험에서는 방향별 제한이 이력을 전부 적용한 경우보다 세 방향의 오답을 {aug['three']-chosen['three']:,}건 줄이는 대가로 전체 정확도가 {100*(aug['accuracy']-chosen['accuracy']):.3f}%p 낮아졌다. 일반 배경 → Ads는 단일 흐름 헤더 모델보다 {chosen['direction'][2]-baseline['direction'][2]:+,}건이었다. 마지막 확인 166,442건에서는 세 방향이 {', '.join(map(str,fresh['base']['direction']))}건에서 {', '.join(map(str,new['direction']))}건으로 각각 바뀌었다. "+link('기존 시험의 전체 오답 이동','scores/test/history_guarded_teacher_remaining.json'))
    diag=rows('scores/test/history_guarded_teacher_family_outcomes.csv');ff=[]
    for family,pred in [('Ads / app-measurement.com','default-background'),('Google background / region#.analytics.google.com','google-ads'),('Default / app-analytics-services.com','google-ads')]:
        r=next(x for x in diag if x['family']==family and x['prediction']==pred and x['visible_packets']=='all');ff.append([family,r['prediction'],f"{int(r['rows']):,}",f"{int(r['baseline_count']):,}",f"{int(r['model_count']):,}"])
    add(table(['정답 서비스의 도메인 계열','오답 방향','계열 전체','기존 오답','방향별 제한 후'],ff))
    st=read('flow_history/test_majority_results.json')['strata'];t=[]
    for k,title in [('no_earlier_host','과거 관측 없음'),('one_to_four','과거 1~4건'),('diverse','5건 이상·최빈 서비스 점유율 90% 미만'),('concentrated','5건 이상·최빈 서비스 점유율 90% 이상')]:
        z=st[k];t.append([title,f"{z['rows']:,}",pct(z['parent']),pct(z['tuned_override']),pct(z['guarded']),f"{z['net']:+,}"])
    add(table(['직전 서버 기록의 상태','흐름 수','단일 흐름·헤더','조건부 최빈값','방향별 제한','단일 흐름 대비 정답 순증'],t))
    add('서버에서 여러 서비스를 함께 제공할 때 방향별 보정의 이득이 컸다. 최빈 서비스가 90% 이상인 서버에서는 단순 덮어쓰기 쪽의 정확도가 더 높았다. 서버 기록이 한 건도 없는 구간에서는 방향별 제한이 단일 흐름 모델보다 정답 11건을 더 잃었다. '+link('이력의 유무와 다양성에 따른 비교','flow_history/test_majority_results.json'))
    paired=read('flow_history/fresh2_majority_results.json').get('guard_vs_tuned')
    if paired:
        bounds=paired['acc_delta_day95_pp'];add(f"166,442건에서 개발 자료로 조정한 최빈값 대조군 대비 정확도의 순증은 {pp(paired['acc_delta_pp'])}였고, 날짜별 짝 비교 95% 구간은 {pp(bounds[0])}~{pp(bounds[1])}였다. "+link('동일 흐름의 대조군 분석','flow_history/fresh2_majority_results.json'))
    unc=optional('flow_history/uncertainty.json')
    if unc:
        a=unc['test']['models']['teacher'];b=unc['fresh2']['models']['teacher']['dev_host_presence']['previously_absent'];cl=a['host']['absolute']
        add(f"서버마다 관측된 양이 크게 달랐다. 서버를 묶음 단위로 다시 뽑으면 기존 시험의 절대 정확도 95% 구간은 {cl[0]:.2f}~{cl[1]:.2f}%로 날짜별 구간보다 넓었다. 166,442건 중 개발 자료에서 본 적 없는 서버는 {b['unique']:,}개, 관련 흐름은 {b['rows']:,}건이었다. 그 흐름의 정확도는 {pct(b['base'])}에서 {pct(b['acc'])}로 바뀌었다. 운영 중 쌓인 과거 예측은 이 집단에서도 사용할 수 있다. "+link('서버와 날짜를 따로 재표집한 구간','flow_history/uncertainty.json'))
    per=sorted(rows('scores/test/history_guarded_teacher_services.csv'),key=lambda q:float(q['delta_f1_pp']))
    up=sum(float(q['delta_f1_pp'])>0 for q in per);down=sum(float(q['delta_f1_pp'])<0 for q in per)
    add(f"원래 모델과 비교한 서비스별 F1은 {up}종에서 상승하고 {down}종에서 하락했다. 증가 폭이 큰 서비스는 "+', '.join(q['service']+' '+pp(float(q['delta_f1_pp'])) for q in per[-1:-4:-1])+'였다. 하락은 '+', '.join(q['service']+' '+pp(float(q['delta_f1_pp'])) for q in per if float(q['delta_f1_pp'])<0)+'였다. '+link('53종별 전체 분모와 F1','scores/test/history_guarded_teacher_services.csv'))
    add(heading('경량 모델도 자체 이력으로 95%를 넘었나'))
    tb=[]
    for key,desc in [('student','경량'),('compact','소형')]:
        for part,title in [('test','기존 시험'),('blind','55만 표본'),('fresh3','새 142,053건')]:
            u=heads(part,key)
            if not u:continue
            v=optional(f'scores/{part}/'+read('final_lock.json')[key]+'.json');r=read(f'flow_history/{part}_{key}_head_results.json')
            tb.append([desc,title,pct(v['accuracy']) if v else '—',pct(r['metrics']['reference']['accuracy']),pct(u['accuracy']),pct(u['macro_f1'])])
    add(table(['모델','표본','이력 없는 모델','이력만 추가','네 후보 재판정','재판정 Macro-F1'],tb))
    add('각 경량 모델이 자기 과거 예측을 기록한다. 모델이 본 네 가지 후보의 점수, 이력이 제안한 변화, 송수신 방향별 패킷 크기를 작은 신경망에 넣어 새 순위를 정한다. 교사의 후보 점수를 복제하는 학습과 정답 라벨로 학습하는 방식을 비교했다. 원래 학생은 증류한 모델이며, 마지막 보정층에서는 두 크기 모두 정답 라벨 방식이 개발 정확도에서 이겼다. 소프트 라벨을 쓴 후보의 새 표본 Macro-F1이 더 높은 경우가 있었다. '+link('소형 보정층의 세 학습 방식','flow_history/fresh3_compact_head_results.json'))
    if fn:
        pack=read('flow_history/package.json');add(f"예제, 실행 코드, 모델과 입력 명세를 모두 넣은 소형 ZIP은 **{fn['bytes']:,}바이트**다. 이 중 소형 모델과 보정층 파일은 {fn['base_and_head_bytes']:,}바이트다. NumPy와 CPU용 PyTorch가 설치된 새 폴더에서 원시 흐름 {fn['verified_n']}건의 답이 평가 결과와 전부 같았다. 정확한 28일 이력을 사용한 성적이다. 가장 바쁜 28일에는 {pack['peak_28day_records']:,}건의 과거 기록이 있었다. 시각, 서버·대역 키, 예측 번호만 건당 25바이트로 계산해도 {pack['bare_25bytes_peak']:,}바이트이며 실행 중 생기는 배열은 별도다. [독립 실행 소형 분류기](53종_소형_이력분류기.zip) · "+link('배포 파일 검증','flow_history/standalone_compact.json'))
    bound=optional('flow_history/packed_lock.json')
    if bound:
        cfg=bound['picks']['under180k'];tb=[]
        for part,title in [('test','기존 시험'),('blind','55만 표본'),('fresh3','142,053건'),('fresh4','마지막 새 표본')]:
            b=optional(f'flow_history/{part}_packed_results.json')
            if b:
                small=b['metrics']['under180k'];full=b['metrics']['exact'];tb.append([title,f"{b['rows']:,}",pct(full['accuracy']),pct(small['accuracy']),pct(small['macro_f1'])])
        if tb:
            add(f"흐름마다 기록을 보관하는 비용도 시험했다. 같은 서버·대역을 두 해시 표에 넣고 해당 버킷의 관측량이 더 적은 표에서 서비스 분포를 읽었다. 매일 카운터를 감쇠시키며 이전 UTC 날짜까지 완료된 흐름으로만 갱신한다. 개발에서 고른 {cfg['precision']} 저장 방식은 수치 배열 {cfg['bytes']:,}바이트, 반감기 {cfg['half_life']}일이다. 이 수치는 추론 라이브러리·가중치·일별 갱신 작업 메모리를 제외한 보관 상태 크기다. "+link('같은 바이트 예산의 저장 정밀도 비교','flow_history/packed_lock.json'))
            add(table(['소형 모델','흐름 수','정확한 28일 이력','고정 크기 이력','고정 크기 Macro-F1'],tb))
    salts=[optional('flow_history/'+part+'_salt_results.json') for part in ('blind','fresh4')]
    if all(salts):
        ranges=[]
        for q in salts:
            scores=[v['acc'] for v in q['seeds']]
            ranges.append(f"{q['rows']:,}건에서 {100*min(scores):.3f}~{100*max(scores):.3f}%")
        add('서버 동일성은 유지하고 익명 키를 다섯 가지 방식으로 해시 표에 다시 배치했다. 고정 크기 소형 모델 정확도는 '+', '.join(ranges)+'였다. '+link('55만 건 해시 충돌 민감도','flow_history/blind_salt_results.json')+' · '+link('13만 건 해시 충돌 민감도','flow_history/fresh4_salt_results.json'))
    live=optional('flow_history/live_verified.json')
    if live:
        add(f"소형 ZIP만 푼 별도 폴더에서 UTC 하루치 카운터를 갱신하고 실제 원시 흐름 {live['actual_raw_flows']}건을 예측했다. 모두 평가 출력과 일치했다. 로컬 arm64 CPU 두 스레드에서 가중치와 상태를 미리 읽고 측정한 1건 지연시간은 중앙값 {live['latency']['1']['median_ms']:.2f}ms, 95백분위 {live['latency']['1']['p95_ms']:.2f}ms였다. 128건 배치 중앙값은 {live['latency']['128']['median_ms']:.2f}ms였다. "+link('독립 CLI 검증과 지연시간','flow_history/live_verified.json'))
    if unc:
        c=unc['blind']['models']['compact'];a=c['day']['absolute'];h=c['host']['absolute']
        add(f"55만 표본에서 소형 모델이 95%에 필요한 최소 정답 수를 넘긴 정도는 {c['successes']-c['required_for95']:,}건이었다. 날짜별 구간은 {a[0]:.3f}~{a[1]:.3f}%, 서버별 구간은 {h[0]:.3f}~{h[1]:.3f}%다. 95%를 간신히 넘긴 지점 추정치도 함께 표시했다.")
    add(heading('미래 시점에 다시 측정한 성능'))
    future=optional('flow_history/forward/utc_results.json')
    if future:
        t=[]
        for mo,v in future.items():
            b=v['metrics']['base'];m=v['metrics']['host'];t.append([month(mo),f"{v['rows']:,}",v['observed'],pct(b['acc']),pct(m['acc']),pct(b['f1']),pct(m['f1'])])
        add('2024년 11월까지 학습한 모델 세 개로 12월 이후 예측을 기록하고, 2025년 2월에서 설정을 고른 뒤 3~5월에 그대로 적용했다. 학습이나 앞선 주 시험에서 이미 본 패킷 모양을 평가에서 제외했다. 시험 정답은 이력에 기록하지 않았다. 실제 UTC 월 경계로 자른 세 초기화 평균이다. '+link('시간순 월별 결과와 날짜별 95% 구간','flow_history/forward/utc_results.json'))
        add(table(['예측 월','흐름 수','관측 종','이전 모델 정확도','서버 이력 정확도','이전 모델 F1','서버 이력 F1'],t))
    shifts=optional('flow_history/forward/service_changes.json')
    coverage=optional('flow_history/forward/candidate_coverage.json')
    if shifts and coverage:
        may=shifts['202505']; by_label={row['service']:row for row in may}
        g=by_label['google-www'];c=by_label['google-calendar'];rare=by_label['google-colab']
        add(f"5월에 정확도와 Macro-F1이 다른 방향으로 움직인 이유를 서비스별로 확인했다. Google 웹 서비스 {g['flows']:,}건과 캘린더 {c['flows']:,}건에서는 세 초기화 평균으로 각각 약 {round(g['net_correct'])}건, {round(c['net_correct'])}건을 더 맞혔다. 반면 Colab은 유일한 1건을 세 모델 모두 보정 후 틀려 F1이 100%에서 0%가 됐다. 3건뿐인 jsDelivr는 이력 보정 후 같은 이름으로 잘못 지목한 사례가 늘었다. "+link('미래 월 53종 각각의 건수와 F1','flow_history/forward/service_changes.json'))
        add(f"처음 네 후보 중에 정답이 있었던 비율은 3월 {pct(coverage['202503']['top_k_recall'][-1])}, 4월 {pct(coverage['202504']['top_k_recall'][-1])}, 5월 {pct(coverage['202505']['top_k_recall'][-1])}였다. 5월에는 네 후보 안에 정답이 있는 경우의 {pct(coverage['202505']['required_within_top4_for95'])}를 맞혀야 전체 95%가 된다. 후보 재판정만 개선할 때 남은 여지가 얼마나 작은지 보여 주는 정답 참조 상한이다. "+link('원래 후보 순위별 정답 포함률','flow_history/forward/candidate_coverage.json'))
    fifth=optional('flow_history/forward/extra_candidate.json')
    if fifth:
        lines=[]
        for mo in ('202503','202504','202505'):
            ms=[r[mo] for r in fifth.values()]
            acc=sum(r['selected']['accuracy'] for r in ms)/len(ms);parent=sum(r['parent_accuracy'] for r in ms)/len(ms)
            lines.append(f"{month(mo)} {pp(100*(acc-parent))}")
        add('네 후보 밖의 서비스를 살리려고, 같은 서버의 앞선 예측에서 한 서비스가 강하게 반복되면 그 서비스를 다섯 번째 후보로 받아들이는 방식도 시험했다. 2월에서 기준을 정한 뒤 기존 이력 보정과 비교한 정확도 차이는 '+', '.join(lines)+'였다. 이 방식으로는 미래 달에서 전체 정확도를 높이지 못했다. '+link('세 초기화의 추가 후보 시험','flow_history/forward/extra_candidate.json'))
    vintage=optional('flow_history/quic22/compact.json')
    if vintage:
        add(table(['2022년 별도 수집','흐름 수','이력 없는 소형 정확도','자체 이력과 재판정','이력 없는 Macro-F1','이력 사용 Macro-F1'],[[f'{w}주',f"{v['rows']:,}",pct(v['metrics']['base']['accuracy']),pct(v['metrics']['head']['accuracy']),pct(v['metrics']['base']['macro_f1']),pct(v['metrics']['head']['macro_f1'])] for w,v in vintage.items()]))
        add('2022년에는 그 시기의 모든 표집 흐름에서 새 이력을 만들었다. 53종 밖의 트래픽도 모델이 스스로 예측해 이력에 포함했다. 시험 시에는 기존 45주와 47주의 53종 행 전체가 원래 패킷·정답과 정확히 일치했다. 연도가 바뀌면 회복 효과가 있어도 절대 성능은 95%에서 멀었다. '+link('2022년 소형 모델의 실측','flow_history/quic22/compact.json'))
    latest=optional('flow_history/forward/monthly_update/results.json')
    if latest:
        tt=[]
        for mo,q in latest.items():
            v=q['metrics'];tt.append([month(mo),f"{q['rows']:,}",*[pct(v[k]['acc'])+' / '+pct(v[k]['f1']) for k in ('plain_base','matched_base','matched_uniform','matched_rare','geometry_only_rare')]])
        add('직전 달 라벨 500개와 과거 보관 라벨 2,000개로 업데이트한 모델에도 서버 이력을 추가했다. 3월에 정확도를 떨어뜨리지 않는 범위에서 Macro-F1로 설정을 고르고, 4월과 5월에는 설정을 유지했다. 드문 후보 서비스가 최근 이력에 적게 나왔을 때 감점을 줄이는 방식도 같은 조건에서 봤다. 표는 정확도 / 53종 Macro-F1이며, 세 초기화에서 공통으로 시험한 흐름만 사용했다. '+link('직전 달 업데이트와 익명 서버 이력의 결합','flow_history/forward/monthly_update/results.json'))
        add(table(['예측 월','흐름 수','단순 업데이트','비슷한 과거 흐름과 짝짓기','짝짓기 + 이력','짝짓기 + 희귀 후보 감점 완화','유사도만 쓴 짝 + 감점 완화'],tt))
        if 'matched_rare_vs' in latest['202505']:
            for mo in ('202504','202505'):
                ct=latest[mo]['matched_rare_vs'];base=ct['matched_base'];rare=ct['matched_uniform'];ci=rare['day95_pp'][1]
                add(f"{month(mo)}에 과거 짝과 학습한 동일 모델에 이력과 희귀 후보 감점 완화를 함께 넣자 정확도가 {pp(base['gain_pp'][0])}, Macro-F1이 {pp(base['gain_pp'][1])} 올랐다. 이력을 이미 쓴 상태에서 희귀 후보 감점 완화만 더한 Macro-F1 차이는 {pp(rare['gain_pp'][1])}였고 날짜별 95% 구간은 {pp(ci[0])}~{pp(ci[1])}였다.")
            add('경쟁 서비스 이름과 패킷 유사도를 함께 써서 짝을 고르는 방식은 패킷 유사도만 쓰는 방식보다 4월 정확도가 낮았고, 5월 차이의 날짜별 구간은 0을 포함했다. 최근 정답과 과거 예측 이력을 결합한 효과가 두 짝 선택 방식의 차이보다 컸다.')
    mobile=optional('flow_history/itc_results.json')
    if mobile:
        vv=mobile['sets']['new_CD'];mv=vv['exact'];ci=mv['paired_capture95_pp'][0]
        add(f"별도 모바일망 ITC C·D에서는 반대 결과가 나왔다. 전체 5개 환경에서 공개 캡처의 QUIC 흐름 {mobile['history_available']:,}개를 복원하고 각 환경 안에서만 앞선 예측을 쌓았다. C·D의 서비스 대응이 가능한 {mv['rows']}건에서 소형 모델 정확도는 이력 없이 {pct(vv['base']['accuracy'])}, 정확한 이력과 재판정으로 {pct(mv['accuracy'])}, 고정 크기 이력으로 {pct(vv['bounded']['accuracy'])}였다. 정확한 이력 사용 차이의 캡처별 95% 구간은 {pp(ci[0])}~{pp(ci[1])}였다. "+link('실제 모바일망별 정확도와 정답 수','flow_history/itc_results.json'))
    aligns=optional('flow_history/mobile_alignment.json')
    if aligns:
        q=aligns['sets']['CD'][aligns['selected']]
        add(f"모바일 패킷 분할 차이를 보정하려고, 같은 방향의 인접한 두 패킷을 합쳐 다른 캡처의 한 패킷에 맞추는 편집 거리도 시험했다. A·B·E에서 선택한 방법의 C·D 정확도는 {pct(q['accuracy'])}였고, 이전에 다른 환경 라벨로 학습한 유사도 모델은 같은 행에서 {pct(q['control_accuracy'])}였다. C·D는 앞서 여러 후보를 비교한 공개 표본이다. "+link('패킷 순서·합치기·방향 구간 대조','flow_history/mobile_alignment.json'))
    add('![기존 시험의 Ads 오분류와 시간순 정확도 비교](서버이력_오분류와_미래성능.png)')
    add(heading('팀의 기여와 선행 연구'))
    add('과거에 같은 서버와 통신한 흐름을 함께 쓰는 아이디어는 BLINC, 온라인 흐름 상관 분류, CESNET의 IP 기반 분류기에서 이미 다뤘다. 이번 실험에서 기여로 제시할 수 있는 부분은 **공유 서버의 과거 예측이 특정 서비스로 쏠릴 때 어떤 오답이 늘어나는지 측정하고, 원래 답에서 새 답으로 바뀌는 방향마다 이력 적용 기준을 학습한 것**이다. 최빈값, 조건부 덮어쓰기, 이력 전부 적용, 세 서비스 변경 금지를 같은 행에 적용해 성능과 오분류 비용을 수치로 비교했다. 경량 결과에서는 같은 단서를 독립 학생의 자체 이력과 4.6KB 이하 보정층으로 재현했다. [BLINC](https://www.microsoft.com/en-us/research/publication/blinc-multilevel-traffic-classification-in-the-dark-2/) · [온라인 흐름 상관 분류](https://www-sop.inria.fr/members/Chadi.Barakat/EuroNF2011.pdf) · [QUIC의 IP 기반 대조군](https://tma.ifip.org/2023/wp-content/uploads/sites/12/2023/06/tma2023-final13.pdf)')
    add('연구 모델은 [기초 모델](53종_연구분류기.zip)과 [이력 보정 실행기](53종_과거흐름_보정기.zip)를 함께 사용한다. 경량 모델은 [독립 소형 ZIP](53종_소형_이력분류기.zip) 하나로 실행할 수 있다. 아래에는 단일 흐름 모델의 오류 분석, 외부 모바일망 시험, 월 500건 검토 정책의 승패를 기록했다.')
    return out

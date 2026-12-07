# 로컬 자율 실험 상태 — 2026-11-15 04:36 KST

작업 창02:59–09:59 KST(UTC11/14 17:59–11/15 00:59), active goal. 사용자 승인 범위: 약7시간 로컬 학습/연구, Colab 금지,53범주 자연 빈도 일반Macro-F1≥80%와 그 이상. **최종test는 아직 평가하지 않았다.** 현재 점수는 selection이다. 목표 달성을 최종test와 구분한다.

## 현재 확인한 전체 selection (918341행)

- base no: class bias72.6170%,length bias72.9237%.
- base with: class74.2456%,length74.3601%.
- MLP no: class74.0865%,length74.3261%.
- MLP with: class75.7587%,length76.3728%.
- Graph10k no: class80.3454%,length80.4297%.24k updates,477626학습행,public token embeddings만 초기화.
- scratchCNN10k with: class82.1962%,length shrink0(추가 이득 없음).24k,lr5e-4,학습477626행. 공개 가중치 사용 없음,원래TCNET 구조 자체는 사용.
- ensemble graph_mlp_no_s815: class81.0437%,length81.1734%.Graph no75%+MLP no25%.
- ensemble scratch_graph_with_s815: class83.6540%,length 후속 확인. scratchCNN with50%+Graph no50%.

두 ensemble은 `ensembles/<name>/best.pt`에 실제 구성 모델 전체 state를 담아 독립 저장했고128개 cached logits와 재구성forward 일치 확인. 학술적 신규 알고리즘이라고 주장하지 않는다.

완료 probe-only 핵심: random with72.517/no72.004, hard with71.029/no68.464, position with74.355/no74.099, medium2k with73.458. Hard대조군 class/month counts 동일. Hard표본은 같은 SIZE/DIR에 상충 라벨이 있는 행6261,random4190(각95459행),짧은≤8패킷도8803대6651. 이것이 실패 원인이라고 단정하지 않음. TabM/PacketMLP/tree은 낮아 후순위.

## 실행 큐 (로그와 complete.json을 우선 확인)

- GPU `queue_next.log`: random/hard/position 완료, medium2k with완료→medium2k no→medium10k with/no(24k).
- GPU `queue_gpu_stage3.log`: 위 medium10k no 완료를 기다림. public train-BN10k with/no24k→scratchCNN30k with/no48k→public frozen-BN lr5e-4 10k with/no24k. MPS escalated exec 승인됨. run_queue는 **wait-for를 통과한 뒤 JSON을 읽는다**. 실행 시작한 목록은 수정해도 안 바뀐다.
- CPU3 `queue_cpu_next.log`: scratchCNN10k no24k 진행. 선행scratchwith완료.
- CPU3 `queue_cpu_stage3.log`: scratchno 완료 대기→relative-time scratchwith24k→timeaug scratchwith24k.
- CPU3 `queue_diverse.log`: 위timeaug 완료 대기→diverse10k with/no24k.
- CPU2 `queue_graph_next.log`: Graph10k with24k 진행→chronological-only Graph no24k.
- CPU2 `queue_attention.log`: graphchrono 완료 대기→Transformer10k no/with24k.850953params,2층192dim6head,공개 token embedding만. 첫30만,전체payload없음.
- CPU2 `queue_divrandom.log`: Transformerwith 완료 대기→divrandom10k with/no24k. diversity와 class/month/rows 일치 대조군.
- CPU2 `review_promising.log`: Graphno와scratchwith fullcal/selection/length 완료→scratchno 완료 대기→Graphwith. calibration992158/selection918341, test없음.
- CPU2 `review_first3.log`: positionwith→positionno→randomwith/no→hardwith/no fullcal/selection/length.
- `prepare_large.log`: M 원본 동일 trainhash에서 cap100k/class(약3388608행) 준비 중. 기존medium은 불변.100k 학습 실행 여부는30k 결과를 보고 결정.
- caffeinate 프로세스로 작업창 동안 잠자기 방지.9:59전에 새 장기 작업을 멈추고 결과/모델/보고서 마무리.

## 파일/구현

`core.py`: Classifier(public/scratch,linear/mlp/wide/position,BN auto/frozen/train,time raw/relative),PacketMLP,PacketGraph,PacketTransformer,LogitEnsemble.
`train.py`: source xs/medium/large; 기본 classuniform,AdamW,batch128,500warmup cosine; cap2000 12k public lr1e-4, 확대/scratch 별도 flags. source/archive와initial/order hash 보존.
`evaluate.py`: build_neural 재귀 재구성,savedstate만으로 추론; test는 hash-bound freeze필수.
`calibrate_full.py`: full calibration에서 prior/classbias fit→fullselection 강도선택.
`fit_length_bias.py`: 첫30 valid packet count [≤8,9–16,17–29,30]별 pooledF1 biasfit. 별도 `length_results`에 전체/월/서비스CSV와predictions 보존. 기존5개 length결과도 export+수치일치 확인.
`blend_screen.py`: 두 완성모델의 rawlogits 결합,weight [.1,.25,.5,.75,.9],calfit classbias/shrink를 selection에서 선택. `materialize_blend.py`는 실제 standalonecheckpoint/fullcache 생성.
`stress.py`: 고정모델 IPT만 .25/.5/2/4배,flow/packet lognormal 지터. selection_probe 또는freeze후test.8조건 전체/월/서비스CSV. 아직 실행 안 함. 크기/방향 불변·패딩·범위·재현성 toy검사 완료.
`bootstrap_test.py`: freeze후 paired input-group Poisson300,day multinomial1000 CI. 아직 실행 안 함.53F1 혼동행렬 계산 일치 확인.
`review_queue.py`: 지정 후보완료 기다렸다 fullcal/selection/length. --device 선택가능. GPU가 비면 fullreview 빠르게 가능.

## 데이터/해석

XS1000만: train7177331/cal992158/selection918341/test912170.12개월202406..202505. canonical first30 SIZE/DIR signedint16를blake2b128 고정그룹70/10/10/10. 시간 유무 같은split. 평가중복/상충 라벨 유지. 전세션/수집위치 독립보장은 아님;혼합월 interpolation이지 미래월 검증 아님.
M5000만: trainhash35873526행만 후보. medium cap30k1307507행,min1980;cap10k477626,cap2k105980. sharedXS selectedID67513 전부X/y일치 및train0확인. naturalprior는 전체train라벨을 참고하므로 cap개수만큼의 annotation budget 주장금지.
large는같은M trainpopulation의cap100k 확장일뿐 새 평가데이터 아님. 준비후medium subset/ID/X/y 일치확인 필요.

## 주의/남은 일

기존fullMLPwith metadata mismatch는 이미 수정/재검증됨. 새길이결과는별도length_results라classbias CSV와혼동하지말기. 초기scratchprotocol BN문구는 metadata_corrections.json으로실제 trainBN임을기록. 오래된 task-fitted QUICEXT weights는재사용금지. sourcearchive가초기basewith에없는한계는숨기지않음.

남은 약5시간20분: 큐성능에따라30k/100k·두 번째seed816·유망blend를선별. 모든후보학습을무작정추가하지말고08:40경까지마무리해최종선택freeze→전체test/12개월/53서비스→IPT스트레스/CI/속도→사용가능모델/간단한한국어보고서.80%selection을최종시험달성으로말하지말기.현재최선single82.20/blend83.65 selection.

04:55 KST 추가: large cap100k3388608행 준비 완료(436.6초), `large/nested_verification.json`에서 기존medium1307507행의ID·X·y전체일치와같은trainprior확인. 아직large학습은시작하지않음. `queue_confirm.json`/`queue_confirm.log`는 GPUstage3 마지막 frozenno 후 scratchCNN30k seed816 두트랙48k 재현을대기함(필요하면시작전JSON설정조정가능). `review_extended.log`는 public trainBN2→medium10k2→scratch30k8152→frozenBN2→scratch30k8162의fullcal/selection을대기/실행.

Graphwith24k완료probe80.364(시간제외79.334), public frozenBN1e-4 medium10kwith완료77.755. `extended_pair_verification.json`에서random/hard/position/Graph의두arm 초기state·학습index·전체batchorder·optimizer/update조건같음확인.

첫3단계 fullselection(lengthbias): positionwith75.7654/no74.6364,randomwith74.3166. 나머지review중. 앙상블 scratch_graph_with는lengthbias83.7202. 정적결합모델파일은ensembles폴더에있음.

`stress_scratch_with_selection.log`와`stress_selection_probe/scratchcnn_medium10k_with_ipt_s815/summary.json` 완성: clean81.9298,×.25=73.4705,×.5=78.9646,×2=79.6899,×4=73.1007,flowLNσ.5=80.5866,packetLNσ.5=80.7504,packetLNσ1=78.6282(%). 첫30영역IPT만변경한합성민감도,외부환경일반화증명아님. 이를보고 아직시작전 timeaug 후보범위를.25..4,p=.75로설정. train.py에--time-scale-min/max추가(default.5/2). relative후timeaug가실행될예정. 기존완료결과변경없음.

`stress_blend_with_selection.log` 진행중: clean83.4110,×.25=80.5492,하락2.8618%p. 최종test는여전히미실행. diversity/random큐는둘다CPU2threads로맞춤. bootstrap day matmul은정확한float64로바꿔BLAS사용. 입력SIZE는UDPpayload길이,IPTms,첫IPT0라는공식정의확인후PROTOCOL에링크추가.

05:21 KST 추가: first3 fullreview전부완료. hardwith73.0895/hardno71.6691(length),randomno73.1531(length). scratchCNN10k no24k완료probe80.1589,fullclass80.9496,lengthshrink0. PublictrainBN10kwith24k완료probe81.6743(+.561 vs scratchwith probe); 동일표본/업데이트의추가 초기화비교로queue_confirm에 **publictrainBN30k815 with/no48k를 앞에 추가**하고,원래scratch30k816 with/no48k는뒤에유지. review_public30k.log별도대기. 확장GPU큐마감예상08:20전후이며 실제속도에따라08:40이후장기작업추가하지않기.

Transformer대조군두arm은아직시작전18kupdate(동일6keval)선별예산으로조정. 그래프/CNN24k와update조건이다르므로최적구조의인과적우열로해석하지말기. 다양성대조군과시드확인/최종test시간을우선확보하기위한조정.

`collect.py`가full선택결과도집계: full_selection_overview.csv/services.csv/months.csv. 동률이면단순classbias,개선있으면length_bias/length_results를선택해경로와점수를일치시킨다. `blend_scratch_graph_no.log`는 scratchCNNno+Graphno full선택결합검색진행중. 아직materialize안함. PublictrainBNwith/fullGraphwith리뷰도진행.

혼합with앙상블 selection_probe stress8조건완료:clean83.4110,scale.25 80.5492,.5 82.3181,2 82.5780,4 80.7558,flowLN.5 82.8482,packetLN.5 83.0783,packetLN1 82.4825. 단일timingCNN보다하락작음. 최종test아직없음. CPUthread1/2/3의동시부하시microbench는.146/.160/.146sec로일관된개선없어스레드설정을추가변경하지않음.

06:04 KST: scratchCNN30k with48k완료 probe84.1847, no48k시작. public10k trainBN fullwith83.3176/no82.0077(length), scratch10k no80.9496, Graphwith81.7155/chrono-no80.1502. self-containedensemble public_graph_no83.4145,public_graph_mixed_with84.4193,public_graph_alltime_with84.5215(fullselection). stressprobe mixedwith×4하락2.6947pp,alltime×4하락6.7447pp. 상대시간모델23k/24k진행. review_additional.log(세션12421)은relative→publictrainBNMLPwith/no→timeaug fullreviewCPU1. 해당MLPwith10.5k/24k,Transformer no13k/18k. 다양성/무작위쌍은둘다CPU1thread로큐설정수정됐고아직미시작.

new bundle_predict.py,freeze_selection.py,package_models.py,profile_frozen.py: 최종후보고정/테스트후portablebundle용 준비. Predictor 전처리·동결record선택만focusedcheck, 실제bundle은미생성. freeze도미실행, test미평가. selection_input_ambiguity.json: noIPT exactinput상충행26120/918341,withIPT3061;이는단순관측정확도oracle진단이고MacroF1상한/실제성능아님.

06:38 KST: scratch30k with/no48k 두 트랙 완료. fullselectionlength with84.6962/no83.8629. `scratch30k_pair_verification.json`에서초기state/index/전체batch순서/optimizer/device동일확인. self-contained `scratch30_graph_mixed_with_s815`85.4902, `scratch30_graph_no_s815`84.4139(length). `scratch30_relative_with_s815`는blend_screen만완료85.1109,아직materialize안함. Relative10k full81.4543, base stress와measurement stress완료. 측정suite는stress.py에새로추가,분리폴더stress_selection_probe_measurement. 기존base결과보존. 새sourcehash는각summary에기록됨.

GPU stage3는frozenBNlr5with24k(14.5k진행)→no24k. 그뒤queue_confirm은public30kwith/no48k→**새로추가relative30kwith48k**→scratch30kseed816with/no48k. review_relative30k.log 세션93406 대기. 전체GPU완료예상08:40~09:00. 최종test/스트레스/보고서시간확보; 추가100k학습은우선하지않음. CPUMLPwith24k완료probe82.5591,fullreview진행;no24k실행중. timeaug14.5k/24k. Transformerwith18k진행(no77.468probe완료). 다양성/무작위큐대기.

`build_report.py` 작성·compile완료(아직freeze/test없어실행안함),최종CSV/월별/53서비스PNG/RESULTS_KO생성용. freeze_selection/package_models/profile_frozen/bundle_predict도준비. 최종test는여전히미평가. 모든primary/비교후보고정→test→CI/stress/portablebundle/실제bundle예측일치→보고서와CURRENT_PLAN갱신.

06:49 KST 중요 큐변경: public trainBN MLP10k with full84.0888(선형83.3176보다+.7712pp)로 개선 재현. **queue_confirm의 마지막scratch30kseed816두개를 public_trainbn_mlp_medium30k with/no81548k로 교체**했다. 아직큐시작전임확인. 순서 public30klinearwith/no → relative30kwith → public30kMLPwith/no. 이전scratch30kseed816실험은실행되지않으며계획에서제외. 대신 queue_seed10k.json/.log(세션42920)이 MLP10kno완료후 scratchCNN10kseed816with/no24k CPU3를재현한다(원래815도CPU3). review_seed10k.log세션41214,review_mlp30k.log세션73265대기.

**정리할 대기 프로세스:** review_extended(세션8616)는현재frozenBNlr5with/nofullreview중이고,그뒤취소한scratch30k816을계속기다리게된다. frozenBNno review까지완료한뒤 그review_queue 프로세스만식별해종료할것(학습큐와무관). auto승인된로컬작업정리이며별도사용자질문불필요. 정상읽기ps가sandbox에서거부되므로필요하면require_escalated로정확한PID/명령확인후종료.

최종freeze예상08:55~09:05,09:59작업창종료전에fulltest/양트랙noise/CI/프로파일/모델묶음/보고서완료할것. 새100k학습이나장기SSL은추가하지않는다. Transformer no18k77.468probe,with18k평가직전. timeaug19.5k/24k진행. MLP10kno24k진행.

07:00 KST: GPUstage3세션93747완료;이후대기는GPUconfirm세션97935사용. public30klinearwith시작(5k/48k). frozenBNlr5withfull82.8443, no학습완료probe80.5724/fullreview진행. review_extended PID43878은no의REVIEW_DONE확인후종료해야함(취소된30kseed816대기방지). read-only ps escalated로PID/명령확인해둠.

seed확인은시간확보를위해두CPU3작업을**동시에**시작하도록분리했다: queue_seed10k.json/log세션42920은with만, queue_seed10k_no.json/log세션59424는no만. 둘다MLP10kno complete를기다림,각24k/seed816/동일데이터·optimizer·threads3 유지. review_seed10k세션41214는두개차례로fullreview.

Transformerwith18k78.9551probe완료(no77.4679). fullreview는아직안했고기본CNN보다낮아선별단계결과만. divrandom10kwith CPU1이시작됨,diverse는timeaug종료후시작. timeaug24k완료probe80.8954(raw81.113보다약.218pp낮음). review_diversity.log세션61863은divrandomwith→diversewith→divrandomno→diverseno fullreview대기.

가벼운새후처리 class_blend_screen.py 시도:global75/25비율을클래스별로calibration에서2pass좌표최적화하고selection에서수축. classblend_scratch30_graph_with_s815 fullclass85.4171,globalclass85.3595보다+.0577pp뿐이며기존global+length85.4902보다낮아**미채택,materialize안함**. materialize_blend.py에선택weights2×53지원추가(기존1D그대로),core LogitEnsemble은기존부터broadcast가능. tinytest에서coordinate판정과numpy/Torch결합일치확인. 이시도외추가장기후보없음.

07:30 KST 상태: public30klinearwith48k완료probe84.5458/fullclass85.3515/length85.5561. public30klinearno24k/48k진행. MLP10kno22k/24k,완료후seed816 with/no가동시에CPU3각실행됨. review_extended PID43878은frozenBNnofull까지완료확인후SIGTERM정리완료(143정상종료기록). lr_bn_control_verification.json에서LR/BN두트랙대조초기state/data/order/step/device/threads일치확인. frozenBN5e-4fullno81.5906/with82.8443; 기존1e-4no76.7850/with78.9236. BNtrainno82.0077/with83.3176.

자동양성후보조합 `promote_main.log` 세션31547: public30kwith+Graphno(mixed) 및+Graphwith(alltime)완료→public30kno+Graphno대기→MLP30kwith+Graphno/Graphwith→MLP30kno+Graphno. 각전체review완료후blend_screen→실제materialize→lengthbias. alltimepublic30k85.9764. scratch30alltime도실제모델85.5074,length; mixed85.4902와거의같음. 선택방침PROTOCOL추가:fullselection우선,0.2pp이내면단순/저비용,같은비용시간유조합은noIPT보조포함을우선가능(통계동등성주장아님). 최종고정전policy이며test미평가.

최종자동실행용 `final_evaluation.py` 준비완료. freeze후MPS로전체선정후보test→sklearn지표독립검산→primary두트랙의base8/measurement6조건fulltest스트레스→pairedCI→portablebundle→별도프로세스2048selection입력예측동일검사→CPU/MPS실제추론시간→collect/report/ZIP. **아직freeze/test실행안함.** stress.py는testclean만동일checkpoint/bias/device/indexhash의이미계산된full_test예측재사용,다른조건은실제모든행forward. final_evaluation.py/build_report.py모듈import성공,Matplotlib캐시도준비됨(MPLCONFIGDIR=/tmp/capstone-mpl). report는baseline대비서비스F1증가,stress서비스별CSV,CI/속도표도생성. bundle_predict는첫IPT0설정,이후실제bundle검사예정.

마감운영:09:00~09:10까지primary후보고정후최종평가시작목표,09:59창종료. 보조seed/다양성실험때문에primarytest를미루지말기. 최종test비교는primary2+단일최선2+first3의base/mlp/position/random/hard각2(10)+scratch30k8152+publiclinear30k8152를기본으로중복제거(약18개). Graph/Transformer/relative/seed들은selection근거로도충분하며모든후보test를무작정추가하지않음. seed816둘의fullselection확인만으로재현표시할경우test재현평균으로부르지않기. frozen선택후늦게끝난후보로primary재선택금지. 새장기실험/100k/SSL추가하지않는다.

07:52 KST: relative30k 확장은12,500update 이후 시간 예산 때문에 중단했다(성능 실패로 간주하지 않음). cancelled.json 보존, 관련 review 대기 프로세스는 남아 있지 않음. queue_confirm은 자식SIGTERM 때문에 정상적으로 중단되었고, 미실행 MLP30k 두 트랙만 queue_mlp30k_final.json으로 추출해 MPS 세션14159/PID58876에서 시작했다. 기존 public30k 선형 쌍은 재실행하지 않음.

07:58 KST 최종평가 범위 사전정의(test 미평가): primary2+single최선2+first3 baseline/mlp/position/random/hard각2를 기본으로 평가한다(약14개). scratch/public 선형30k의 추가 비교는 fullselection으로 보존하며, 단일 최선으로 선택되면test도 평가. 최종 전체test 시간교란은 scale.25/4,packetLNσ1,additiveσ10ms의4조건과clean으로 고정한다. 기존selection_probe의8+6조건 광범위 검사와 구분한다. noIPT는 지원된 모든 구성원이IPT미사용인지 확인하고, 전행SIZE/DIR불변 검사 및조건별4096행실제forward logits완전일치를 확인한 경우만 clean예측 재사용한다(전행교란forward로 표현하지 않을것). 시간포함4조건은 전행실제forward. baseline 고정체크포인트의 raw/prior/최종판정 보정 세 가지를 freeze에 미리 명시하고 최종test의동일logits로 비교한다.

08:15 KST: public30kno fullselection84.2571, graphno결합85.0077. MLP30kwith36k체크포인트 probe85.272로선형48k84.546보다높음,최종48k진행중. MLP30kno는이후동일48k학습. 1만개MLP쌍/3만개선형쌍의초기state·trainindex·전체batchorder·학습설정동일을late_completed_pair_verification.json에확인했다. timeaug10kselection_probe4조건완료:clean81.3060,×.25=80.6883,×4=80.7949,packetLNσ1=80.3617. 증강은raw시간CNN보다강한배율에덜민감하나정상점수는낮음. diverse10kwith full82.6172 vsclass/monthmatchedrandom82.2181, no쌍진행중. seed816with/no12k평가완료후후반진행. 최종test/freeze는여전히미실행.

08:21 KST: MLP30kwith48k완료 probe85.6734(선형84.5458),fullreview CPU1시작. MLP30kno48k시작이며현재속도로08:45전후학습완료예상. 최종시험시간이확보될전망이어서원래계획의확대단일대조도유지한다: scratch30k선형2+public30k선형2+public30kMLP2+first3의10+primary2,중복제거시총18개. 이는무작위 초기화 지도학습 CNN과공개초기화의동일예산비교및읽기층효과를최종test로확인하기위함. primary선택은여전히fullselection으로만한다. 최종시간교란은사전정의4강조건유지.

08:37 KST 최종 평가 범위 갱신(test 여전히미평가): MLP30kno 학습이08:45전후,최종fullreview/결합이08:55전후완료될전망이므로시간교란을원래넓은범위base8+measurement6으로확정한다. 앞의4강조건축소안은대체되었다. freeze_selection.py의stress_conditions에모든조건을기록하고,최종test점수를보기전에이범위를고정한다. noIPT입력불변성검증후clean재사용은유지하여똑같은추론을불필요하게반복하지않는다. withIPT12교란은모든test행을실제forward한다.

08:49 KST 중요한 현재상태: GPUqueue_mlp30k_final 세션14159가정상완료했다. MLP30kwith48k probe85.6734/fullselection86.3938528(length), MLP30kno48k probe84.9846/fullreview CPU1진행(review_mlp30k 세션73265). with결합완료: mixedCNNwith+Graphno(75/25)86.6029218, alltime(75/25)86.6317236. 차이0.0288pp이므로07:20선택방침에따라with주후보는mixed,단일대안MLP30kwith. no fullreview와mlp30_graph_no결합이끝난뒤선택한다. no최선보다0.2pp이내면더단순한단일CNN을우선할수있음. 미확정test는아직전혀채점하지않았다.

seed81610k두arm24k완료(probe with80.9066/no80.6890), review_seed10k 세션41214에서with→no fullreview중. divrandomno24k완료probe80.1517, review_diversity61863은randomno fullreview후diverseno를기다린다. diverse no23k/24k로마지막학습진행(큐70621). 완료후새로운학습은없음. late_completed_pair_verification에MLP30k/seed816/divrandom10k의유무쌍을추가했고,initialization30k_control_verification/readout30k_control_verification에MPS동일예산공개초기화/새초기화및선형/MLP대조조건확인. diverse10k쌍만아직최종완료확인남음.

최종실행준비변경요약: freeze_selection.py는현재base8+measurement6전체조건을hash-bound manifest에기록한다. final_evaluation.py는해당조건을stress.py에전달하고--verify-invariant-no-ipt 사용. noIPT는지원구조전부IPT무시+전행SIZE/DIR동일+조건별4096행실제forward logits일치면clean재사용;with12조건은전체forward. stress_invariance_focused_check.json에서기존실제noIPT결합모델128selection행×14조건CPUlogits완전일치확인. freeze는baseline raw/prior/selected 3판정비교도미리고정하고,final_evaluation이calibration_ablation_test에보관한다. 전부아직test실행전.

build_report.py에단일/결합구성요소및실제학습행/선택step,최종raw/prior보정표,3만개초기화/읽기층test표,선택후보/다양성/2seed/시간처리표,예산중단/미실행기록,서비스별FN/FP혼동CSV추가. 프로그램compile/import체크완료. 최종실행은MPLCONFIGDIR=/tmp/capstone-mpl 지정해서MPS require_escalated로실행할것. 기본최종비교는primary2+MLP30k단일2+base/mlp/position/random/hard각2+scratch30k선형2+public30k선형2=중복제거18개. freeze후최종test/12조건스트레스/CI/모델묶음freshsubprocess예측검증/CPU·MPS프로파일/CSV그림/보고서/ZIP자동실행. 마지막그림을view_image로확인하고보고서·CURRENT_PLAN최상단을실제결과로갱신,작업프로세스정리,목표complete. 아직goal미달성(선택성능만확인). 작업창종료09:59KST.

08:54 KST 최종후보고정완료. frozen_selection.json 생성(18후보), primary no=mlp30_graph_no_s815(85.4146244 selection),with=mlp30_graph_mixed_with_s815(86.6029218). 양쪽CNN75%+Graphno25%,single 대안public_trainbn_mlp_medium30k no/with815. no단일85.1459490 대비+.2687pp,with단일86.3938528 대비+.2091pp이므로0.2pp단순화기준밖. with최고clean alltime86.6317236과mixed차이.0288pp라noIPT보조우선기준으로mixed선택. 이유모두freeze에기록. **이제test를보고primary/bias/weights를바꾸면안됨.**

최종자동평가세션92228실행중(MPS require_escalated 승인,MPLCONFIGDIR=/tmp/capstone-mpl,threads1),로그final_evaluation.log. 순서18개전체test→sklearn검산→고정baseline raw/prior/selected보정test표→primary두트랙 base8/measurement6스트레스→bootstrap→portablebundle→별도프로세스2048selection행예측일치→CPU/MPS속도→collect/report/ZIP. 완료파일final_evaluation_complete.json 확인후수치·그림/보고서검토,CURRENT_PLAN최상단갱신,자체작업프로세스정리,goalcomplete까지수행할것. 최종결과는아직미확인.

모든학습은완료. diverse10k 유무짝도late_completed_pair_verification에최종초기화/index/order조건일치추가완료. seed816no/diverseno의fullreview는계속진행중이며최종후보선택에는쓰지않는다. 새학습추가금지.

09:08 KST 최종test18개완료,sklearn독립검산에서primary의전체MacroF1및53서비스P/R/F1/support전부일치. 실제test912170행: primary no85.2211616/with86.1975717,accuracy90.8566/91.3302. 단일MLP30k no84.9120066/with85.9920384. scratch30k선형83.4799/84.4130,public30k선형83.9841/85.0661. base2k72.8759/74.1814,MLP2k74.1102/76.4731,position75.0457/76.6089,random72.8147/74.4082,hard71.2940/73.2138. 최종primary월별고정53 F1범위no82.925~86.065,with83.158~86.828(12개월모두80초과). 단순개별서비스전부80이라는뜻은아님;weak Drive,usercentrics,IMASDK등50대남음.

최종baseline동일checkpoint보정검사완료:raw no52.4271/with53.2362→trainprior72.1728/73.5863→선택판정72.8759/74.1814. calibration_ablation_test/summary.json. primary no base7교란입력불변/4096forward검사통과,모든예측동일,5.36초소요. with전체test교란실제forward진행중(세션92228). 향후모델/보정재선택금지. 남은것은전체스트레스12조건,CI,모델묶음예측검증·속도/그림·보고서확인,CURRENT_PLAN최신결과갱신및goal완료.

seed816fullselection with82.0920/no81.0424,diversityfullwith82.6172/no81.5663 vsmatchedrandom82.2181/80.9814 완료. 학습/보조review큐모두완료된상태(최종process확인후정리). build_report.py에all_test_services.csv/all_test_subsets.csv추가하여18개대조군의서비스·월별결과도한파일에서볼수있음. sourcecode변경은보고/내보내기뿐,고정모델·추론·평가규칙변경없음. packageREADME에공개데이터/모델출처명시추가.

09:32 KST 최종 완료. final_evaluation 세션92228이 exit0으로 종료했고 final_evaluation_complete.json을 생성했다. 18개 후보의 최종 시험, 고정 주모델의12개 시간 교란, 입력그룹/일자 bootstrap, standalone 추론 코드4트랙×2048행 예측 일치, CPU/MPS 비용 측정, CSV·그림·한국어 보고서·모델 ZIP을 완료했다. RESULTS_KO.md와 두 그림을 직접 확인했고 CURRENT_PLAN.md 최상단을 완료 결과로 갱신했다. 이후 모델·결합 비율·판정 보정을 변경하지 않았다.

최종 일반 Macro-F1: 시간 제외85.2212%, 시간 포함86.1976%(자연 빈도 test912,170행·고정53클래스). 입력그룹95%구간84.7356~85.6219% /85.7562~86.5920%. 단일CNN84.9120%/85.9920%. 월별12개 모두80% 초과. 최종 월별 시험에는 실제로 매월53클래스가 존재하며, 선택 데이터의 클래스 존재 수와 혼동하지 않는다.

시간 포함의 최종 교란 최저는0.25배+ms반올림79.6626%, 가산Gaussianσ10ms는80.28%다. 시간 제외는 구성원 전체의IPT미사용·전행SIZE/DIR불변·조건별4096행 실제forward 완전일치 검증 후 동일 clean 예측을 재사용했다. 다른 위치나 네트워크 성능을 입증한 것은 아니다. 기본 추론은no_ipt, 환경 검증 후with_ipt를 선택하는 투트랙으로 보존한다.

최종 산출물: RESULTS_KO.md, final_results/{all_test_models,all_test_services,all_test_subsets,services_comparison,months_comparison,service_confusions,stress_comparison,stress_services_comparison}.csv, model_bundle.zip와model_bundle/README.md. freeze SHA256=a9f56e319fdc7bb307a33e16762c4337656b308261afd206a0d68600fe2ad6bf, bundle ZIP SHA256=95415ed11b677ff7369b28c53ed5172b7f41759c437ca39258468bd593f143eb.

작업 정리: 해당 캠페인의 Python 학습·review·평가 프로세스가 남아 있지 않음을 확인했다. 이 작업 소유caffeinate PID27463의 정확한 명령을 재확인하고 종료했다. 진행 중인 추가 학습이나 예약 재개 작업은 없다. 이번 요청은 완료하며, 다음 실행은 새 사용자 요청에 따른다.

2026-11-15 후속 사용자 요청 완료: 데이터/학습량/모델 효과를분리정리하고, 명시적으로추가요청한Google전용모델도로컬학습했다. controls_google/controlled_comparisons.csv에동일조건대조를모았고,3만cap초기화·읽기층효과의일자대응CI와같은가중치판정보정분해를추가했다. 데이터확대는update도늘어순수데이터효과미식별이라는한계를명시했다. 기존53종freeze SHA는원래완료기록과일치하며고정가중치/판정은변경하지않았다.

Google계열24서비스+Google배경25종: 기존M3만cap의Google행656601개만사용,두트랙모두22640update/seed815/LR5e-4/BNtrain/MLP. 클래스별기대표본노출을기존53종48000update와비율0.999933으로맞췄다(전체update동일대조아님). run_pair.py세션70549정상완료,두트랙데이터/초기화/전체batchorder일치,자체caffeinate는finally에서정리. 모델/보정고정후기존Google test530540행평가: no84.7139681/with86.2236845. 기존53종고정CNN을Google용재보정한84.5437445/86.0369273대비+0.1702/+0.1868pp. 대응일자95%구간[-0.1704,+0.5401]/[-0.0538,+0.4344]로모두0포함. 새외부/블라인드시험아닌후속부분집합평가.

finish_google_followup.py세션47124정상완료: standaloneGoogle모델묶음두트랙1024selection행예측일치,sklearn지표일치,시험전등록한예측기반Google라우팅도전체53종평가. 원단일CNN84.9120/85.9920→Google재보정만84.9562/85.9988→전용CNN85.0055/86.0675. 신경망추가이득작아Google전용은주력채택권고안함. 서비스별/월별/혼동CSV,그림,CI,가중치/사용법완료. 그림과FOLLOWUP_CONTROLS_GOOGLE.md를확인했고CURRENT_PLAN최상단갱신. 주실험권고는고정3만cap48k에서초기화/분류층/시간유무대조,주력은53종단일CNN+MLP+판정보정,Graph는비용추가최고점결과. 이번요청의학습·평가완료;추가학습은남겨두지않음.

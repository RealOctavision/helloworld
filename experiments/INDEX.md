# 실험 폴더 목록

모든 실험 폴더를 날짜순으로 정리했습니다. 각 폴더에는 실행 코드와 결과 기록(Markdown, 작은 요약 JSON/CSV)만 있습니다. 원시 데이터·가중치·예측 배열·로그·개별 실행 결과는 넣지 않았습니다 ([PUBLICATION.md](../PUBLICATION.md#omitted-artifacts)).

- 코드는 당시 실행한 그대로입니다. 원래 폴더 구조와 로컬 데이터·캐시를 전제로 하므로 이 저장소만으로 바로 다시 실행되지는 않습니다.
- 개인 작업 경로는 `<project>`(프로젝트 루트) 또는 `~`로, 개인 Drive·Colab 링크는 `<private-…-link>`로 바꿨습니다.
- 노트북은 출력 셀을 지운 상태입니다.

**처음 보는 분은** [최종 결과](2026-11-23_final_result/결과.md) → [`final/`](../final) → 아래 "최종 모델" 표 순서로 보시면 됩니다.

## 초기 방향 탐색 (9/30–10/6)

직접 캡처·도메인 적응·교사 크기 등 초기 방향을 시험한 단계입니다. 원본 결과 기록 대부분은 Drive에 보관되어 코드와 설정만 있습니다.

| 폴더 | 요약 문서 | 내용 | 코드 파일 |
|---|---|---|---:|
| [2026-09-30_a100](2026-09-30_a100) | — | — | 8 |
| [2026-10-01_autoloop](2026-10-01_autoloop) | — | — | 386 |
| [2026-10-01_width](2026-10-01_width) | — | — | 9 |
| [2026-10-03_browser_probe](2026-10-03_browser_probe) | — | — | 9 |
| [2026-10-03_document_probe](2026-10-03_document_probe) | — | — | 4 |
| [2026-10-03_domain_adaptation](2026-10-03_domain_adaptation) | — | — | 6 |
| [2026-10-03_input_contract](2026-10-03_input_contract) | — | — | 3 |
| [2026-10-03_multiclass_rescue](2026-10-03_multiclass_rescue) | — | — | 2 |
| [2026-10-03_native_outside](2026-10-03_native_outside) | — | — | 3 |
| [2026-10-03_recalibration](2026-10-03_recalibration) | — | — | 1 |
| [2026-10-03_restricted_adaptation](2026-10-03_restricted_adaptation) | — | — | 3 |
| [2026-10-03_spotify_repeats](2026-10-03_spotify_repeats) | — | — | 1 |
| [2026-10-03_video_diversity](2026-10-03_video_diversity) | — | — | 2 |
| [2026-10-03_video_probe](2026-10-03_video_probe) | — | — | 4 |
| [2026-10-03_video_ready_probe](2026-10-03_video_ready_probe) | — | — | 1 |
| [2026-10-03_video_repeats](2026-10-03_video_repeats) | — | — | 6 |
| [2026-10-04_bounded_audit](2026-10-04_bounded_audit) | — | — | 1 |
| [2026-10-04_client_profile_shift](2026-10-04_client_profile_shift) | — | — | 13 |
| [2026-10-04_domain_coverage](2026-10-04_domain_coverage) | — | — | 16 |
| [2026-10-04_domain_coverage_original_weights](2026-10-04_domain_coverage_original_weights) | — | — | 3 |
| [2026-10-04_domain_selector](2026-10-04_domain_selector) | — | — | 6 |
| [2026-10-04_domain_weight_control](2026-10-04_domain_weight_control) | — | — | 3 |
| [2026-10-04_fresh_session_replication](2026-10-04_fresh_session_replication) | — | — | 10 |
| [2026-10-04_frozen_feature_fit](2026-10-04_frozen_feature_fit) | — | — | 2 |
| [2026-10-04_frozen_head_consistency](2026-10-04_frozen_head_consistency) | — | — | 2 |
| [2026-10-04_frozen_head_recalibration](2026-10-04_frozen_head_recalibration) | — | — | 1 |
| [2026-10-04_full_source_head](2026-10-04_full_source_head) | — | — | 4 |
| [2026-10-04_full_source_oe_head](2026-10-04_full_source_oe_head) | — | — | 3 |
| [2026-10-04_head_only_adaptation](2026-10-04_head_only_adaptation) | — | — | 2 |
| [2026-10-04_independent_environment_development](2026-10-04_independent_environment_development) | — | — | 8 |
| [2026-10-04_independent_environment_probe](2026-10-04_independent_environment_probe) | — | — | 8 |
| [2026-10-04_known_consistency](2026-10-04_known_consistency) | — | — | 2 |
| [2026-10-04_known_endpoint_readiness](2026-10-04_known_endpoint_readiness) | — | — | 9 |
| [2026-10-04_known_retention_development](2026-10-04_known_retention_development) | — | — | 7 |
| [2026-10-04_large_teacher](2026-10-04_large_teacher) | — | — | 23 |
| [2026-10-04_linear_probe_development](2026-10-04_linear_probe_development) | — | — | 1 |
| [2026-10-04_matched_historical_known](2026-10-04_matched_historical_known) | — | — | 4 |
| [2026-10-04_matched_historical_oe](2026-10-04_matched_historical_oe) | — | — | 3 |
| [2026-10-04_matched_instagram_support](2026-10-04_matched_instagram_support) | — | — | 9 |
| [2026-10-04_matched_source_oe_coverage](2026-10-04_matched_source_oe_coverage) | — | — | 2 |
| [2026-10-04_native_diversity](2026-10-04_native_diversity) | — | — | 5 |
| [2026-10-04_native_known_coverage](2026-10-04_native_known_coverage) | — | — | 9 |
| [2026-10-04_native_oe_confirmation](2026-10-04_native_oe_confirmation) | — | — | 3 |
| [2026-10-04_outside_data_scope](2026-10-04_outside_data_scope) | — | — | 0 |
| [2026-10-04_paired_solver_budget](2026-10-04_paired_solver_budget) | — | — | 2 |
| [2026-10-04_selection_feasibility](2026-10-04_selection_feasibility) | — | — | 1 |
| [2026-10-04_source_confidence_diagnostic](2026-10-04_source_confidence_diagnostic) | — | — | 1 |
| [2026-10-04_source_consistency](2026-10-04_source_consistency) | — | — | 3 |
| [2026-10-04_source_exposure_diagnostic](2026-10-04_source_exposure_diagnostic) | — | — | 1 |
| [2026-10-05_colab_R_followup](2026-10-05_colab_R_followup) | — | — | 10 |
| [2026-10-05_service20_label_ablation](2026-10-05_service20_label_ablation) | [REPORT.md](2026-10-05_service20_label_ablation/REPORT.md) | 서비스 수·라벨·독립 소형 모델 비교 결과 | 5 |
| [2026-10-05_six_service_campaign](2026-10-05_six_service_campaign) | [REPORT.md](2026-10-05_six_service_campaign/REPORT.md) | 6개 서비스 로컬 실험 결과 | 33 |
| [2026-10-06_colab_R_replication](2026-10-06_colab_R_replication) | — | — | 13 |

## 중간발표 (10/28–10/31)

중간발표 M0–M5 실험입니다. 자세한 안내는 루트 README를 보세요.

| 폴더 | 요약 문서 | 내용 | 코드 파일 |
|---|---|---|---:|
| [2026-10-28_data_audit](2026-10-28_data_audit) | [model_structure_review.md](2026-10-28_data_audit/model_structure_review.md) | 중간평가 재실험: M0~M5 모델 구조 검토 | 3 |
| [2026-10-30_midterm_restart](2026-10-30_midterm_restart) | [README.md](2026-10-30_midterm_restart/README.md) | 중간발표 재실험 — 실행 현황과 근거 인덱스 | 17 |
| [2026-10-31_same_month_evaluation](2026-10-31_same_month_evaluation) | — | — | 3 |

## 중간발표 이후 후속 (11/1–11/10)

학생 모델 개선, 채널 제거, 혼합20 확인 실험, M3 채널 확대.

| 폴더 | 요약 문서 | 내용 | 코드 파일 |
|---|---|---|---:|
| [2026-11-01_flow_diagnosis](2026-11-01_flow_diagnosis) | — | — | 7 |
| [2026-11-01_student_improvements](2026-11-01_student_improvements) | — | — | 18 |
| [2026-11-02_channel_ablation_local](2026-11-02_channel_ablation_local) | [REPORT.md](2026-11-02_channel_ablation_local/REPORT.md) | 로컬 채널 제거 재학습 실험 | 2 |
| [2026-11-02_cpu_recheck](2026-11-02_cpu_recheck) | — | — | 0 |
| [2026-11-02_m2_channel_ablation_local](2026-11-02_m2_channel_ablation_local) | [REPORT.md](2026-11-02_m2_channel_ablation_local/REPORT.md) | M2 채널 제거 로컬 파일럿 | 2 |
| [2026-11-02_overnight_scaling](2026-11-02_overnight_scaling) | — | — | 22 |
| [2026-11-02_q1_teacher_kd](2026-11-02_q1_teacher_kd) | — | — | 25 |
| [2026-11-02_student_followup](2026-11-02_student_followup) | — | — | 28 |
| [2026-11-05_autonomous_research](2026-11-05_autonomous_research) | [runner_summary.md](2026-11-05_autonomous_research/runner_summary.md) | 자율 실험 runner 사용 기록 | 55 |
| [2026-11-05_m3_width](2026-11-05_m3_width) | [README.md](2026-11-05_m3_width/README.md) | M3 채널 확대: 64 → 128 → 128 | 5 |
| [2026-11-06_mixed20_paired_final](2026-11-06_mixed20_paired_final) | [RESULTS.md](2026-11-06_mixed20_paired_final/RESULTS.md) | 혼합20 원래 4천 개에서 확인한 패킷 위치와 증류 및 학교 목표 | 118 |
| [2026-11-07_overnight_bridge](2026-11-07_overnight_bridge) | [PROTOCOL.md](2026-11-07_overnight_bridge/PROTOCOL.md) | 혼합20·53범주 야간 확인실험 | 278 |
| [2026-11-10_quic_types_verified](2026-11-10_quic_types_verified) | [PROTOCOL.md](2026-11-10_quic_types_verified/PROTOCOL.md) | QUIC 유형 기록과 관측 구간 재분석 | 3 |
| [2026-11-10_stage_feature_analysis](2026-11-10_stage_feature_analysis) | — | — | 7 |
| [2026-11-10_submission_final](2026-11-10_submission_final) | — | — | 2 |

## 53종·12개월 본실험 (11/14–11/20)

50개 서비스 + 배경 3종, 12개월 혼합 설정으로 옮긴 본실험입니다. 흐름 통계 결합, 판정 보정, 비교 모델, 보고서 후속 실험.

| 폴더 | 요약 문서 | 내용 | 코드 파일 |
|---|---|---|---:|
| [2026-11-14_cnn_packet_types](2026-11-14_cnn_packet_types) | [RESULTS.md](2026-11-14_cnn_packet_types/RESULTS.md) | 패킷 보존 + 유형 입력 CNN 비교 | 10 |
| [2026-11-14_cnn_temporal_confirmation](2026-11-14_cnn_temporal_confirmation) | [RESULTS.md](2026-11-14_cnn_temporal_confirmation/RESULTS.md) | CNN의 유형별 제거·당김: 시간 구간 확인 실험 | 7 |
| [2026-11-14_flow_type_errors](2026-11-14_flow_type_errors) | — | — | 6 |
| [2026-11-14_main](2026-11-14_main) | [README.md](2026-11-14_main/README.md) | 복호화 없는 QUIC 서비스 분류 본실험 | 71 |
| [2026-11-14_teacher_ceiling](2026-11-14_teacher_ceiling) | — | — | 13 |
| [2026-11-15_cnn_without_time_branch](2026-11-15_cnn_without_time_branch) | [RESULTS_KO.md](2026-11-15_cnn_without_time_branch/RESULTS_KO.md) | 시간 처리 부분을 제거한 CNN 대조 실험 | 13 |
| [2026-11-15_evaluation_benchmark](2026-11-15_evaluation_benchmark) | [BENCHMARK_KO.md](2026-11-15_evaluation_benchmark/BENCHMARK_KO.md) | QUIC53 평가·비교 벤치마크 v1 | 2 |
| [2026-11-15_external_datasets](2026-11-15_external_datasets) | [REPORT.md](2026-11-15_external_datasets/REPORT.md) | 외부 공개 데이터 추가 비교 — 2026-11-15 | 11 |
| [2026-11-15_frozen_type_pooling](2026-11-15_frozen_type_pooling) | [REVIEW.md](2026-11-15_frozen_type_pooling/REVIEW.md) | 고정 CNN + 유형별 풀링 실험 결과 | 6 |
| [2026-11-15_matched_baselines](2026-11-15_matched_baselines) | [RESULTS_KO.md](2026-11-15_matched_baselines/RESULTS_KO.md) | 동일 조건 LightGBM·고정 임베딩·CNN 비교 | 4 |
| [2026-11-15_overnight53_local](2026-11-15_overnight53_local) | [RESULTS_KO.md](2026-11-15_overnight53_local/RESULTS_KO.md) | 로컬 실험 결과 — 50서비스 + 3배경 | 92 |
| [2026-11-15_signature_groups](2026-11-15_signature_groups) | [VERIFY_REQUEST.md](2026-11-15_signature_groups/VERIFY_REQUEST.md) | 검증 요청: 핸드셰이크 서명 그룹 보정 | 11 |
| [2026-11-15_student_distill53](2026-11-15_student_distill53) | [RESULTS.md](2026-11-15_student_distill53/RESULTS.md) | 53종 교사 → 작은 학생 증류 가능성 확인 | 8 |
| [2026-11-15_target90_colab](2026-11-15_target90_colab) | [RESULTS_KO.md](2026-11-15_target90_colab/RESULTS_KO.md) | 53종 애플리케이션 분류: 첫30패킷과 전체흐름 개선 실험 | 95 |
| [2026-11-15_weak8_colab](2026-11-15_weak8_colab) | [RESULTS_KO.md](2026-11-15_weak8_colab/RESULTS_KO.md) | 취약 8종 개선 실험 결과 | 84 |
| [2026-11-16_feedback_followup](2026-11-16_feedback_followup) | [PROTOCOL.md](2026-11-16_feedback_followup/PROTOCOL.md) | 2026-11-16 피드백 후속 실험 | 46 |
| [2026-11-18_additional_comparison](2026-11-18_additional_comparison) | [PROTOCOL.md](2026-11-18_additional_comparison/PROTOCOL.md) | 추가 날짜에서 비교하는 방법 | 4 |
| [2026-11-18_audit_transfer](2026-11-18_audit_transfer) | [PROTOCOL.md](2026-11-18_audit_transfer/PROTOCOL.md) | 월 500건 점검의 외부 검증 • 점수 계산 전 확정 | 6 |
| [2026-11-18_final_headtohead](2026-11-18_final_headtohead) | — | — | 26 |
| [2026-11-18_novelty_probe](2026-11-18_novelty_probe) | — | — | 4 |
| [2026-11-18_original_30pkt](2026-11-18_original_30pkt) | — | — | 9 |
| [2026-11-18_pairwise_quic](2026-11-18_pairwise_quic) | [결과.md](2026-11-18_pairwise_quic/결과.md) | 혼동하는 서비스 쌍의 패킷을 다시 살펴보면 다음 달 분류가 좋아질까? | 5 |
| [2026-11-18_quic_tls_comparison](2026-11-18_quic_tls_comparison) | — | — | 15 |
| [2026-11-18_report_followup](2026-11-18_report_followup) | [RESULTS_KO.md](2026-11-18_report_followup/RESULTS_KO.md) | 최종보고서 피드백 이후 추가 실험 결과 | 52 |
| [2026-11-18_review_demo](2026-11-18_review_demo) | [README.md](2026-11-18_review_demo/README.md) | QUIC 관리자 검토 시연 | 6 |
| [2026-11-19_ads_drift](2026-11-19_ads_drift) | [PROTOCOL.md](2026-11-19_ads_drift/PROTOCOL.md) | 53종 오류와 시간 이동 실험 | 158 |
| [2026-11-19_app_classifier](2026-11-19_app_classifier) | — | — | 28 |
| [2026-11-19_review_budget](2026-11-19_review_budget) | [RESULTS.md](2026-11-19_review_budget/RESULTS.md) | 확인 건수·규모·보정 추정 결과 (2026-11-19) | 2 |
| [2026-11-20_itc_final](2026-11-20_itc_final) | [RESULTS.md](2026-11-20_itc_final/RESULTS.md) | ITC 모바일 자료: 최종 모델로 다시 잰 결과 (2026-11-20) | 1 |

## 최종 모델 (11/21–11/24)

넓은 분류층 → 도메인 분해 CNN → 재판정기 v2 → 최종 92.34 / 대표 92.25, 경량판 증류. 정리본은 [`final/`](../final).

| 폴더 | 요약 문서 | 내용 | 코드 파일 |
|---|---|---|---:|
| [2026-11-21_final_recipe_cohorts](2026-11-21_final_recipe_cohorts) | [결과.md](2026-11-21_final_recipe_cohorts/결과.md) | 최종 모델로 다시 학습한 서비스 구성별 성능 | 10 |
| [2026-11-21_macro95](2026-11-21_macro95) | [결과.md](2026-11-21_macro95/결과.md) | 12개월·53종 QUIC 서비스 분류에서 Macro-F1을 높이는 학습 | 5 |
| [2026-11-21_midterm_all_months](2026-11-21_midterm_all_months) | [결과.md](2026-11-21_midterm_all_months/결과.md) | 중간발표 서비스 구성별 12개월 분류 성능 | 15 |
| [2026-11-21_position_receptive_field](2026-11-21_position_receptive_field) | [RESULTS_KO.md](2026-11-21_position_receptive_field/RESULTS_KO.md) | 위치 정보·수용영역·깊이·분류층 비교 결과 | 5 |
| [2026-11-21_widehead_final](2026-11-21_widehead_final) | [결과.md](2026-11-21_widehead_final/결과.md) | 최종 전체 흐름 모델에 넓은 분류층 적용 (1시드) | 7 |
| [2026-11-22_background_exclusion](2026-11-22_background_exclusion) | [결과.md](2026-11-22_background_exclusion/결과.md) | 배경 3종을 제외하면 50개 서비스를 얼마나 잘 구분하는가 | 2 |
| [2026-11-22_confusion_anatomy](2026-11-22_confusion_anatomy) | [결과.md](2026-11-22_confusion_anatomy/결과.md) | 헷갈리는 서비스 해부와 새 알고리즘 후보 | 10 |
| [2026-11-22_domain_cnn](2026-11-22_domain_cnn) | [결과.md](2026-11-22_domain_cnn/결과.md) | 도메인 분해 학습 (+ 응답 덩어리 특징) CNN | 13 |
| [2026-11-22_info_limit](2026-11-22_info_limit) | [결과.md](2026-11-22_info_limit/결과.md) | 자주 헷갈리는 서비스 쌍의 정보 한계 진단 | 1 |
| [2026-11-22_matched_weak20](2026-11-22_matched_weak20) | [결과.md](2026-11-22_matched_weak20/결과.md) | 흐름의 패킷 수와 전송량을 맞춰 학습했을 때의 53종 분류 성능 | 7 |
| [2026-11-22_reranker_v2](2026-11-22_reranker_v2) | [결과.md](2026-11-22_reranker_v2/결과.md) | 보정기 v2: 희귀 서비스 데이터 보강 + 덩어리·헤더 특징 | 9 |
| [2026-11-22_train51](2026-11-22_train51) | [결과.md](2026-11-22_train51/결과.md) | 배경 3종을 기타로 합쳐 51종으로 처음부터 학습한 결과 | 18 |
| [2026-11-22_widehead_macro95](2026-11-22_widehead_macro95) | [결과.md](2026-11-22_widehead_macro95/결과.md) | 넓은 분류층 모델 위에 서비스별 보정기 다시 학습하기 | 25 |
| [2026-11-23_balanced_7755](2026-11-23_balanced_7755) | [결과.md](2026-11-23_balanced_7755/결과.md) | 서비스당 같은 수로 학습하기 (균등 자료 대조 실험) | 9 |
| [2026-11-23_final_result](2026-11-23_final_result) | [결과.md](2026-11-23_final_result/결과.md) | 최종 결과 (2026-11-23): 53종 Macro-F1 92.34 | 0 |
| [2026-11-24_distill53](2026-11-24_distill53) | [결과.md](2026-11-24_distill53/결과.md) | QUIC 53종 최종 교사 최적화와 학생 모델 증류 | 21 |

## 후속 분석 (11/25–12/7)

통신량 재계산, 과거→미래 달 시험, 특징 시각화, 운영사별 서버 지문 분석.

| 폴더 | 요약 문서 | 내용 | 코드 파일 |
|---|---|---|---:|
| [2026-11-25_traffic_9225](2026-11-25_traffic_9225) | [결과.md](2026-11-25_traffic_9225/결과.md) | 92.25 모델 기준 통신량(바이트 비중) 오차 재계산 (2026-11-25) | 2 |
| [2026-11-27_domain_gain_anatomy](2026-11-27_domain_gain_anatomy) | [README.md](2026-11-27_domain_gain_anatomy/README.md) | 도메인 분해 학습의 이득은 어디서 왔나 (2026-11-27, 재집계만) | 1 |
| [2026-11-27_overnight_paper](2026-11-27_overnight_paper) | [PROTOCOL.md](2026-11-27_overnight_paper/PROTOCOL.md) | 밤샘 논문화 실험 (2026-11-27 밤 ~ 11-28 아침) | 25 |
| [2026-11-27_share_estimation_feasibility](2026-11-27_share_estimation_feasibility) | [결과.md](2026-11-27_share_estimation_feasibility/결과.md) | 라벨 예산 기반 바이트 비중 추정: 하루 가능성 확인 결과 (2026-11-27) | 2 |
| [2026-11-28_past_future](2026-11-28_past_future) | [결과.md](2026-11-28_past_future/결과.md) | 현재 구조로 과거 달 학습 → 미래 달 시험 결과 (2026-11-28) | 71 |
| [2026-12-06_feature_viz](2026-12-06_feature_viz) | [server_fingerprint_check.md](2026-12-06_feature_viz/server_fingerprint_check.md) | 작은 패킷 크기 = 서버 소프트웨어 지문인가 (2026-12-06 확인) | 6 |
| [2026-12-06_server_fingerprint](2026-12-06_server_fingerprint) | [결과.md](2026-12-06_server_fingerprint/결과.md) | 운영사별 서버 지문 변화 탐색과 성능 하락 대조 (2026-12-06~07) | 11 |

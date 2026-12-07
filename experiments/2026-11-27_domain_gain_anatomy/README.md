# 도메인 분해 학습의 이득은 어디서 왔나 (2026-11-27, 재집계만)

`uv run -q --with numpy python domain_gain.py <experiments 경로>` 를 실행하면 `output.txt`가 나온다.

- 비교 대상: 같은 시드의 넓은 분류층(`2026-11-21_widehead_final/results/{all53,w816,w817}`)과 도메인 분해(`2026-11-22_domain_cnn/results/g815~g817`)
- 평가 자료: 주 시험 2,371,448건, 재판정기 적용 전 결과

## 결과

- 평균 ΔF1은 +0.46%p였다. 3개 시드 모두에서 오른 서비스는 32/53개였다.
- 서비스 안의 도메인 다양성(묶음 빈도의 지수 엔트로피)에 따라 나눠 보면 다음과 같다.
  - 다양성 2 이하(28종): +0.22%p
  - 다양성 2~5(11종): +0.93%p
  - 다양성 5 초과(14종): +0.55%p
  - 이득은 주로 정밀도에서 나왔다.
- 다양성 및 묶음 수와의 Spearman 상관은 0.11~0.12로 약했다.
- 가장 크게 오른 서비스(시드 평균): joinhoney +5.4, usercentrics +3.8, google-translate +2.0
- 내린 서비스는 묶음이 1~2개인 drive −0.5, cdnjs −0.6, messenger −0.7이었다.
- 가장 많이 줄어든 오답 방향(시드 평균 건수)은 다음과 같다.
  - google-background → google-ads −1,296
  - google-background → google-www −730
  - google-ads → default-background −583
  - google-gstatic → google-fonts −481

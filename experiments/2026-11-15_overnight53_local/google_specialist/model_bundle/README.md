# 구글 계열25종 전용 CNN

Google24서비스와google-background를 구분한다. Google 여부를 이미 알고 있는 입력만 받아야 하며, 비구글 거절 모델이 아니다. 시간 제외/포함 모델을 모두 저장했다. 53종 주모델을 대체하도록 배포한 것은 아니다.

입력은N×3×30 NumPy 배열, 채널은IPT(ms),DIR(+1/-1,패딩0),UDP페이로드 크기(byte)다. 첫IPT는0, 부족한 패킷은0으로 패딩한다. 범위와 전처리는 기존53종 모델과 같다.

```sh
python -m pip install -r requirements.txt
python predict.py input.npy --track no_ipt --output predictions.csv
python predict.py input.npy --track with_ipt --device mps --output predictions_time.csv
```

별도새학습, 서비스당최대3만개,656601행,22640update. 기존53종48000update와 클래스별 기대 표본 노출을 근사적으로 맞췄다. 평가는 기존test의Google부분530540행이며 새로운 독립시험은 아니다. CNNbackbone/공개 초기화는CESNET 연구 기반이다. [모델 구현](https://github.com/CESNET/cesnet-models), [공개 데이터](https://zenodo.org/records/17249078), [특징 정의](https://cesnet.github.io/cesnet-datazoo/features/).

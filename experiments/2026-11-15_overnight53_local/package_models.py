"""Export frozen primary models and their exact decision rules for local inference."""
import argparse
import importlib.metadata
import shutil
from evaluate import *


def main():
    p=argparse.ArgumentParser();p.add_argument('--freeze',default=str(HERE/'frozen_selection.json'));a=p.parse_args()
    freeze=json.loads(Path(a.freeze).read_text());out=HERE/'model_bundle'
    assert not (out/'bundle.json').exists(),'Preserve a completed bundle'
    out.mkdir(exist_ok=True);classes=json.loads((DATA/'manifest.json').read_text())['classes']
    tracks={**freeze['primary'],**freeze.get('singles',{})};models={}
    for track,name in tracks.items():
        rec=next(r for r in freeze['candidates'] if r['run']==name)
        run=Path(rec['run_path']);ck=checkpoint(run);bias=Path(rec['bias_file'])
        assert sha(ck)==rec['checkpoint_sha256'] and sha(bias)==rec['bias_sha256']
        assert (HERE/'full_test'/name/'metrics.json').exists(),f'First evaluate {name}'
        dest=out/track;dest.mkdir(exist_ok=True)
        shutil.copy2(ck,dest/'model.pt');shutil.copy2(bias,dest/'bias.json')
        for fn in ['overall.csv','services.csv','metrics.json','evaluation.json']:
            shutil.copy2(HERE/'full_test'/name/fn,dest/fn)
        models[track]=dict(run=name,checkpoint=f'{track}/model.pt',bias=f'{track}/bias.json',
            checkpoint_sha256=rec['checkpoint_sha256'],bias_sha256=rec['bias_sha256'])
    for fn in ['core.py','evaluate.py']:
        shutil.copy2(HERE/fn,out/fn)
    shutil.copy2(HERE/'bundle_predict.py',out/'predict.py')
    shutil.copy2(a.freeze,out/'frozen_selection.json')
    versions={n:importlib.metadata.version(n) for n in ['torch','numpy','cesnet-models']}
    (out/'requirements.txt').write_text('\n'.join(f'{k}=={v}' for k,v in versions.items())+'\n')
    dump(out/'bundle.json',dict(classes=classes,models=models,versions=versions,
        input_shape=['N',3,30],channels=['IPT_ms','DIR','UDP_payload_SIZE_bytes'],
        source_sha256={f:sha(out/f) for f in ['core.py','evaluate.py','predict.py']},
        confidence='Decision biases optimize Macro-F1; outputs are class decisions, not calibrated confidence probabilities.'))
    (out/'README.md').write_text('''# 로컬 53범주 분류 모델

`no_ipt`와 `with_ipt`는 선택 데이터를 보고 고정한 두 기본 트랙이다. `single_*`는 단일 모델 대안이다. `bundle.json`에 실제 모델 이름과 체크섬을 기록했다. 각 폴더의 `overall.csv`, `services.csv`가 최종 테스트 결과다.

보고된 성능을 재현하려면 체크포인트와 `bias.json`을 함께 적용해야 한다. 아래 `predict.py`가 전처리와 판정 보정을 모두 수행한다.

```sh
python -m pip install -r requirements.txt
python predict.py input.npy --track no_ipt --output predictions.csv
python predict.py input.npy --track with_ipt --device mps --output predictions_timing.csv
```

입력은 NumPy `N×3×30` 배열이며 채널 순서는 **시간간격(ms), 방향, UDP 페이로드 길이(byte)**다. 패킷 내용 바이트를 넣지 않는다. 첫30개를 시간 순서대로 넣고, 부족한 패킷은 세 채널 모두0으로 채운다. 방향은 원 데이터의 양방향 흐름 기준 +1/-1을 유지하고 첫 패킷 시간간격은0으로 만든다. 시간간격은0..65000ms, 유효 패킷 길이는1..1500byte로 clip한다. 기존 CESNET 파일은 정수ms지만 추론 함수는 소수ms도 받는다. Ethernet/IP/UDP 헤더를 길이에 더하지 않는다.

시간 제외 모델은 시간 채널을 사용하지 않으므로0으로 넣어도 된다. 시간 포함 모델은 같은 추출 단위/방향 기준이 필요하다. 현재 API는 이미 추출한 패킷 메타데이터를 받으며 PCAP parser나 실시간 flow timeout 처리는 포함하지 않는다.

30패킷을 관측하거나 짧은 흐름이 종료된 경우의 입력을 평가했다. 아직 진행 중인 긴 흐름의 앞부분만 넣어 조기 판정하는 성능은 별도로 검증하지 않았다. 설치·실행 명령은 이 묶음 폴더에서 사용하며, Python3.12 환경에서 확인했다.

```python
from predict import Predictor
model = Predictor(track='no_ipt')
class_ids = model.predict(first30_array)
service_names = [model.classes[i] for i in class_ids]
```

53종 중 하나를 출력하는 closed-set 모델이다. 미지의 서비스 거절 성능이나 다른 수집 위치의 성능을 검증한 모델은 아니다. 최종 테스트는 같은 코퍼스의12개월을 섞어 정확히 같은 크기·방향 입력 그룹을 분리한 평가다. 자연 빈도 일반 Macro-F1을 사용하며, 월별로 없는 클래스도53개 평균에0으로 포함한다. 판정 보정은 Macro-F1 목적이며 확률 보정을 의미하지 않는다. CPU/MPS/CUDA의 수치 오차로 경계 사례가 달라질 수 있다.

학습은 별도 캠페인 디렉터리의 `train.py`와 각 run의 `protocol.json`, `source/`를 참조한다. 이 추론 묶음은 공개 사전학습 파일이나 원본 학습 데이터 없이 저장된 모델 가중치로 동작한다.

공개 기반 자료: [CESNET-QUICEXT-25 데이터](https://zenodo.org/records/17249078), [CESNET 모델 구현](https://github.com/CESNET/cesnet-models), [공개 전이학습 연구·구현](https://github.com/CESNET/tc-transfer), [입력 특징 정의](https://cesnet.github.io/cesnet-datazoo/features/). CNN backbone과 공개 초기화는 CESNET 연구를 기반으로 한다. 이번 작업은 새53종 읽기층·미세조정, 직접 구현한 방향 관계 모델과 고정 결합, 판정 보정을 평가한 것이며 CNN 구조 전체를 새로 발명했다는 주장은 아니다.
''',encoding='utf-8')
    print('BUNDLE',str(out),list(models),flush=True)


if __name__=='__main__':main()

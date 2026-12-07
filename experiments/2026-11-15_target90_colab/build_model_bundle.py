from pathlib import Path
import json,shutil,hashlib
r=Path(__file__).resolve().parent;out=r/'model_bundle';f=json.loads((r/'frozen_final.json').read_text());out.mkdir(exist_ok=True)
def sha(p):return hashlib.file_digest(Path(p).open('rb'),'sha256').hexdigest()
tracks={}
for rec in f['candidates']:
 if not rec['tag'].startswith(('first30_','whole_flow_')):continue
 folder=out/rec['tag'];folder.mkdir(exist_ok=True)
 for key,name in [('checkpoint','model.pt'),('bias_file','bias.json')]:
  hashkey='bias_sha256' if key=='bias_file' else 'checkpoint_sha256'
  assert sha(r/rec[key])==rec[hashkey]
  shutil.copy2(r/rec[key],folder/name)
 tracks[rec['tag']]={**rec,'checkpoint':f"{rec['tag']}/model.pt",'bias_file':f"{rec['tag']}/bias.json"}
for name in ['core.py','evaluate.py','flow_core.py','stats_model.py','hybrid_core.py','residual_tree.py','inference_api.py','macos_python.py']:
 shutil.copy2(r/name,out/name)
manifest=dict(tracks=tracks,classes=json.loads((r/'data/manifest.json').read_text())['classes'],freeze_sha256=sha(r/'frozen_final.json'),
 ppi_channels=['IPT milliseconds clamped0..65000','direction -1/0/+1','size bytes integer0..1500'],
 flowstats37_order=['BYTES','BYTES_REV','PACKETS','PACKETS_REV']+[f'PHIST_SRC_SIZES[{i}]' for i in range(8)]+[f'PHIST_DST_SIZES[{i}]' for i in range(8)]+['DURATION_seconds']+[f'PHIST_SRC_IPT[{i}]' for i in range(8)]+[f'PHIST_DST_IPT[{i}]' for i in range(8)],
 source_hashes={n:sha(out/n) for n in ['core.py','evaluate.py','flow_core.py','stats_model.py','hybrid_core.py','residual_tree.py','inference_api.py','macos_python.py']},
 feature_reference='https://cesnet.github.io/cesnet-datazoo/features/',
 runtime='Trained on Colab Python3.13.16,torch2.14.1+cu130,numpy2.4.6,cesnet-models0.4.1,xgboost3.4.1')
(out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
(out/'requirements.txt').write_text('numpy>=2.4,<3\ntorch>=2.14,<3\ncesnet-models==0.4.1\nxgboost==3.4.1\n')
(out/'README_KO.md').write_text('''# 53개 서비스 분류 모델

`first30_no_ipt`, `first30_with_ipt`, `whole_flow_no_ipt`, `whole_flow_with_ipt`의4개 트랙입니다. 첫30패킷 조기분류와 전체흐름 관측은 별도 조건입니다. 시간 제외 모델은 패킷 시간간격·전체흐름 지속시간·시간 히스토그램을 사용하지 않습니다.

```python
import numpy as np
from inference_api import Predictor
model = Predictor("first30_no_ipt", device="cpu")
y = model.predict(ppi)  # ppi:[N,3,30]; 채널은 IPT_ms, 방향, 크기
labels = [model.classes[i] for i in y]
# whole_flow 모델에는 두 번째 인자로 flowstats37:[N,37]을 전달합니다.
```

Apple Silicon에서는 `device="mps"`를 쓰면 CNN은 Apple GPU, 통계트리는 CPU에서 실행됩니다. macOS의 PyTorch/XGBoost OpenMP 충돌을 피하려면 위 예제를 파일로 저장한 후 `python macos_python.py your_script.py`로 실행하세요. 이 실행에만 PyTorch에 포함된 OpenMP 라이브러리를 지정하며 시스템 설정은 바꾸지 않습니다. Linux에서는 일반 Python 실행과 `device="cuda"`를 사용할 수 있습니다.

학습과 같은 CESNET 정규화가 필요합니다. 패딩은0, 방향±1, 크기는 전송계층 페이로드 길이를 정규화한 정수0..1500, 시간간격은ms단위0..65000입니다. 원래 흐름의 처음30패킷을 순서대로 넣습니다. 전체흐름37특징의 정확한 순서는 manifest.json에 있습니다. 히스토그램은 [CESNET 공식 특징 정의](https://cesnet.github.io/cesnet-datazoo/features/)의8개 로그 구간과 exporter 규칙을 따라야 하며, 첫30패킷에서 계산한20/37통계를 대신 넣으면 안 됩니다. IP·도메인·SNI·페이로드는 입력하지 않습니다.

출력은53개 클래스 중 하나입니다. 클래스별·관측길이별 점수 보정까지 포함합니다. 보정된 점수를 확률이나 보증된 신뢰도로 해석하지 않습니다. 전체 월을 섞은 같은 코퍼스 검증이며, 새 관측 위치나 미래 월의 성능 보장은 아닙니다. 상세 결과와90% 달성 여부는 상위 폴더의 RESULTS_KO.md를 확인하세요.
''')
print('BUNDLE_BUILT',out,len(tracks))

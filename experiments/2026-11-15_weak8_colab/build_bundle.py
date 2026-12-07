"""Assemble deployable selected tracks plus new/legacy comparison versions."""
from pathlib import Path
import json,shutil,hashlib,zipfile,csv
H=Path(__file__).resolve().parent;OLD=H.parent/'2026-11-15_target90_colab/model_bundle'
def sha(p):return hashlib.file_digest(Path(p).open('rb'),'sha256').hexdigest()
def main():
    frozen=json.loads((H/'frozen.json').read_text());out=H/'model_bundle';out.mkdir(exist_ok=True)
    files={'core.py','features.py','context_model.py'}
    for name in files:assert sha(H/name)==frozen['source_sha256'][name], 'Frozen inference source differs: '+name
    for r in frozen['models'].values():
        files.update([r['bias_file'],f'assets/{r["cnn"]}_{r["arm"]}.pt'])
        if r['tree_weight']:files.add(f'runs/{r["run"]}/'+('model.cbm' if r['learner']=='catboost' else 'model.ubj'))
    for f in files:
        dest=out/f;dest.parent.mkdir(exist_ok=True,parents=True);shutil.copy2(H/f,dest)
    shutil.copy2(H/'bundle_inference.py',out/'inference_api.py')
    for f in ['evaluate.py','flow_core.py','stats_model.py','hybrid_core.py','residual_tree.py','macos_python.py']:shutil.copy2(OLD/f,out/f)
    shutil.copy2(OLD/'inference_api.py',out/'legacy_inference.py')
    legacy=out/'legacy';legacy.mkdir(exist_ok=True);shutil.copy2(OLD/'manifest.json',legacy/'manifest.json')
    for track in frozen['models']:
        (legacy/track).mkdir(exist_ok=True)
        for f in ['model.pt','bias.json']:shutil.copy2(OLD/track/f,legacy/track/f)
    spec=json.loads((OLD/'manifest.json').read_text());source={p.name:sha(p) for p in out.glob('*.py')}
    manifest=dict(models=frozen['models'],deployment=frozen['deployment'],classes=spec['classes'],ppi_channels=spec['ppi_channels'],flowstats37_order=spec['flowstats37_order'],visible_quic_fields=['QUIC_CLIENT_VERSION','QUIC_VERSION','QUIC_TOKEN_LENGTH','QUIC_ZERO_RTT'],quic_packet_flags={'initial':1,'zero_rtt':2,'handshake':4,'retry':8,'version_negotiation':16,'quic_bit':128},inference_source_sha256=source,frozen_sha256=sha(H/'frozen.json'),selection_note='Default version chosen on full selection, never on confirmation; version=new exposes each fixed challenger for comparison')
    (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    (out/'requirements.txt').write_text('numpy>=2.0\ntorch>=2.6\ncesnet-models==0.4.1\nxgboost>=3.2\n'+('catboost==1.2.10\n' if any(r.get('learner')=='catboost' for r in frozen['models'].values()) else ''))
    (out/'README_KO.md').write_text('''# 취약8 후속 분류 모델

패킷 내용·주소·도메인 없이53종을 예측한다. 학습은 Colab에서 수행했다.
`version="selected"`는 새 확인셋을 열기 전에 validation으로 고른 모델을 사용한다.
`version="new"`와 `version="legacy"`로 이번 후보와 이전 모델을 비교할 수 있다.

```python
from inference_api import Predictor
model = Predictor("whole_flow_with_ipt", device="cpu")
labels = model.predict(ppi, flowstats37)
names = [model.classes[i] for i in labels]
```

트랙은 `first30_no_ipt`, `first30_with_ipt`, `whole_flow_no_ipt`,
`whole_flow_with_ipt`다. 첫30 트랙에는 `flowstats37`을 생략할 수 있다.
이번 새 후보의 필요한 입력은 다음과 같다.

|트랙|입력|
|---|---|
|first30_no_ipt|ppi|
|first30_with_ipt|ppi + quic_packets=유형30개|
|whole_flow_no_ipt|ppi + flowstats37 + quic_metadata=헤더요약4개|
|whole_flow_with_ipt|ppi + flowstats37|

시간 제외 트랙은 PPI의 시간 채널과 flowstats37의 시간 관련 열을 사용하지 않는다.
PPI는[N,3,30]이고 순서는 IPT밀리초,방향,크기다. 패딩은0,
방향은±1,크기는0..1500 정수,IPT는0..65000이다.
전체흐름37열의 정확한 순서는 manifest.json의 flowstats37_order를 따른다.
바이트·패킷·히스토그램은 원래 계수이며 DURATION_seconds는 초 단위다.
히스토그램 구간은 CESNET PHIST 정의를 사용한다: https://cesnet.github.io/cesnet-datazoo/features/
전체흐름 특징과 첫30패킷에서 계산한 통계는 다르다.
통계 트리 또는 신경망의 scope가`visible`이나`events_full`인 새 후보는 QUIC_CLIENT_VERSION, QUIC_VERSION,
QUIC_TOKEN_LENGTH, QUIC_ZERO_RTT 순서의 정수[N,4]를 추가로 요구한다.
이는 토큰 값이 아니라 길이, 0-RTT의 시간값이 아니라 패킷 수다.
context_events 모델은 첫30패킷의 QUIC_PACKETS 비트맵 정수[N,30]도 요구한다.
Initial1,0-RTT2,Handshake4,Retry8,VersionNegotiation16,QUIC bit128의 OR 값이다.
QUIC_MULTIPLEXED, SNI와 TLS 내용은 입력에 포함하지 않는다.
다른 모델에는 해당 추가 입력을 생략할 수 있다. 버전은 원래 uint32 값을 전달한다.
버전 필드는 uint32/uint64 배열로 보존한다. float32로 먼저 변환하면 버전 값의 정밀도를 잃을 수 있다.
macOS에서 PyTorch/XGBoost OpenMP가 충돌하면 동봉 macos_python.py를 사용한다.

성능과90%달성 여부는 상위 RESULTS_KO.md와 overall_results.csv를 확인한다.
이 폴더를 제공했다는 사실 자체가90%달성을 뜻하지 않는다.
''',encoding='utf8')
    measured=list(csv.DictReader((H/'overall_results.csv').open()))
    with (out/'README_KO.md').open('a') as f:
        f.write('\n## 고정 후 확인한 성능\n\n기존 M·XS에 없는 원본 행의 확인셋에서 전체50서비스+3배경을 모두 유지했다. 모델 선택은 이 확인셋을 열기 전에 개발 검증으로 끝냈다. 아래는 동일 표본에서의 비교다.\n\n|트랙|이전 Macro-F1|새 후보 Macro-F1|검증에서 고른 기본값|\n|---|---:|---:|---|\n')
        for track in frozen['models']:
            a=next(r for r in measured if r['cohort']=='natural_confirmation' and r['track']==track and r['version']=='legacy')
            b=next(r for r in measured if r['cohort']=='natural_confirmation' and r['track']==track and r['version']=='new')
            f.write(f'|{track}|{float(a["macro_f1_pct"]):.4f}%|{float(b["macro_f1_pct"]):.4f}%|{frozen["deployment"][track]["source"]}|\n')
        f.write(f'\n시험 표본 수: {int(b["rows"]):,}행. 사전에 고른 주 트랙: `{frozen["primary_track"]}`. 같은 수집 환경의 자료이며 외부 네트워크 성능이나 학습 시드 변동까지 검증한 것은 아니다. 첫30 모델과 전체흐름 모델은 필요한 관측 시간이 다르다.\n\n자료: [CESNET-QUICEXT-25](https://zenodo.org/records/17249078). 기반 모델: [CESNET models](https://github.com/CESNET/cesnet-models). 서비스 라벨·주소·SNI·행ID를 예측 입력으로 전달하면 안 된다.\n')
        overlap=json.loads((H/'confirmation_overlap_audit.json').read_text())['natural_confirmation']
        f.write(f'\n신규 시험 행 중 {overlap["historical_selection_pattern_pct"]:.2f}%는 과거 XS 검증에 있던 첫30 크기·방향 패턴을 공유한다. 이번53종 지도학습 풀의 패턴과는 중복이 없다. 공개 기반 모델의2022년 사전학습 자료까지 중복 검증한 것은 아니다. 완전히 새로운 패턴만의 평가와는 다르며, 별도 M 새 패턴 확인셋 결과는 상위 보고서에 함께 제공한다.\n')
        if (H/'bundle_verification.json').exists():
            checks=json.loads((H/'bundle_verification.json').read_text())
            assert all(v['mismatches']==0 for v in checks['rows'] if v['version']=='new')
            f.write('\n## 로컬 실행 확인과 제한\n\n새 기본 모델4개는 각각 M 새 패턴 확인셋의4096행에서 보관한 Colab GPU 예측과 CPU 예측이 전부 일치했다. 시간 제외 모델의1024행에 대해 패킷간 시간과 전체흐름 시간 통계를 바꿔도 예측은 동일했다. 이 표본의 일치가 모든 입력에서의 수치적 동일성을 보장하지는 않는다.\n\n비교용 이전 whole_flow_with_ipt 모델은4096행 중1행에서 CPU 예측과 보관한 GPU 예측이 달랐다. 이전 배포 폴더를 그대로 실행해도 동일한 CPU 결과가 나와 이번 포장 코드만의 문제는 아니었다. GPU 원점수는 세션 종료로 회수하지 못했으므로 차이의 원인을 확정하지 않았다. 따라서 새/이전8개 모델 전체의 완전 일치 검사는 통과하지 않았으며, 이전 모델의 CPU 점수와 보고서의 Colab 점수를 완전히 동일하다고 주장하지 않는다. 보고서의 성능 수치는 보관한 Colab 예측으로 계산했다. 동봉 verification.json과 legacy_parity_*.json에 실제 결과를 기록했다.\n')
            shutil.copy2(H/'bundle_verification.json',out/'verification.json')
            for name in ['legacy_parity_current.json','legacy_parity_original.json']:shutil.copy2(H/name,out/name)
    with zipfile.ZipFile(H/'model_bundle.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts:z.write(p,p.relative_to(H))
    print('BUNDLE_WRITTEN',sha(H/'model_bundle.zip'),(H/'model_bundle.zip').stat().st_size,flush=True)
if __name__=='__main__':main()

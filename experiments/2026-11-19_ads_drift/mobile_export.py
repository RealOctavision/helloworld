"""Export the source-only reference bank and verify all 565 held-setup predictions."""
from itc_adapt import *
from deployment import R
from mobile_runtime import MobileClassifier
import zipfile,tempfile,subprocess
ROOT=P.parents[1]
def main():
    c=json.loads((D/'adapt_lock.json').read_text());best=c['selection'];o=c['choices'][best]['setting']
    assert best=='capture' and o[1]==0
    with np.load(D/'cohort.npz') as a:v=dict(a)
    src=np.flatnonzero(np.isin(v['site'],['A','B','E']));tar=np.flatnonzero(np.isin(v['site'],['C','D']))
    old,h,f=inputs(v['X'].astype('f4'),v['s'].astype('f4'),v['extra'].astype('f4'))
    model=ROOT/'research/2026-09-22_plan_support/models'/Model_30pktTCNET_256_Weights.DEFAULT.value.file_name
    source_labels=v['y'][src];caps=v['capture'][src]
    dst=R/'모바일망_적응예제.zip';R.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory() as td:
        w=Path(td);np.savez_compressed(w/'reference.npz',embedding=h[src],label=source_labels,capture=np.unique(caps,return_inverse=True)[1].astype('i2'),temperature=o[2],mix=o[3])
        with np.load(D/'adapt_predictions.npz') as a:ref=a[best];assert np.array_equal(a['rows'],tar)
        engine=MobileClassifier(ROOT,w/'reference.npz',model);got=engine.predict(v['X'][tar],v['s'][tar],v['extra'][tar])
        assert np.array_equal(got,ref)
        from mobile_verified import VerifiedMobileClassifier
        ver=VerifiedMobileClassifier(ROOT,w/'reference.npz',model,D/'verification_bank.npz')
        extra_predictions=ver.predict(v['X'][tar],v['s'][tar],v['extra'][tar]);assert np.array_equal(extra_predictions,np.load(D/'verification_prediction.npy'))
        examples=tar[np.linspace(0,len(tar)-1,16,dtype='i4')];np.savez(w/'example.npz',**{k:v[k][examples] for k in ('X','s','extra')})
        note='''# 공개 모바일 망 사이의 서비스 분류 예제

연구 분류기 압축을 먼저 푼다. 이 예제에는 A·B·E 환경의 296개 흐름에서 계산한 임베딩, 정답 서비스, 이름을 지운 캡처 번호와 CESNET 도메인 임베딩 가중치가 들어 있다. C·D 환경 정답은 학습에 쓰지 않았다. 같은 서비스와 같은 캡처에서 나온 여러 관측은 가장 가까운 하나만 반영한다.

```sh
python mobile_runtime.py /path/to/extracted-research-classifier example.npz predictions.npy
```

연구 분류기에 포함된 requirements.txt를 사용한다. macOS에서 OpenMP 라이브러리가 충돌하는 환경에서는 연구 분류기의 macos_python.py를 Python과 mobile_runtime.py 사이에 넣고 -B를 지정한다. 배열 형식과 클래스 순서는 연구 분류기의 schema.json과 classes.json에 있다.

공개 자료는 ITC 데이터 세트와 CESNET의 30pktTCNET을 사용했다. 데이터 출처 및 연구자 정보는 https://doi.org/10.1186/s13104-024-06817-5 와 https://cesnet.github.io/cesnet-models/ 에서 확인할 수 있다.
'''
        note+='\n흐름 쌍의 유사도를 A·B·E에서 학습한 버전은 위 명령의 mobile_runtime.py를 mobile_verified.py로 바꾸어 실행한다. 같은 C·D 표본에서 두 방법의 정확도는 61.42%와 63.01%였다.\n'
        with zipfile.ZipFile(dst,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as zip:
            zip.write(P/'mobile_verified.py','mobile_verified.py');zip.write(P/'packet_landmarks.py','packet_landmarks.py');zip.write(D/'verification_bank.npz','verification.npz')
            zip.write(P/'mobile_runtime.py','mobile_runtime.py');zip.write(w/'reference.npz','reference.npz');zip.write(w/'example.npz','example.npz')
            zip.write(ROOT/'research/2026-09-22_plan_support/reference/models_LICENCE','CESNET-LICENCE');zip.write(model,'domain_embedding.pth');zip.writestr('사용법.md',note)
        clean=w/'standalone'
        with zipfile.ZipFile(dst) as zip:zip.extractall(clean)
        subprocess.run([sys.executable,str(BUNDLE/'macos_python.py'),'-B',str(clean/'mobile_runtime.py'),str(ROOT),str(clean/'example.npz'),str(clean/'answer.npy')],check=True,cwd=clean)
        assert np.array_equal(np.load(clean/'answer.npy'),got[np.linspace(0,len(tar)-1,16,dtype='i4')])
        subprocess.run([sys.executable,str(BUNDLE/'macos_python.py'),'-B',str(clean/'mobile_verified.py'),str(ROOT),str(clean/'example.npz'),str(clean/'verified.npy')],check=True,cwd=clean)
        assert np.array_equal(np.load(clean/'verified.npy'),extra_predictions[np.linspace(0,len(tar)-1,16,dtype='i4')])
        dump(D/'adapt_package.json',dict(rows=len(got),verification_rows=len(extra_predictions),verification_cli_rows=len(examples),prediction_mismatches=0,cli_checked=len(examples),bytes=dst.stat().st_size,reference_bytes=(w/'reference.npz').stat().st_size,sha256=hashlib.sha256(dst.read_bytes()).hexdigest(),source_labels=len(src),model=best))
    rng=np.random.default_rng(62819);rates={};yt=v['y'][tar];ct=v['capture'][tar];base=old[tar].argmax(1)
    for n in (30,75,150,len(src)):
        rec=[]
        for _ in range(40 if n<len(src) else 1):
            j=np.sort(rng.choice(src,n,replace=False));p=class_evidence(h[tar]@h[j].T,None,v['y'][j],v['capture'][j],'capture',o[2])
            q=(o[3]*p+(1-o[3])*softmax(old[tar],1)).argmax(1)
            m=met(yt,q,np.unique(yt));rec.append([m['accuracy'],m['f1_supported']])
        rates[n]=dict(repetitions=len(rec),average=np.mean(rec,0),q10_q90=np.quantile(rec,[.1,.9],axis=0))
    dump(D/'adapt_budget.json',dict(target=len(tar),parameter_source_labels=len(src),reference_size_curve=rates))
    print('validated cross-setup classifier',len(got),dst.stat().st_size,flush=True)
if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):main()

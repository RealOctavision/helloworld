"""Assemble the frozen primary classifier with its weights and verify it in a clean directory."""
from shared import *
from classifier import FlowClassifier
from deployment import teacher_artifacts,R
from importlib import metadata
import tempfile,zipfile,subprocess,hashlib,os,shutil
from io import BytesIO
ROOT=P.parents[1]
def artifact_files(model,name):
    paths=teacher_artifacts(model)
    if model.cycle is not None and all(v is None for v in (model.motif,model.fusion,model.chooser,model.domain,model.family)):paths.extend([P/'runs'/name/'model.pt',P/'runs'/name/'lock.json'])
    if model.repair is not None:paths.extend([P/'runs'/name.split('-')[0]/'weights.txt',P/'runs'/name.split('-')[0]/'lock.json'])
    if model.mask is not None:paths.append(P/'runs'/name/'lock.json')
    return paths
def main(choices,dry):
    fold=P/'cache/blind';n=len(read(fold,'X'));ix=np.linspace(0,n-1,24,dtype='i8')
    sample={k:np.asarray(read(fold,k)[ix]) for k in ('X','s','extra','header','events','tls_type')}
    sample['header'][:,4]=0
    expected={};required=set();modes=list(dict.fromkeys(choices))
    for name in modes:
        m=FlowClassifier(name);expected[name]=m.predict(**sample);required.update(artifact_files(m,name))
    for module in list(sys.modules.values()):
        loc=getattr(module,'__file__',None)
        if not loc:continue
        loc=Path(loc).resolve()
        if loc.is_relative_to(ROOT/'experiments') and loc.suffix=='.py':required.add(loc)
    required.add(BUNDLE/'macos_python.py');required.add(P/'classifier.py');required.add(PREV/'deploy/schema.json')
    required.update(BUNDLE/f for f in json.loads((BUNDLE/'manifest.json').read_text())['inference_source_sha256'])
    # Lazy methods absent in the short sample still need their small source modules.
    required.update(P/k for k in ('classifier.py','cycle_calibration.py','repair.py','byte_path.py','graph_ablation.py','blend.py','hidden_rivals.py','hidden_state.py','complement.py','motif.py','multi_view.py','chooser.py'))
    note='''# 53종 QUIC 애플리케이션 분류기

이 묶음은 입력 배열에서 서비스 번호를 직접 계산한다. 학습 자료를 설치할 필요가 없다. Python 3.12에서 requirements.txt의 라이브러리를 사용한다. 예제는 공개 자료의 24개 흐름이며 주소나 서버 이름을 포함하지 않는다.

```sh
python run.py flows.npz predictions.npy
```

macOS에서 OpenMP 라이브러리 충돌이 발생하는 환경에서는 다음 명령을 사용한다.

```sh
python experiments/2026-11-15_weak8_colab/model_bundle/macos_python.py -B run.py flows.npz predictions.npy
```

기본값은 패킷과 완결된 흐름 통계를 쓰는 모델이다. 헤더를 이용하는 모델은 `--model`에 아래 이름을 주고 header, events, tls_type 배열을 함께 전달한다. 입력 X는 간격(ms)·방향·크기 순서의 [N,3,30] 배열, s는 [N,37], extra는 [N,6]이다. extra는 PPI_LEN, PPI_ROUNDTRIPS, PPI_DURATION, 종료 사유 1, 종료 사유 2, 그 밖의 종료 사유 순이다. s의 순서는 schema.json에 있다. classes.json의 0번부터 52번이 출력 번호에 해당한다.
'''
    launcher="""from pathlib import Path
import runpy,sys
p=Path(__file__).resolve().parent/'experiments'/'2026-11-19_ads_drift'
sys.path.insert(0,str(p))
runpy.run_path(str(p/'classifier.py'),run_name='__main__')
"""
    buf=BytesIO();np.savez(buf,**sample);versions={}
    for lib in ['numpy','torch','scipy','scikit-learn','xgboost','lightgbm','cesnet-models','tables','joblib','threadpoolctl','matplotlib','pandas']:
        try:versions[lib]=metadata.version(lib)
        except metadata.PackageNotFoundError:pass
    with tempfile.TemporaryDirectory() as td:
        tmp=Path(td);pkg=tmp/'model.zip';clean=tmp/'clean';clean.mkdir()
        with zipfile.ZipFile(pkg,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as out:
            for path in sorted(required):
                if path.name in ['final_lock.json','schema.json']:continue
                out.write(path,str(path.relative_to(ROOT)))
            out.writestr(str((P/'final_lock.json').relative_to(ROOT)),json.dumps(dict(canonical=modes[0],extended=modes[-1] if dry else json.loads((P/'final_lock.json').read_text())['extended'],header_only=modes[-1])))
            out.writestr('run.py',launcher);out.writestr('flows.npz',buf.getvalue())
            out.writestr('classes.json',json.dumps(LABELS,indent=2));out.write(PREV/'deploy/schema.json','schema.json')
            out.write(ROOT/'research/2026-09-22_plan_support/reference/models_LICENCE','CESNET-LICENCE')
            out.writestr('requirements.txt','\n'.join(f'{lib}=={v}' for lib,v in versions.items())+'\n')
            out.writestr('사용법.md',note+'\n'+', '.join(modes)+'\n')
        with zipfile.ZipFile(pkg) as arch:arch.extractall(clean)
        env=dict(os.environ);env.pop('PYTHONPATH',None);env['PYTHONNOUSERSITE']='1'
        result={}
        for name in modes:
            child=subprocess.run([sys.executable,str(clean/(BUNDLE/'macos_python.py').relative_to(ROOT)),'-B','run.py','flows.npz','out.npy','--model',name],cwd=clean,env=env,capture_output=True,text=True)
            if child.returncode:raise RuntimeError(child.stderr[-4000:])
            pred=np.load(clean/'out.npy');assert np.array_equal(pred,expected[name]);result[name]=int(len(pred))
        receipt=dict(models=result,sha256=hashlib.sha256(pkg.read_bytes()).hexdigest(),bytes=pkg.stat().st_size,archive_source_files=len(required))
        if not dry:
            R.mkdir(parents=True,exist_ok=True);shutil.copyfile(pkg,R/'53종_연구분류기.zip');dump(P/'teacher_package.json',receipt)
        else:dump(P/'teacher_package_practice.json',receipt)
        print('verified primary package',receipt,flush=True)
if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):
        dry=len(sys.argv)>1
        if dry:names=sys.argv[1:]
        else:
            cfg=json.loads((P/'final_lock.json').read_text());names=[cfg[k] for k in ('canonical','extended','header_only')]
        main(names,dry)

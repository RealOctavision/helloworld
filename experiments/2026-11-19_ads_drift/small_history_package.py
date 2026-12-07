"""Ship the context-enabled 53-service compact classifier as a single distributable file."""
from shared import *
from history_rows import D
from slim import package_for
from deployment import R
from history_runtime import correction
from history_tiny_runtime import adjusted,packet_inputs
import tempfile,zipfile,hashlib,subprocess,shutil
def main():
    model=json.loads((P/'final_lock.json').read_text())['compact'];cfg=json.loads((D/'compact_guard_lock.json').read_text())
    mode=json.loads((D/'compact_head_lock.json').read_text())['winner']['mode']
    weights=package_for(model[5:]);head=D/('compact_head_'+mode+'.npz');dest=R/'53종_소형_이력분류기.zip'
    with tempfile.TemporaryDirectory() as td:
        root=Path(td);pkg=root/'bundle.zip';clean=root/'clean';clean.mkdir()
        with zipfile.ZipFile(R/'53종_과거흐름_보정기.zip') as ext:
            for key,new in [('현재흐름.npz','current.npz'),('이전예측.npz','past.npz')]:
                (root/new).write_bytes(ext.read(key))
        with np.load(root/'current.npz') as a:big=dict(a)
        with np.load(root/'past.npz') as a:bank=dict(a)
        fields=('X','s','host','group','start','end')
        sample={k:big[k][:4] for k in fields};train={k:bank[k][:12] for k in ('end','host','group')};train['pred']=bank['pred_compact'][:12];train['model']=np.array('compact')
        np.savez_compressed(root/'예제.npz',**sample);np.savez_compressed(root/'과거예측.npz',**train)
        slimcfg={k:cfg[k] for k in ('window','alpha','weight','time_guard','prior','focus')};slimcfg['bounded']=json.loads((D/'packed_lock.json').read_text())['picks']['under180k'];(root/'compact.json').write_text(json.dumps(slimcfg,separators=(',',':')))
        packed=root/'compact.quicmodel'
        with zipfile.ZipFile(weights) as src,zipfile.ZipFile(packed,'w',compression=zipfile.ZIP_LZMA) as out:
            for entry in src.namelist():out.writestr(entry,src.read(entry))
        with zipfile.ZipFile(weights) as src,zipfile.ZipFile(packed) as check:
            assert src.namelist()==check.namelist() and all(src.read(n)==check.read(n) for n in src.namelist())
        with zipfile.ZipFile(pkg,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
            z.write(packed,'compact.quicmodel');z.write(head,'compact_head.npz')
            for k in ('history_runtime.py','history_tiny_runtime.py','history_predict.py','bounded_history.py','daily_history.py'):z.write(P/k,k)
            z.write(P/'packed_runtime.py','predict.py');z.write(PREV/'predict.py','_canonical_runtime.py');z.write(PREV/'deploy/schema.json','schema.json')
            z.write(P.parents[1]/'research/2026-09-22_plan_support/reference/models_LICENCE','CESNET-LICENCE')
            for k in ('compact.json','예제.npz','과거예측.npz'):z.write(root/k,k)
            z.writestr('사용법.md','''# 53종 경량 QUIC 분류기
Python 3.12에서 NumPy와 CPU용 PyTorch를 설치한다. 교사 모델은 필요하지 않다. 이 폴더에서 다음 명령을 실행한다.

```sh
python history_predict.py predict 예제.npz 답.npy --weights . --model compact --history 과거예측.npz
python history_predict.py record 예제.npz 새기록.npz --weights . --model compact
```

예제에는 패킷 간격(ms)·방향·크기 배열 X [N,3,30]과 흐름 통계 s [N,37]이 들어 있다. 세부 순서는 schema.json에 있다. 각 행에 초 단위 Unix 시각 start, end와 익명 서버·대역 키 host, group을 붙인다. 예제의 과거 흐름 12건은 사용법을 확인하기 위한 것이다. 운영 시에는 같은 경량 모델이 과거에 record로 기록한 값을 사용한다. 답은 schema.json의 classes 순서에 해당하는 0~52의 정수다. 첫 관측 또는 이력이 거의 없는 망에서는 성능이 달라질 수 있다. 기본 이력의 보관 기간은 28일이다. --mode bounded를 주면 일 단위로 갱신하는 141,012바이트 카운터를 쓴다. 숫자형 익명 키가 필요하다. 예를 들어 python daily_history.py init 상태.npz --day 2025-05-01 로 빈 상태를 만들고, 다음 날마다 python daily_history.py advance 상태.npz --records 완료흐름.npz 로 갱신한다. 완료흐름은 공개 종료 시각에 한 시간을 더한 시각이 직전 UTC 날짜인 레코드만 넣는다. 여러 호출이 같은 상태 파일을 동시에 갱신하지 않게 한다. 조회 시 --history 옵션 대신 --history-state 상태.npz --mode bounded 를 주면 된다. 오늘의 흐름은 현재 상태의 UTC 날짜에 있어야 한다. 결과에 사용한 95%대 정확도는 과거 예측을 사용할 수 있는 흐름당 분류 성적이다.
''')
        with zipfile.ZipFile(pkg) as z:
            assert z.testzip() is None;z.extractall(clean)
        def cli(a,source,hist,tag):
            out=root/(tag+('.npy' if a=='predict' else '.npz'))
            cmd=[sys.executable,'-B','history_predict.py',a,str(source),str(out),'--weights','.','--model','compact']
            if a=='predict':cmd+=['--history',str(hist)]
            rr=subprocess.run(cmd,cwd=clean,capture_output=True,text=True);assert rr.returncode==0,rr.stderr[-2000:];return out
        yy=np.load(cli('predict',clean/'예제.npz',clean/'과거예측.npz','sample'))
        with np.load(cli('record',clean/'예제.npz',None,'record')) as a:assert a['pred'].shape==(4,)
        allpred=np.load(cli('predict',root/'current.npz',root/'past.npz','more'));days=np.unique(np.floor(read(D,'fresh2_start')/86400));rows=np.flatnonzero(np.floor(read(D,'fresh2_start')/86400)==days[5]);ids=np.sort(np.random.default_rng(175091).choice(rows,min(112,len(rows)),False))
        assert np.array_equal(allpred,read(D,'fresh2_compact_head_pred')[ids]) and yy.shape==(4,)
        shutil.copyfile(pkg,dest)
        dump(D/'standalone_compact.json',dict(bytes=dest.stat().st_size,sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),base_and_head_bytes=packed.stat().st_size+head.stat().st_size,original_base_and_head_bytes=weights.stat().st_size+head.stat().st_size,identical_internal_model_data=True,verified_n=len(ids),sample_n=len(yy),requires='NumPy and CPU PyTorch, supplied past local predictions',model=model))
if __name__=='__main__':main()

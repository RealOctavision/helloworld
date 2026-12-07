"""Package and verify the additional causal model on raw public example flows."""
from shared import *
from history_rows import D
from server_history import facts,history
from deployment import R
from history_runtime import classify
import os,tempfile,zipfile,subprocess,hashlib
def main():
    names=('teacher','student','compact');h=history('blind','test');q=facts('fresh2')
    days=np.unique(np.floor(q['start']/86400));day=days[5];eligible=np.flatnonzero(np.floor(q['start']/86400)==day)
    rows=np.sort(np.random.default_rng(175091).choice(eligible,min(112,len(eligible)),replace=False));tm=q['start'][rows]
    # At the start of the capture this is a complete 28-day window for our examples.
    keep=(h['end']+3600<tm.max())&(h['end']+3600>=tm.min()-28*86400)
    past={k:h[k][keep] for k in ('end','host','group')};sample={k:read(D,'fresh2_'+k)[rows] for k in ('X','s','extra','header','events','tls_type','start','end','host','group')}
    good={};model=json.loads((P/'final_lock.json').read_text());start=np.sort(h['end'])
    counts=np.searchsorted(start,start)-np.searchsorted(start,start-28*86400)
    with tempfile.TemporaryDirectory() as td:
        tmp=Path(td);wd=tmp/'overlay';wd.mkdir()
        for fname in ('history_runtime.py','history_predict.py','history_tiny_runtime.py','bounded_history.py','daily_history.py'):(wd/fname).write_bytes((P/fname).read_bytes())
        for k in ['host','group']:
            vals=np.r_[past[k],sample[k]];_,ids=np.unique(vals,return_inverse=True);l=len(past[k]);past[k]=ids[:l].astype('u4');sample[k]=ids[l:].astype('u4')
        np.savez(wd/'현재흐름.npz',**sample)
        for i,k in enumerate(names):
            cfg=json.loads((D/(k+'_guard_lock.json')).read_text());cfg['network']=model['header_only'] if k=='teacher' else model[k]
            if k=='compact':cfg['bounded']=json.loads((D/'packed_lock.json').read_text())['picks']['under180k']
            for rm in ['validation_controls','reference_directions']:cfg.pop(rm,None)
            (wd/(k+'.json')).write_text(json.dumps(cfg,ensure_ascii=False))
            if k!='teacher':
                choice=json.loads((D/(k+'_head_lock.json')).read_text())['winner']['mode']
                (wd/(k+'_head.npz')).write_bytes((D/(k+'_head_'+choice+'.npz')).read_bytes())
            if k=='teacher':arr=h['pred']
            else:
                a=read(P/'cache/blind',model[k]+'_pred');b=read(P/'cache/test',model[k]+'_pred');ab=read(P/'cache/blind','id');bt=read(folder('test'),'id')
                arr=np.concatenate([a,b[~np.isin(bt,ab)]])
            past['pred_'+k]=arr[keep]
        np.savez(wd/'이전예측.npz',**past)
        (wd/'사용법.md').write_text('''# 앞서 끝난 흐름을 이용하는 53종 분류기

연구 모델에는 공개 QUIC/TLS 헤더와 최근 같은 익명 서버에서 끝난 흐름의 예측 기록이 필요하다. 경량 모델은 패킷과 흐름 통계를 사용한다. 모든 모델에서 이력에는 해당 모델이 과거에 반환한 단일 흐름 예측을 넣는다. 단위는 한 흐름이며 출력은 0~52의 정수다.

1. 이 압축을 푼다. 같은 보고서의 53종 연구분류기 또는 53종 경량분류기 ZIP을 각각 teacher_weights 또는 small_weights 폴더에 푼다. 기초 패키지의 파이썬 의존성을 설치한다.
2. 이 폴더에서 원시 입력 예제를 실행한다.

```sh
python history_predict.py predict 현재흐름.npz 답.npy --weights teacher_weights --model teacher --history 이전예측.npz
python history_predict.py predict 현재흐름.npz 경량답.npy --weights small_weights --model compact --history 이전예측.npz
```

macOS에서 OpenMP 충돌이 있다면 teacher_weights/experiments/2026-11-15_weak8_colab/model_bundle/macos_python.py로 위 파이썬 스크립트를 실행한다. 새 수집망에서는 다음 명령으로 과거의 원시 흐름에서 이력 파일을 만든다.

```sh
python history_predict.py record 지난흐름.npz 과거.npz --weights teacher_weights --model teacher
```

원시 입력 X, s, extra, header, events, tls_type은 기초 패키지 명세를 따른다. 학생에게는 X와 s만 필요하다. 각 흐름에 초 단위 Unix 시각 start, end, 같은 서버와 대역을 구분할 수 있는 불투명 키 host, group을 덧붙인다. 같은 인코딩을 계속 써야 한다. 예제 키는 이 예제에서만 유효하도록 다시 번호를 매겼다. 사용 환경에서 기록한 예측을 사용하면 된다. 순환 참조를 막기 위해 record는 보정 전의 답을 저장한다. 근거가 없는 서버에는 대역과 전체 기록을 차례로 사용한다. 모든 흐름에 하나의 답을 준다.

각 시간은 원자료에서 1시간 단위로 가려졌다. 공개 종료 시각에 한 시간을 더해도 현재 시작 전인 기록만 센다. 설정의 28일을 유지하면 되며, 초기에는 이력이 적어 효과가 달라질 수 있다. 기본 설정은 연구 모델에 서비스별 제한을, 학생에게는 독립 실행 가능한 소형 점수 보정기를 적용한다. 학생 보정기는 검증에서 선택된 4,600바이트 이하의 가중치로 네 후보의 순위를 보정한다. --mode learned는 개발 자료에서 Google Ads와 두 배경에 미칠 손익을 추정해 보정 기준을 정한다. unrestricted는 서비스별 제한을 풀고, protected는 세 대상 중 하나가 관련된 답을 그대로 둔다. 가중치 외에 실제 운영망의 이력 저장 공간이 든다.
''')
        for tag,file in [('teacher_weights','53종_연구분류기.zip'),('small_weights','53종_경량분류기.zip')]:
            with zipfile.ZipFile(R/file) as z:z.extractall(tmp/tag)
        for k in names:
            weights=tmp/('teacher_weights' if k=='teacher' else 'small_weights')
            launcher=tmp/'teacher_weights'/BUNDLE.relative_to(P.parents[1])/'macos_python.py'
            for variant in (('record','predict') if k=='teacher' else ('record','predict','predict_guard')):
                action='predict' if variant=='predict_guard' else variant
                output=tmp/(k+('_raw.npz' if action=='record' else '_pred.npy'));args=[sys.executable,str(launcher),'-B','history_predict.py',action,'현재흐름.npz',str(output),'--weights',str(weights),'--model',k]
                if action=='predict':args+=['--history','이전예측.npz']
                if variant=='predict_guard':args+=['--mode','learned']
                cmd=subprocess.run(args,cwd=wd,check=False,capture_output=True,text=True)
                if cmd.returncode:raise RuntimeError(cmd.stderr[-2500:])
                if action=='record':
                    with np.load(output) as z:out=z['pred']
                    target='base'
                else:out=np.load(output);target='head' if k!='teacher' and variant=='predict' else 'chosen'
                ref=read(D,'fresh2_'+k+'_'+target+'_pred')[rows]
                assert np.array_equal(out,ref),(k,action,int((out!=ref).sum()))
                good[k+'_'+variant]=len(out)
        dst=R/'53종_과거흐름_보정기.zip'
        with zipfile.ZipFile(dst,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
            for f in wd.iterdir():z.write(f,f.name)
        dump(D/'package.json',dict(bytes=dst.stat().st_size,sha256=hashlib.sha256(dst.read_bytes()).hexdigest(),verified=good,history_rows=int(keep.sum()),example_rows=len(rows),peak_28day_records=int(counts.max()),typical_28day_records=int(np.median(counts)),bare_25bytes_peak=int(counts.max())*25))
if __name__=='__main__':main()

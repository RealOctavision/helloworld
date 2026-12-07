"""Same-session CPU timings including the frozen encoder and decision correction."""
import argparse
import platform
import subprocess
import time
import numpy as np
from baselines import HERE, SOURCE, Predictor, CNNPredictor, data, indices, read, dump, sha


def entries():
    rows=[]
    for arm in ['no_ipt','with_ipt']:
        for kind in ['lightgbm','frozen_linear']:
            run=HERE/'runs'/f'{kind}_{arm}_s815'
            if not (run/'evaluation.json').exists():raise RuntimeError(f'Unfinished model: {run.name}')
            rows.append(dict(name=run.name,kind=kind,arm=arm,run=run))
        rows.append(dict(name=f'cnn_mlp_{arm}',kind='cnn_mlp',arm=arm,
                         run=SOURCE/'runs'/f'public_trainbn_mlp_medium30k_{arm}_s815'))
    return rows


def main():
    p=argparse.ArgumentParser();p.add_argument('--repeats',type=int,default=100);a=p.parse_args()
    out=HERE/'latency.json'
    if out.exists():raise RuntimeError('Keep the original timing artifact; choose a new campaign for reruns')
    d=data();rng=np.random.default_rng(1515815)
    si=indices('selection');chosen=rng.choice(si,size=a.repeats*256,replace=False)
    inputs=np.array(d['X'][chosen],dtype='f4').reshape(a.repeats,256,3,30)
    refs=entries();models=[];validation=[]
    ti=indices('test');test_positions=np.random.default_rng(513).choice(len(ti),2048,replace=False)
    probe=np.array(d['X'][ti[test_positions]],dtype='f4')
    for r in refs:
        if r['kind']=='cnn_mlp':
            m=CNNPredictor(SOURCE/'model_bundle',track='single_'+r['arm'],device='cpu',threads=2)
            bundled=m.manifest['models']['single_'+r['arm']]
            evaluated=read(SOURCE/'full_test'/r['run'].name/'evaluation.json')
            if (bundled['run']!=r['run'].name or
                    bundled['checkpoint_sha256']!=sha(r['run']/'best.pt') or
                    bundled['checkpoint_sha256']!=evaluated['checkpoint_sha256'] or
                    bundled['bias_sha256']!=evaluated['bias_sha256']):
                raise RuntimeError('Timed CNN differs from the scored reference')
            expected=np.load(SOURCE/'full_test'/r['run'].name/'predictions.npy')[test_positions]
        else:
            m=Predictor(r['run'],'cpu',2)
            expected=np.load(r['run']/'full_test/selected/predictions.npy')[test_positions]
        actual=np.concatenate([m.predict(probe[i:i+256]) for i in range(0,len(probe),256)])
        validation.append(dict(model=r['name'],rows=len(probe),prediction_disagreements=int((actual!=expected).sum())))
        models.append(m)
    rows=[]
    for size in [1,256]:
        for model in models:
            for j in range(10):model.predict(inputs[j,:size])
        elapsed=[[] for _ in models]
        for repeat in range(a.repeats):
            # Rotate order and inputs; timings are sequential, never concurrent.
            for j in [(repeat+k)%len(models) for k in range(len(models))]:
                t=time.perf_counter_ns();pred=models[j].predict(inputs[repeat,:size]);duration=time.perf_counter_ns()-t
                if len(pred)!=size:raise RuntimeError('Wrong prediction count')
                elapsed[j].append(duration/1e6)
            if (repeat+1)%20==0:print('TIMING',size,repeat+1,flush=True)
        for r,values in zip(refs,elapsed):
            model_file=r['run']/('best.txt' if r['kind']=='lightgbm' else 'best.pt')
            rows.append(dict(model=r['name'],kind=r['kind'],arm=r['arm'],batch_size=size,
                p50_ms=float(np.median(values)),p95_ms=float(np.quantile(values,.95)),
                flows_per_second=size/(np.median(values)/1000),
                checkpoint_bytes=model_file.stat().st_size,checkpoint_sha256=sha(model_file),samples_ms=values))
    try:cpu=subprocess.check_output(['sysctl','-n','machdep.cpu.brand_string'],text=True).strip()
    except (OSError,subprocess.CalledProcessError):cpu=platform.processor()
    dump(out,dict(rows=rows,threads=2,repeats=a.repeats,warmup=10,cpu=cpu,
        measured_utc=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),
        platform=platform.platform(),selection_ids_sha256=__import__('hashlib').sha256(chosen.tobytes()).hexdigest(),
        prediction_check=validation,
        scope='Canonicalization + feature extraction/encoder + model inference + frozen decision bias; no cached embeddings for timing. Excludes capture, observation wait, parsing, disk input, model load and external queueing.',
        ordering='Rotated model order, identical natural selection inputs, sequential calls after all four baseline runs completed'))
    print('TIMING_COMPLETE',flush=True)


if __name__=='__main__':main()

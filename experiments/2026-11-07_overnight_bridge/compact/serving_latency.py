"""Direct deployment timing of the actual student trace and calibrated expanded teacher."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

for thread_var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[thread_var]='1'

HERE=Path(__file__).resolve().parent
D=HERE.parent
ROOT=HERE.parents[2]
STUDENT=D/'student_support/portable'
TEACHER=D/'teacher/extended/deployment'
POLICY=D/'pair_policy'
DEST=HERE/'deployment'


def teacher_runtime():
    import importlib.util
    import joblib
    def module(name,file):
        spec=importlib.util.spec_from_file_location(name,file)
        obj=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(obj)
        return obj
    packed=module('serving_latency_pack',D/'teacher/package_teacher.py').PackedTeacher
    sys.path.insert(0,str(D/'errors'))
    general=module('serving_latency_policy',D/'errors/models.py').general
    return packed,general,joblib


def setup_torch(torch):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.nnpack.set_flags(False)


def instance(role,seed,torch,runtime):
    if role=='expanded_student':
        model=torch.jit.load(str(STUDENT/f'student_{seed}.pt'),map_location='cpu').eval()
        def outputs(x):
            raw,utility=model(torch.from_numpy(x))
            return raw.numpy(),utility.numpy()
        return outputs
    packed,general,joblib=runtime
    model=packed(TEACHER/f'champion_{seed}.zip')
    calibration=joblib.load(POLICY/f'deployed/champion_{seed}.joblib')
    def outputs(x):
        raw=model.prob(x)
        return raw,general(raw,calibration,'macro/0.03')
    return outputs


def service_pair(fn,x):
    raw,utility=fn(x)
    return int(raw.argmax(axis=1)[0]),int(utility.argmax(axis=1)[0])


def cold(role,seed):
    t=time.perf_counter()
    import numpy as np
    import torch
    setup_torch(torch)
    runtime=teacher_runtime() if role=='expanded_teacher' else None
    imports=time.perf_counter()-t
    x=np.array(json.load(sys.stdin),dtype='f4')
    t=time.perf_counter()
    fn=instance(role,seed,torch,runtime)
    init=time.perf_counter()-t
    with torch.inference_mode():
        t=time.perf_counter()
        pair=service_pair(fn,x);first=time.perf_counter()-t
    row=dict(role=role,seed=seed,runtime_import_setup_ms=1000*imports,model_and_cal_load_ms=1000*init,
             first_joint_call_ms=1000*first,raw=pair[0],natural=pair[1],loadavg=list(os.getloadavg()))
    print(json.dumps(row))


def run():
    import hashlib
    import platform
    import numpy as np
    import torch
    from shared import DATA,replay,save_csv,save_json
    from selection import timestamp
    setup_torch(torch)
    t0=timestamp()
    cold_rows=[];snapshots=[]
    snapshot=lambda label:dict(label=label,time=timestamp(),loadavg=list(os.getloadavg()),logical_cpus=os.cpu_count())
    snapshots.append(snapshot('start'))
    with np.load(DATA/'val_202503.npz') as z:
        indices=np.random.default_rng(20261107).choice(len(z['id']),256,replace=False)
        xs=z['X'][indices].astype('f4');ids=z['id'][indices]
    rng=np.random.default_rng(20261120)
    keys=[(role,seed) for role in ('expanded_teacher','expanded_student') for seed in (301,302)]
    file=Path(__file__)
    srec=replay.read(STUDENT/'receipt.json');trec=replay.read(TEACHER/'receipt.json')
    prec=replay.read(POLICY/'selected.json')
    assert prec['selected']['natural']==replay.read(D/'student_support/decision.json')['config']=='macro/0.03'
    states={}
    for role,s in keys:
        if role=='expanded_teacher':
            archive=TEACHER/f'champion_{s}.zip';cal=POLICY/f'deployed/champion_{s}.joblib'
            assert replay.sha(archive)==next(a['archive_sha'] for a in trec['rows'] if a['family']=='champion' and a['seed']==s)
            assert replay.sha(cal)==prec['files'][str(cal.relative_to(ROOT))]
            states[role,s]=[archive,cal]
        else:
            cp=STUDENT/f'student_{s}.pt'
            assert replay.sha(cp)==next(a['model_sha'] for a in srec['verification'] if a['seed']==s)
            states[role,s]=[cp]
    for rep in range(3):
        for i in rng.permutation(len(keys)):
            role,s=keys[i]
            t=time.perf_counter()
            proc=subprocess.run([sys.executable,str(file),'--cold',role,str(s)],input=json.dumps(xs[0:1].tolist()),
                                capture_output=True,text=True,check=True)
            end=time.perf_counter()
            row=json.loads(proc.stdout.strip().splitlines()[-1])
            row.update(repeat=rep,process_spawn_to_exit_ms=1000*(end-t))
            cold_rows.append(row)
    snapshots.append(snapshot('after_fresh_processes'))
    runtime=teacher_runtime()
    models={(role,s):instance(role,s,torch,runtime) for role,s in keys}
    measured={k:[] for k in keys};decisions={k:[] for k in keys}
    with torch.inference_mode():
        for j in range(32+512):
            x=xs[j%256:j%256+1]
            for i in rng.permutation(len(keys)):
                key=keys[i]
                t=time.perf_counter_ns();pair=service_pair(models[key],x);elapsed=(time.perf_counter_ns()-t)/1e6
                if j>=32:
                    measured[key].append(elapsed);decisions[key].append(pair)
            if j==31 or j>=32 and (j-31)%128==0:snapshots.append(snapshot(f'warm_round_{j-31}'))
    # Same canonical, row-ordered development inputs. Compare raw and macro decisions with separately frozen reference models.
    sys.path.insert(0,str(D/'student_support'))
    import support
    _,general,joblib=runtime
    verification={}
    with torch.inference_mode():
        order=np.arange(32,32+512)%256
        for role,seed in keys:
            if role=='expanded_teacher':
                with np.load(POLICY/f'probabilities/202503_champion_{seed}.npz') as z:
                    np.testing.assert_array_equal(z['id'][indices],ids)
                    raw=z['q'][indices]
                cal=joblib.load(POLICY/f'deployed/champion_{seed}.joblib')
            else:
                net=support.load(seed).eval()
                raw=net(torch.from_numpy(xs)).softmax(1).numpy()
                cal=joblib.load(D/f'student_support/cal_{seed}_expanded_KD.joblib')
            exp=np.column_stack((raw.argmax(1),general(raw,cal,'macro/0.03').argmax(1)))
            mismatch=np.sum(np.asarray(decisions[role,seed])!=exp[order],axis=0)
            np.testing.assert_array_equal(mismatch,[0,0])
            for row in cold_rows:
                if row['role']==role and row['seed']==seed:assert (row['raw'],row['natural'])==tuple(exp[0])
            verification[f'{role}_{seed}']={'raw_mismatch':int(mismatch[0]),'calibrated_mismatch':int(mismatch[1])}
    summary=[]
    for (role,s),raw in measured.items():
        c=[r for r in cold_rows if r['role']==role and r['seed']==s]
        t=measured['expanded_teacher',s]
        q50,q95=np.quantile(raw,[.5,.95])
        blocks=np.median(np.reshape(raw,(4,128)),axis=1)
        summary.append(dict(role=role,seed=s,required_state_bytes=sum(p.stat().st_size for p in states[role,s]),
             count=len(raw),p50_ms=q50,p95_ms=q95,block_min_p50_ms=blocks.min(),block_max_p50_ms=blocks.max(),
             teacher_student_p50_ratio=np.median(t)/q50,teacher_student_p95_ratio=np.quantile(t,.95)/q95,
             p50_of_same_input_latency_ratio=np.median(np.array(t)/raw),
             process_repeats=len(c),import_setup_median_ms=np.median([r['runtime_import_setup_ms'] for r in c]),
             state_load_median_ms=np.median([r['model_and_cal_load_ms'] for r in c]),
             first_call_median_ms=np.median([r['first_joint_call_ms'] for r in c]),
             process_spawn_to_exit_median_ms=np.median([r['process_spawn_to_exit_ms'] for r in c])))
    save_csv(DEST/'operating_latency.csv',summary)
    save_csv(DEST/'operating_cold.csv',cold_rows)
    save_json(DEST/'operating_raw.json',{f'{r}_{s}':a for (r,s),a in measured.items()})
    archives=[p for paths in states.values() for p in paths]
    save_json(DEST/'operating_receipt.json',dict(start=t0,end=timestamp(),code=replay.sha(file),python=sys.version,torch=str(torch.__version__),numpy=np.__version__,machine=platform.platform(),
         logical_cpu_count=os.cpu_count(),intraop=torch.get_num_threads(),interop=torch.get_num_interop_threads(),
         nnpack=torch._C._get_nnpack_enabled(),environment={k:os.environ[k] for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS')},
         conditions=snapshots,input_id_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),development='202503',
         outcomes='One CPU model call from canonical float32 [1,3,30] to two Python class IDs. Student TorchScript always produces raw probability and adjusted utility jointly. Teacher archive network/tree and frozen joblib produce both. Excludes reading packets and CLI JSON validation/printing.',
         startup='3 fresh interpreter subprocesses per role/seed; OS file caches not flushed. Imported runtime setup, state deserialization and first joint call measured separately. Spawn-to-exit includes interpreter shutdown/stdio; startup rows are descriptive.',
         inputs=256,warmup=32,warm_cycles=2,comparison=verification,
         artifact_hashes={str(p.relative_to(ROOT)):replay.sha(p) for p in [*archives,STUDENT/'receipt.json',TEACHER/'receipt.json',POLICY/'selected.json',
             D/'errors/models.py',D/'teacher/package_teacher.py',DEST/'operating_latency.csv',DEST/'operating_cold.csv',DEST/'operating_raw.json']}))
    for row in summary: print(row['role'],row['seed'],round(row['p50_ms'],4),round(row['p95_ms'],4),flush=True)


if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--cold':cold(sys.argv[2],int(sys.argv[3]))
    else:run()

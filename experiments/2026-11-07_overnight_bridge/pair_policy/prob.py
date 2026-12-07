"""Score one model role in its original module environment; dev and held-out runs stay separate."""
import argparse,sys,time
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent;D=HERE.parent;ROOT=D.parents[1]
sys.path.insert(0,str(D/'review'));import populations as ds
HIST=ROOT/'side_experiments/2026-11-05_temporal_robustness'
DEV=('202407','202411','202503')
ROLES=('old_teacher','old_student','champion','representation','compact')
def model(role,seed):
    torch.set_num_threads(1);torch.backends.nnpack.set_flags(False)
    if role=='champion':
        sys.path.insert(0,str(D/'teacher'))
        from extended import Teacher
        return Teacher(seed,'champion').prob
    if role=='representation':
        sys.path[:0]=[str(D/'kd/representations'),str(D/'kd')]
        from repr_model import rc,load_representation
        net=load_representation(seed)
        return lambda x:rc.infer(net,x)
    if role=='compact':
        sys.path.insert(0,str(D/'compact'))
        from serve_compact import load,replay
        net=load(seed,'representative')
        return lambda x:replay.infer(net,x)
    sys.path.insert(0,str(HIST));import replay_core as rc
    obj=rc.Teacher('mixed20',seed) if role=='old_teacher' else rc.Student('mixed20',seed,'prefix3')
    return obj.prob
def population(tag):
    if tag in DEV:
        with np.load(HIST/f'mixed20/val_{tag}.npz') as z:
            return z['X'],z['id']
    if tag in ('202504','202505','may_S'):
        path=ROOT/(f'experiments/2026-11-01_student_improvements/evaluation_inputs/google_included20_{tag}.npz' if tag!='may_S' else 'experiments/2026-11-06_mixed20_paired_final/review/replication/S_May.npz')
        with np.load(path) as z:return z['X'],z['id']
    ds.binding()
    source=ds.load(tag,'mixed20')
    return source['x'],source['id']
def identity(role,seed):
    actual={'old_teacher':HIST/'mixed20/teacher_selected.json','old_student':HIST/'mixed20/prefix3_selected.json',
            'champion':D/'teacher/extended/champion_lock.json','representation':D/'kd/representations/lock.json',
            'compact':D/'compact/confirm_lock.json'}[role]
    return ds.sha(actual)
def run(role,seed,tags):
    folder=HERE/'probabilities';folder.mkdir(exist_ok=True)
    fn=None;identity_sha=identity(role,seed)
    for tag in tags:
        file=folder/f'{tag}_{role}_{seed}.npz'
        if file.exists():
            with np.load(file) as z:assert str(z['model'])==identity_sha
            continue
        if tag not in DEV:assert (HERE/'selected.json').exists()
        x,ids=population(tag)
        if role in ('old_student','old_teacher') and tag in (*DEV,'202504','202505','may_S'):
            with np.load(D/f'errors/signals/{tag}_{seed}.npz') as z:
                assert np.array_equal(z['id'],ids)
                q=z['teacher' if role=='old_teacher' else 'prefix3']
        else:
            if fn is None:fn=model(role,seed)
            q=fn(x.astype('f4',copy=False))
        assert q.shape==(len(ids),20) and np.isfinite(q).all()
        np.testing.assert_allclose(q.sum(1),1.,atol=2e-5)
        tmp=file.with_suffix('.tmp')
        with tmp.open('wb') as f:np.savez_compressed(f,id=ids,q=q.astype('f4'),model=identity_sha)
        tmp.replace(file)
        print(tag,role,seed,flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('role',choices=ROLES);a.add_argument('seed',type=int);a.add_argument('tags',nargs='+')
    args=a.parse_args();run(args.role,args.seed,args.tags)

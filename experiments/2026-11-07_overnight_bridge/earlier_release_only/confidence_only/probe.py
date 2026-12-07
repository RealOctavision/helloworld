"""Read frozen raw probabilities for the registered two-cohort confidence diagnostic."""
from datetime import datetime,timezone
from pathlib import Path
import sys, time
import numpy as np
import torch
from threadpoolctl import threadpool_limits

C=Path(__file__).resolve().parent
sys.path.insert(0,str(C.parent))
from w47_utils import D,HERE,MIX,ROOT,SOURCE,canonical,load,sha,save,dump

PROTOCOL='2f0ba4365c697d5cada0f70c248119d74efca8ce22bfb229a7ee2b160303341e'
MAY=ROOT/'experiments/2026-11-01_student_improvements/evaluation_inputs/google_included20_202505.npz'
TEACH_PATH=D/'teacher/extended/deployment'


def seal():
    assert sha(C/'PROTOCOL.md')==PROTOCOL
    primary=load(HERE/'lock.json');f={}
    paths=[HERE/'lock.json',HERE/'masks.npz',HERE/'design.npz',SOURCE,MAY,D/'compact/audit/202505.npz',
        D/'teacher/overlap/202505_matches.npz',D/'compact/audit/ready.json',D/'teacher/overlap/exact.csv',
        D/'errors/signals/202505.npz',D/'student_support/decision.json',D/'pair_policy/selected.json',
        D/'teacher/extended/champion_lock.json',MIX/'build.py',D/'teacher/package_teacher.py',C/'PROTOCOL.md']
    for s in [301,302]:
        paths += [MIX/f'student_{s}.pt',TEACH_PATH/f'champion_{s}.zip',HERE/f'pred_champion_{s}.npz',
            HERE/f'pred_expanded_KD_{s}.npz',D/f'pair_policy/probabilities/202505_champion_{s}.npz',
            D/f'pair_policy/predictions/202505_champion_{s}.npz',D/f'student_support/202505_reference_s{s}.npz']
    for p in paths:
        k=str(p.relative_to(ROOT));f[k]=sha(p)
        if k in primary['files']:assert primary['files'][k]==f[k]
    if (C/'lock.json').exists():
        assert load(C/'lock.json')['files']==f
    else:
        dump(C/'lock.json',dict(files=f,protocol_sha=PROTOCOL,created=datetime.now(timezone.utc).isoformat(),
            confidence='max actual normalized classifier output; cutoff 0.90 on float64 representation of returned scores; untransformed',
            kpis=['service-balanced coverage and conditional error','sample totals and rates','mean confidence and overall accuracy','fraction of all errors accepted']))
    print('Confidence diagnostic locked',len(f),flush=True)


def panel(tag):
    if tag=='W47':
        with np.load(HERE/'masks.npz') as m,np.load(HERE/'design.npz') as d,np.load(SOURCE) as src:
            np.testing.assert_equal(m['id'],d['id']);np.testing.assert_equal(src['source_id'],d['id'])
            ix=np.flatnonzero(m['strict']&(d['y20']>=0));ids=d['id'][ix];x=canonical(src['X'][ix]);y=d['y20'][ix]
            day=d['day'][ix]
            assert len(ix)==100434
    else:
        with np.load(MAY) as src,np.load(D/'errors/signals/202505.npz') as d,np.load(D/'compact/audit/202505.npz') as m,np.load(D/'teacher/overlap/202505_matches.npz') as t:
            np.testing.assert_equal(src['id'],d['id']);np.testing.assert_equal(d['id'],m['id'])
            np.testing.assert_equal(d['y'],src['y']);np.testing.assert_equal(m['y'],d['y'])
            assert np.all(d['weight']==1)
            audit=load(D/'compact/audit/ready.json')['populations']['202505']
            assert sha(MAY)==audit['input_sha256']
            from csv import DictReader
            with (D/'teacher/overlap/exact.csv').open() as f:
                assert {r['source_sha256'] for r in DictReader(f) if r['split']=='202505'}=={audit['input_sha256']}
            keep=m['keep_mixed']&~t['extended']
            ix=np.flatnonzero(keep);ids=src['id'][ix];y=src['y'][ix];raw=src['X'][ix];x=canonical(raw)
            np.testing.assert_array_equal(raw,x);day=d['day'][ix]
    assert np.all(np.bincount(y,minlength=20)>0) and len(np.unique(ids))==len(ids)
    return ix,ids,x,y,day


def previous(tag,role,s,ix,ids):
    if tag=='W47':
        p=HERE/f'pred_{role}_{s}.npz'
        with np.load(p) as d:
            pos=np.searchsorted(d['rows'],ix)
            np.testing.assert_array_equal(d['rows'][pos],ix)
            np.testing.assert_array_equal(d['id'][pos],ids)
            return d['raw'][pos]
    p=D/(f'pair_policy/predictions/202505_champion_{s}.npz' if role=='champion' else f'student_support/202505_reference_s{s}.npz')
    with np.load(p) as d:
        np.testing.assert_equal(ids,d['id'][ix])
        return d['raw' if role=='champion' else 'expanded_KD'][ix]


@torch.inference_mode()
def infer(tag,role,s,ix,ids,x):
    sys.path.insert(0,str(D/'teacher'))
    from package_teacher import PackedTeacher
    if role=='champion':model=PackedTeacher(TEACH_PATH/f'champion_{s}.zip');fn=model.prob
    else:
        model=torch.jit.load(str(MIX/f'student_{s}.pt'),map_location='cpu').eval()
        def fn(x):
            # First output is net(x).softmax(1); the second utility vector is ignored.
            probability,_=model(torch.from_numpy(x.astype('f4')))
            return probability.numpy()
    max_replay_diff=None
    if tag=='XS_May' and role=='champion':
        cache=D/f'pair_policy/probabilities/202505_champion_{s}.npz'
        with np.load(cache) as sr:
            assert str(sr['model'])==sha(D/'teacher/extended/champion_lock.json')
            np.testing.assert_array_equal(sr['id'][ix],ids);q=sr['q'][ix]
        verify=np.random.default_rng(905+int(s)).choice(len(x),768,replace=False)
        replay=fn(x[verify]);max_replay_diff=float(np.abs(q[verify]-replay).max())
        np.testing.assert_allclose(q[verify],replay,atol=3e-6,rtol=1e-5)
    else:q=np.concatenate([fn(x[a:a+1024]) for a in range(0,len(x),1024)])
    assert q.shape==(len(x),20) and np.isfinite(q).all() and np.all(q>=0) and np.max(q)<=1.000001
    np.testing.assert_allclose(q.sum(1),1.,atol=2e-5)
    pred=q.argmax(1).astype('i2');reference=previous(tag,role,s,ix,ids)
    np.testing.assert_array_equal(pred,reference)
    return q.max(1).astype('f4'),pred,dict(checked_argmax_rows=len(x),max_sum_error=float(np.abs(q.sum(1)-1).max()),
        min_probability=float(q.min()),max_probability=float(q.max()),
        may_teacher_cached_768rows_max_score_difference=max_replay_diff)


def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.backends.nnpack.set_flags(False);threadpool_limits(limits=1)
    seal();lock_sha=sha(C/'lock.json');receipts={}
    for tag in ['W47','XS_May']:
        ix,ids,x,y,day=panel(tag)
        print('Prepared',tag,len(x),flush=True)
        for role in ['champion','expanded_KD']:
            for s in [301,302]:
                p=C/f'{tag}_{role}_{s}.npz';rec=p.with_suffix('.json')
                if rec.exists():
                    r=load(rec);assert r['sha']==sha(p) and r['lock']==lock_sha
                else:
                    start=time.perf_counter();conf,pr,r=infer(tag,role,s,ix,ids,x)
                    save(p,id=ids,y=y,day=day,raw=pr,top1=conf)
                    r.update(lock=lock_sha,sha=sha(p),tag=tag,role=role,seed=s,sec=time.perf_counter()-start)
                    dump(rec,r)
                receipts[p.name]=r;print('Raw replay verified',p.name,r['checked_argmax_rows'],flush=True)
    dump(C/'probability_receipt.json',dict(lock_sha=lock_sha,records=receipts,verification='Full argmax agreement to earlier locked raw predictions, full ID check, class probability normalization and finiteness.'))


if __name__=='__main__':main()

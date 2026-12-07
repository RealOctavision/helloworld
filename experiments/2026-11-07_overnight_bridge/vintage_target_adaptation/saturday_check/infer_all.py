"""Produce 22 label-blind predictions from the frozen weights and purchased W44 rules."""
import copy
from datetime import datetime, timezone
from pathlib import Path
import sys

import numpy as np
import torch
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
VINT = HERE.parent
D = VINT.parent
ROOT = D.parents[1]
MIDDLE = VINT / 'middle_followup'
PRES = VINT / 'preserve_source_only'
sys.path.insert(0, str(MIDDLE))
from train_middle import SEEDS, ARMS, st, adapter, name_hash
sys.path.insert(0, str(D/'teacher'))
from package_teacher import PackedTeacher

ARCH_ARMS = (*ARMS, 'midpoint', 'replay')
SUITES = ['raw_teacher', 'marginal_teacher', 'residual_teacher',
          'raw_student', 'marginal_student', 'residual_student', *ARCH_ARMS]


def checked_models(seed):
    mid = st.rc.read(MIDDLE/'models_lock.json')
    pres = st.rc.read(PRES/'models_lock.json')
    ck_teacher = D/f'teacher/extended/deployment/champion_{seed}.zip'
    ck_portable = D/f'student_support/portable/student_{seed}.pt'
    ck_base = D/f'student_support/expanded_KD_{seed}.pt'
    local_files = {}
    for f in (ck_teacher,ck_portable):
        expected = mid['files'][str(f.relative_to(D))]
        assert st.rc.sha(f)==expected
        local_files[str(f.relative_to(ROOT))]=expected
    assert st.rc.sha(ck_base)==mid['sources'][str(seed)]['base_sha']
    local_files[str(ck_base.relative_to(ROOT))]=st.rc.sha(ck_base)
    teacher = PackedTeacher(ck_teacher)
    port = torch.jit.load(str(ck_portable),map_location='cpu').eval()
    direct = st.load(seed, 'expanded_KD')
    assert st.weights_hash(direct) == mid['sources'][str(seed)]['base_state_hash'] == pres['seeds'][str(seed)]['parent_state_sha']
    local={}
    for arm in ARCH_ARMS:
        folder=MIDDLE if arm in ARMS else PRES
        file=folder/f'{arm}_s{seed}.pt'
        expected=(next(r['sha'] for r in mid['trained'] if r['arm']==arm and r['seed']==seed)
                  if arm in ARMS else pres['artifacts'][file.name])
        assert st.rc.sha(file)==expected
        net=copy.deepcopy(direct).eval()
        net.load_state_dict(torch.load(file,map_location='cpu',weights_only=True))
        assert sum(p.numel() for p in net.parameters()) == 443528
        local[arm]=net
        local_files[str(file.relative_to(ROOT))]=expected
    return teacher,port,direct,local,local_files


@torch.inference_mode()
def main():
    st.setup();threadpool_limits(limits=1)
    locked_file=HERE/'weights_lock.json'
    selection_file=HERE/'target_selection.json'
    input_file=HERE/'target_rows.npz'
    output=HERE/'all_predictions.npz';receipt=HERE/'all_predictions_lock.json'
    if receipt.exists():
        old=st.rc.read(receipt)
        assert old['file_sha']==st.rc.sha(output) and old['weights_lock']==st.rc.sha(locked_file)
        assert old['selection']==st.rc.sha(selection_file) and old['program']==st.rc.sha(Path(__file__))
        return
    weights=st.rc.read(locked_file)
    assert list(weights['models'])==SUITES and tuple(weights['seeds'])==SEEDS
    for f in (MIDDLE/'models_lock.json',PRES/'models_lock.json',VINT/'fitted_rules.npz'):
        assert weights['files'][str(f.relative_to(ROOT))]==st.rc.sha(f)
    selection=st.rc.read(selection_file)
    input_sha=st.rc.sha(input_file)
    assert input_sha==selection['x_id_rank_row_sha']
    with np.load(input_file,allow_pickle=False) as a:
        assert set(a.files).isdisjoint({'y','app','APP','label','labels','truth'})
        ids,x=a['id'],a['X']
    assert ids.ndim==1 and ids.dtype.kind in 'iu' and len(np.unique(ids))==len(ids)
    assert x.shape==(len(ids),3,30) and x.dtype.kind in 'iu'
    before_time=datetime.now(timezone.utc).isoformat()
    fitfile=VINT/'fitted_rules.npz'
    assert st.rc.sha(fitfile)==st.rc.read(VINT/'fit_receipt.json')['files']['fitted_rules.npz']
    with np.load(fitfile) as z:
        rules={k:z[k] for k in z.files if k.endswith('_1024')}
    assert len(rules)==8
    mat=HERE/'all_predictions.npz'
    out={'id':ids}
    files={str(f.relative_to(ROOT)):st.rc.sha(f) for f in [fitfile,VINT/'fit_receipt.json',MIDDLE/'models_lock.json',PRES/'models_lock.json']}
    checks={}
    for seed in SEEDS:
        teacher,port,direct,local,used=checked_models(seed);files.update(used)
        for name,digest in used.items():
            if name.endswith(f'/expanded_KD_{seed}.pt'):
                # Raw training state is bound as the parent of the W44 model lock.
                continue
            assert weights['files'][name]==digest,name
        for arm in SUITES:out[f'{arm}_s{seed}']=np.empty(len(ids),dtype='u1')
        max_port_diff=0.;max_sum_diff=0.
        for start in range(0,len(ids),1024):
            sl=slice(start,min(start+1024,len(ids)));xx=x[sl].astype('f4');xt=torch.from_numpy(xx)
            tq=teacher.prob(xx);sq=port(xt)[0].numpy()
            sd=direct(xt).softmax(1).numpy()
            np.testing.assert_allclose(sq,sd,rtol=1e-5,atol=3e-6)
            np.testing.assert_array_equal(sq.argmax(1),sd.argmax(1))
            max_port_diff=max(max_port_diff,float(np.abs(sq-sd).max()))
            for role,q,key in [('teacher',tq,'champion'),('student',sq,'expanded_KD')]:
                assert q.shape==(len(xt),20) and np.isfinite(q).all() and q.min()>=0 and q.max()<=1.000001
                max_sum_diff=max(max_sum_diff,float(abs(q.sum(1)-1).max()))
                np.testing.assert_allclose(q.sum(1),1.,rtol=0,atol=2e-5)
                logits,features=adapter.design(q)
                prefix=f'{key}_{seed}_1024'
                marg=logits+rules['marginal_'+prefix]
                resid=logits+features@rules['residual_'+prefix]
                assert np.isfinite(marg).all() and np.isfinite(resid).all()
                for rule,value in [('raw',q),('marginal',marg),('residual',resid)]:out[f'{rule}_{role}_s{seed}'][sl]=value.argmax(1)
            for arm,net in local.items():
                logits=net(xt)
                assert tuple(logits.shape)==(len(xt),20) and torch.isfinite(logits).all()
                out[f'{arm}_s{seed}'][sl]=logits.argmax(1).numpy()
            if start and start%32768==0:print('progress',seed,start,len(ids),flush=True)
        checks[str(seed)]=dict(rows=len(ids),portable_vs_source_raw_argmax_disagreements=0,
                   portable_vs_source_max_abs=max_port_diff,q_sum_max_error=max_sum_diff)
    assert len(out)==23 and np.array_equal(out['id'],ids)
    assert all(v.shape==ids.shape and v.dtype==np.uint8 and np.all(v<20) for k,v in out.items() if k!='id')
    with mat.with_suffix('.partial').open('wb') as f:np.savez_compressed(f,**out)
    mat.with_suffix('.partial').replace(mat)
    with np.load(mat,allow_pickle=False) as saved:
        assert set(saved.files)==set(out)
        for key,arr in out.items():np.testing.assert_array_equal(saved[key],arr)
    st.rc.dump(receipt,dict(started=before_time,frozen_utc=datetime.now(timezone.utc).isoformat(),
        program=st.rc.sha(Path(__file__)),weights_lock=st.rc.sha(locked_file),selection=st.rc.sha(selection_file),
        input_sha=input_sha,ids_sha=name_hash(ids),file_sha=st.rc.sha(mat),model_hashes=files,
        n=len(ids),columns={k:name_hash(v) for k,v in out.items()},checks=checks))
    print('SEALED',st.rc.sha(receipt),len(ids),flush=True)


if __name__=='__main__':main()

"""Seal label-free predictions for a prespecified multi-model panel."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from train_middle import HERE, VINT, D, ARMS, SEEDS, st, adapter, name_hash
sys.path.insert(0,str(D/'teacher'))
from package_teacher import PackedTeacher


@torch.inference_mode()
def run(which):
    prefix='w47_' if which=='w47' else ''
    folder=VINT / ('local_followup' if which=='w47' else 'saturday_check')
    output=HERE / f'{prefix}predictions.npz'
    receipt=output.with_name(output.stem+'_lock.json')
    assert not receipt.exists(), 'Prediction family has already been sealed for this panel.'
    trainlock=HERE/'models_lock.json'
    locked=st.rc.read(trainlock)
    assert locked['code']==st.rc.sha(HERE/'train_middle.py') and locked['plan']==st.rc.sha(HERE/'PLAN.md')
    for file,checksum in locked['files'].items():assert st.rc.sha(D/file)==checksum
    target=folder/'target_rows.npz'; record=st.rc.read(folder/'target_selection.json')
    assert st.rc.sha(target)==record['x_id_rank_row_sha']
    with np.load(target,allow_pickle=False) as z:
        assert 'y' not in z.files and 'app' not in z.files
        ids,x=z['id'],z['X']
    assert ids.ndim==1 and ids.dtype.kind in 'ui'
    assert x.shape==(len(ids),3,30) and len(np.unique(ids))==len(ids)
    out={'id':ids}
    with np.load(VINT/'fitted_rules.npz') as z:
        rules={key:z[key] for key in z.files if '1024' in key and key.startswith('residual_')}
    for seed in SEEDS:
        teacher=PackedTeacher(D/f'teacher/extended/deployment/champion_{seed}.zip')
        port=torch.jit.load(str(D/f'student_support/portable/student_{seed}.pt'),map_location='cpu').eval()
        direct=st.load(seed,'expanded_KD')
        before=st.weights_hash(direct);assert before==locked['sources'][str(seed)]['base_state_hash']
        local={}
        for arm in ARMS:
            f=HERE/f'{arm}_s{seed}.pt'
            saved=next(r for r in locked['trained'] if r['seed']==seed and r['arm']==arm)
            assert st.rc.sha(f)==saved['sha']
            import copy
            local[arm]=copy.deepcopy(direct).eval()
            local[arm].load_state_dict(torch.load(f,map_location='cpu',weights_only=True))
        kset=['raw_teacher','residual_teacher','raw_student','residual_student',*ARMS]
        for name in kset:out[f'{name}_s{seed}']=np.zeros(len(x),dtype='u1')
        for first in range(0,len(ids),1024):
            sl=slice(first,min(first+1024,len(ids)))
            xx=x[sl].astype('f4'); xt=torch.from_numpy(xx)
            tq=teacher.prob(xx);sq=port(xt)[0].numpy()
            if first==0:
                sd=direct(xt).softmax(1).numpy()
                np.testing.assert_allclose(sd,sq,rtol=1e-5,atol=3e-6)
                np.testing.assert_array_equal(sd.argmax(1),sq.argmax(1))
            for role,key,q in [('student','expanded_KD',sq),('teacher','champion',tq)]:
                np.testing.assert_allclose(q.sum(1),1.,atol=2e-5)
                assert q.shape==(len(xt),20) and np.isfinite(q).all()
                logits,f=adapter.design(q)
                residual=logits+f@rules[f'residual_{key}_{seed}_1024']
                out[f'raw_{role}_s{seed}'][sl]=q.argmax(1)
                out[f'residual_{role}_s{seed}'][sl]=residual.argmax(1)
            for arm,net in local.items():
                pred=net(xt)
                assert tuple(pred.shape)==(len(xt),20) and torch.isfinite(pred).all()
                out[f'{arm}_s{seed}'][sl]=pred.argmax(1).numpy()
            if first and first%32768==0:print(which,seed,first,len(ids),flush=True)
    assert len(out)==15
    with output.with_suffix('.tmp').open('wb') as f:np.savez_compressed(f,**out)
    output.with_suffix('.tmp').replace(output)
    st.rc.dump(receipt,dict(frozen_utc=datetime.now(timezone.utc).isoformat(),panel=which,rows=len(ids),
        ids_sha=name_hash(ids),input_sha=st.rc.sha(target),selection=st.rc.sha(folder/'target_selection.json'),
        state_lock=st.rc.sha(trainlock),program=st.rc.sha(Path(__file__)),
        supplementary_plan=st.rc.sha(HERE/'W47_ADDENDUM.md') if which=='w47' else None,
        file_sha=st.rc.sha(output),columns={k:name_hash(v) for k,v in out.items()}))
    print('SEALED',which,len(ids),st.rc.sha(receipt),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('panel',choices=['saturday','w47'])
    st.setup();threadpool_limits(limits=1)
    run(parser.parse_args().panel)

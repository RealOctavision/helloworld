"""W44-only fixed matched adaptation of last linear layer and last CNN block."""
from pathlib import Path
import copy
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import sys

import numpy as np
from scipy.special import softmax
import torch
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent
VINT=HERE.parent; D=VINT.parent
sys.path[:0]=[str(D/'student_support'),str(VINT)]
import support as st
import adapter
from vintage_utils import mix64

ARMS=('head_ce','block_ce','block_kd')
SEEDS=(301,302)
HEAD='readout.classify.4.'
BLOCK='encoder.cnn_ppi.2.'
WEIGHT_DECAY=.0005


def name_hash(x):
    return hashlib.sha256(np.ascontiguousarray(x).view('u1')).hexdigest()


def w44():
    inp=VINT/'purchase_rows.npz';ls=VINT/'purchases.npz'
    assert st.rc.sha(inp)==st.rc.read(VINT/'purchase_selection.json')['x_id_rank_row_sha']
    assert st.rc.sha(ls)==st.rc.read(VINT/'purchase_label_receipt.json')['panel']
    yids,y=adapter.load_panel(ls,1024)
    with np.load(inp) as z:
        x=z['X'];ids=z['id']
    np.testing.assert_array_equal(ids,yids);keep=y>=0
    assert keep.sum()==678 and np.unique(y[keep]).size==20
    return x.astype('f4'),ids,y,keep


def teacher_target(seed, ids, y, keep):
    preds, files=adapter.read_probabilities('purchase','champion',seed,ids)
    old=st.rc.read(VINT/'purchase_inference.json')['checkpoints'][f'champion_{seed}']
    assert files[f'prob_purchase_champion_{seed}.npy']==old['probs_sha']
    group=mix64(ids[keep],11061243)%5
    p=preds[keep]; y=y[keep]
    ref=np.zeros_like(p)
    receipts=[]
    for fold in range(5):
        test=group==fold; train=~test
        coef,_,diagnostic=adapter.fit(p[train],y[train])
        logits,f=adapter.design(p[test])
        ref[test]=softmax(logits+f@coef,axis=1)
        receipts.append(dict(fold=fold,n_train=int(train.sum()),n_test=int(test.sum()),
            class_counts_train=np.bincount(y[train],minlength=20).tolist(),solver=diagnostic['optimizer'],
            train_ids=name_hash(ids[keep][train]),test_ids=name_hash(ids[keep][test])))
    np.testing.assert_allclose(ref.sum(axis=1),1.,atol=1e-6)
    return torch.from_numpy(ref), receipts


def batches(seed):
    rng=np.random.default_rng(seed+11061243)
    return [p[i:i+64] for p in (rng.permutation(678) for _ in range(20)) for i in range(0,len(p),64)]


def fit_one(seed, arm, base, x, y, q, order):
    model=copy.deepcopy(base).eval().requires_grad_(False)
    params=[]; base_lrs=[]
    for prefix,lr in [(HEAD,.001),(BLOCK,.00012)]:
        if prefix==BLOCK and arm=='head_ce':continue
        found=[p.requires_grad_(True) for k,p in model.named_parameters() if k.startswith(prefix)]
        assert found
        params.append({'params':found, 'lr':lr});base_lrs.append(lr)
    optimizer=torch.optim.AdamW(params,weight_decay=WEIGHT_DECAY)
    class_count=torch.bincount(y,minlength=20)
    weights=(class_count[y].float()+1).rsqrt()
    weights/=weights.mean()
    trainable=[p for p in model.parameters() if p.requires_grad]
    running=[]
    for step,ix in enumerate(order):
        for group,lr in zip(optimizer.param_groups,base_lrs,strict=True):
            group['lr']=lr*(.1+.45*(1+math.cos(math.pi*step/(len(order)-1))))
        output=model(x[ix]); yy=y[ix]
        loss=F.cross_entropy(output,yy,reduction='none')
        if arm=='block_kd':
            loss=.65*loss-.35*(q[ix]*output.log_softmax(1)).sum(1)
        loss=(loss*weights[ix]).mean()
        optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(trainable,1.)
        optimizer.step();running.append(loss.item())
    assert len(order)==220 and sum(map(len,order))==13560
    learnt=dict(model.named_parameters());tensors=[];nnames={n for n,p in learnt.items() if p.requires_grad}
    for name,a in base.state_dict().items():
        b=model.state_dict()[name]
        if name not in nnames:
            assert torch.equal(a,b),name
        diff=(b.double()-a.double())
        if name in nnames:
            tensors.append(dict(seed=seed,arm=arm,tensor=name,numel=a.numel(),changed=int((diff!=0).sum()),
                                initial_l2=float(a.double().norm()),delta_l2=float(diff.norm())))
    dest=HERE/f'{arm}_s{seed}.pt'
    tmp=dest.with_suffix('.tmp');torch.save(model.state_dict(),tmp);tmp.replace(dest)
    return dict(seed=seed,arm=arm,sha=st.rc.sha(dest),params=sum(p.numel() for p in trainable),
        changed=sum(r['changed'] for r in tensors),steps=len(order),n_presented=sum(map(len,order)),
        train_loss_per_epoch=[round(float(np.average(running[i:i+11],weights=[len(v) for v in order[i:i+11]])),8) for i in range(0,len(order),11)]),tensors


def main():
    st.setup()
    started=datetime.now(timezone.utc).isoformat()
    x,ids,y,keep=w44(); xx=torch.from_numpy(x[keep]);yy=torch.from_numpy(y[keep].astype('i8'))
    assert not (HERE/'models_lock.json').exists()
    out=[]; weights=[]; source={}
    for seed in SEEDS:
        net=st.load(seed, 'expanded_KD'); known,files=adapter.read_probabilities('purchase','expanded_KD',seed,ids)
        assert files[f'prob_purchase_expanded_KD_{seed}.npy']==st.rc.read(VINT/'purchase_inference.json')['checkpoints'][f'expanded_KD_{seed}']['probs_sha']
        fresh=st.rc.infer(net,x,batch=1024);diff=float(np.abs(known-fresh).max())
        np.testing.assert_allclose(known,fresh,rtol=1e-5,atol=3e-6)
        np.testing.assert_array_equal(known.argmax(1),fresh.argmax(1))
        target,folds=teacher_target(seed,ids,y,keep)
        order=batches(seed)
        source[seed]=dict(base_sha=st.rc.sha(D/f'student_support/expanded_KD_{seed}.pt'),base_prob_diff=diff,
            base_state_hash=st.weights_hash(net),source_params=sum(p.numel() for p in net.parameters()),
            order=name_hash(np.concatenate(order)),oof_target_sha=name_hash(target.numpy()),folds=folds)
        for arm in ARMS:
            record,delta=fit_one(seed,arm,net,xx,yy,target,order)
            out.append(record);weights.extend(delta)
            print(seed,arm,record['params'],record['changed'],flush=True)
    with (HERE/'weights.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(weights[0]));w.writeheader();w.writerows(weights)
    locked={str(path.relative_to(D)):st.rc.sha(path) for path in (
        VINT/'purchases.npz',VINT/'purchase_rows.npz',VINT/'purchase_label_receipt.json',
        VINT/'purchase_inference.json',VINT/'fitted_rules.npz',VINT/'fit_receipt.json',VINT/'adapter.py',
        *(D/f'teacher/extended/deployment/champion_{s}.zip' for s in SEEDS),*(D/f'student_support/portable/student_{s}.pt' for s in SEEDS))}
    assert locked[str((VINT/'fitted_rules.npz').relative_to(D))]==st.rc.read(VINT/'fit_receipt.json')['files']['fitted_rules.npz']
    st.rc.dump(HERE/'models_lock.json',dict(started=started,finished=datetime.now(timezone.utc).isoformat(),
        plan=st.rc.sha(HERE/'PLAN.md'),code=st.rc.sha(Path(__file__)),sources=source,files=locked,trained=out,
        tensors=st.rc.sha(HERE/'weights.csv'),purchase_count=len(ids),in_scope=int(keep.sum()),other=int((~keep).sum()),
        fit_cost=dict(new_student_fits=6,paid_labels=1024,additional_purchases=0,total_neural_steps=1320,total_presentations=81360)))


if __name__=='__main__':main()

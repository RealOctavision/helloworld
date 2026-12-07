import json
import time
from datetime import datetime,timezone

import numpy as np
import torch
from settings import *
from temporal_models import cm,configure,prefix,strict
from score import all_scores

METHODS=['linear','prefix3_ce','prefix3_kd']


def ledger_files():
    for folder in (ORIGINAL_PD,PD):
        original=json.loads((folder/'purchases.json').read_text())
        for name,sha in original['files'].items():
            p=folder/name
            assert digest(p)==sha
            yield p


@torch.inference_mode()
def main():
    assert SEEDS==[703,704,705] and BUDGETS==[4000]
    configure()
    rep=strict.public_encoder()
    state=cm.lib.Teacher(20,PUBLIC).state_dict()
    new_lock=json.loads((PD/'freeze.json').read_text())
    heads,nets={},{}
    for seed,policy,budget,name in names():
        path=PD/'weights'/f'{name}_linear.npz'
        assert digest(path)==new_lock['checkpoints'][path.name]
        with np.load(path) as d:
            heads[f'{name}_linear']=(d['coef'],d['bias'])
        for model in METHODS[1:]:
            path=PD/'weights'/f'{name}_{model}.pt'
            assert digest(path)==new_lock['checkpoints'][path.name]
            net=prefix(seed,state).eval().requires_grad_(False)
            net.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
            known=json.loads(path.with_suffix('.json').read_text())['visible_classes']
            nets[f'{name}_{model}']=(net,np.setdiff1d(np.arange(20),known))
    ids_list,hashes_list=[],[]
    for p in ledger_files():
        with np.load(p) as d:
            ids_list.append(d['id']);hashes_list.append(d['hash'])
    fit_ids=np.unique(np.concatenate(ids_list));fit_hashes=np.unique(np.concatenate(hashes_list))
    scores=[];services=[];matrices={};counts=[]
    for month in [202504,202505]:
        raw=ROOT/'experiments/2026-11-01_student_improvements/evaluation_inputs'/f'{COHORT_KEY}_{month}.npz'
        with np.load(HERE/'data'/f'common_{month}_mask.npz') as primary,np.load(raw) as d:
            assert digest(raw)==str(primary['source_sha'])
            np.testing.assert_equal(primary['id'],d['id'])
            ids=d['id'];y=d['y'].astype('i8');x=canonical(d['X'])
            keep=primary['strict']&~np.isin(ids,fit_ids)&~np.isin(identity(x),fit_hashes)
        old=ORIGINAL_PD/f'pred_{month}.npz'
        assert digest(old)==json.loads(old.with_suffix('.json').read_text())['sha256']
        with np.load(old) as prior:
            old_ids=prior['id'];index=np.argsort(old_ids)
            pos=index[np.searchsorted(old_ids[index],ids[keep])]
            np.testing.assert_equal(old_ids[pos],ids[keep])
            pred={f'{s}_{a}_4000_{m}':prior[f'{s}_{a}_4000_{m}'][pos] for s in [701,702] for a in POLICIES for m in METHODS}
        counts.append(dict(month=month,prior_strict=int(len(old_ids)),new_exclusions=int(len(old_ids)-keep.sum()),n=int(keep.sum())))
        p=PD/f'pred_{month}.npz'
        if p.with_suffix('.json').exists():
            r=json.loads(p.with_suffix('.json').read_text());assert digest(p)==r['sha256'] and r['freeze_sha256']==digest(PD/'freeze.json') and r['prior_sha256']==digest(old)
            with np.load(p) as z:
                np.testing.assert_equal(z['id'],ids[keep])
                pred.update({k:z[k] for k in z.files if k!='id'})
        else:
            cut=x[keep]
            extra={k:np.empty(len(cut),'u1') for k in list(heads)+list(nets)}
            t=time.perf_counter()
            for lo in range(0,len(cut),256):
                s=slice(lo,min(len(cut),lo+256));batch=torch.from_numpy(cut[s].astype('f4'))
                emb=rep(batch).numpy()
                for k,(coef,bias) in heads.items():extra[k][s]=(emb@coef.T+bias).argmax(1)
                for k,(net,missing) in nets.items():
                    z=net(batch)
                    if len(missing):z[:,missing]=-1e4
                    extra[k][s]=z.argmax(1).numpy()
                if lo and lo%65536==0:print('5-seed eval',month,lo,len(cut),flush=True)
            pred.update(extra)
            write_npz(p,id=ids[keep],**pred)
            write_json(p.with_suffix('.json'),dict(sha256=digest(p),seconds=time.perf_counter()-t,
                n=len(cut),freeze_sha256=digest(PD/'freeze.json'),prior_sha256=digest(old)))
        yy=y[keep]
        for key,v in pred.items():
            s,pol,_,m=key.split('_',3)
            c=np.bincount(yy*20+v.astype('i8'),minlength=400).reshape(20,20)
            matrices[f'{month}_{key}']=c;metrics=all_scores(c)
            base=dict(target=month,seed=int(s),policy=pol,paid_budget=4000,method=m,n=len(yy))
            scores.append(dict(**base,**{a:float(metrics[a]) for a in ['macro_f1','uniform_macro_f1','accuracy']}))
            for i,label in enumerate(cohorts()['classes']):
                services.append(dict(**base,service=label,n_service=int(c[i].sum()),
                    **{a:float(metrics[a][i]) for a in ['precision','recall','f1','uniform_f1']}))
    assert len(scores)==2*5*2*3
    write_csv(PD/'scores.csv',scores);write_csv(PD/'service_scores.csv',services);write_npz(PD/'confusions.npz',**matrices)
    write_json(PD/'scoring_receipt.json',dict(n_cells=len(scores),n_service_rows=len(services),mask_changes=counts,
        files={n:digest(PD/n) for n in ['scores.csv','service_scores.csv','confusions.npz','freeze.json']}))


if __name__=='__main__':
    main()

import json
import time

import numpy as np
import torch

from settings import *
from temporal_models import cm,configure,strict,prefix
from score import all_scores

METHODS=['linear','prefix3_ce','prefix3_kd']


@torch.inference_mode()
def main():
    configure()
    rep = strict.public_encoder()
    state = cm.lib.Teacher(20,PUBLIC).state_dict()
    frozen = json.loads((PD/'freeze.json').read_text())['checkpoints']
    for f,v in frozen.items(): assert digest(PD/'weights'/f)==v
    prior = json.loads((HERE/'scoring_receipt.json').read_text())
    assert prior['files']['freeze.json']==digest(HERE/'freeze.json')
    heads,nets={},{}
    purchased,hashes=[],[]
    for seed,policy,budget,name in names():
        if budget==16000:
            with np.load(PD/f'paid_{seed}_{policy}.npz') as d:
                purchased.extend(d['id']);hashes.append(d['hash'])
        with np.load(PD/'weights'/f'{name}_linear.npz') as d:
            heads[f'{name}_linear']=(d['coef'],d['bias'])
        for method in METHODS[1:]:
            m = prefix(seed,state)
            path=PD/'weights'/f'{name}_{method}.pt'
            m.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
            known = json.loads(path.with_suffix('.json').read_text())['visible_classes']
            unseen = np.setdiff1d(np.arange(20),known)
            nets[f'{name}_{method}']=(m.eval().requires_grad_(False),unseen)
    buy_ids=np.unique(purchased);buy_hashes=np.unique(np.concatenate(hashes))
    scores=[];services=[];cmot={};mask_counts=[]
    for month in [202504,202505]:
        q=ROOT/'experiments/2026-11-01_student_improvements/evaluation_inputs'/f'{COHORT_KEY}_{month}.npz'
        with np.load(HERE/'data'/f'common_{month}_mask.npz') as m:
            ids,y,baseline_mask=m['id'],m['y'].astype('i8'),m['strict']
            assert digest(q)==str(m['source_sha'])
        with np.load(q) as d:
            np.testing.assert_equal(d['id'],ids);np.testing.assert_equal(d['y'],y)
            x=canonical(d['X'])
        duplicate_id=np.isin(ids,buy_ids)
        duplicate_ppi=np.isin(identity(x),buy_hashes)
        keep=baseline_mask & ~(duplicate_id|duplicate_ppi)
        mask_counts.append(dict(month=month,n=len(y),primary_strict=int(baseline_mask.sum()),
            extra_removed=int((baseline_mask&~keep).sum()),any_purchased_id=int(duplicate_id.sum()),
            any_purchased_hash=int(duplicate_ppi.sum()),strict=int(keep.sum())))
        monthly=PD/f'pred_{month}.npz'
        receipt=monthly.with_suffix('.json')
        if receipt.exists():
            cached=json.loads(receipt.read_text())
            assert digest(monthly)==cached['sha256'] and cached['freeze_sha256']==digest(PD/'freeze.json')
            with np.load(monthly) as d:
                np.testing.assert_equal(d['id'],ids[keep])
                pred={k:d[k] for k in d.files if k!='id'}
        else:
            xx=x[keep]
            pred={k:np.empty(len(xx),'u1') for k in list(heads)+list(nets)}
            t=time.perf_counter()
            for lo in range(0,len(xx),256):
                sl=slice(lo,min(lo+256,len(xx)))
                batch=torch.from_numpy(xx[sl].astype('f4'))
                emb=rep(batch).numpy()
                for k,(coef,b) in heads.items(): pred[k][sl]=(emb@coef.T+b).argmax(1)
                for k,(net,unseen) in nets.items():
                    out=net(batch)
                    if len(unseen):out[:,unseen]=-10000
                    pred[k][sl]=out.argmax(1).numpy()
                if lo and lo%65536==0:print('Paid panel',month,lo,len(xx),flush=True)
            write_npz(monthly,id=ids[keep],**pred)
            write_json(receipt,dict(sha256=digest(monthly),n=len(xx),seconds=time.perf_counter()-t,
                freeze_sha256=digest(PD/'freeze.json'),masks=mask_counts[-1]))
        # Original class-aware sample on exactly the same rows. No refit or selection.
        prior_file=HERE/'predictions'/f'common_{month}.npz'
        assert digest(prior_file)==json.loads(prior_file.with_suffix('.json').read_text())['sha256']
        with np.load(prior_file) as d:
            np.testing.assert_array_equal(d['id'],ids)
            for seed in SEEDS:
                for b in BUDGETS:
                    for method in METHODS:
                        pred[f'{seed}_oracle_{b}_{method}']=d[f'202502_{seed}_mix3_{b}_{method}'][keep]
        yy=y[keep]
        for name,p in pred.items():
            seed,policy,budget,method=name.split('_',3)
            conf=np.bincount(yy*20+p.astype('i8'),minlength=400).reshape(20,20)
            k=f'{month}_{name}';cmot[k]=conf
            s=all_scores(conf)
            fields=dict(target=month,seed=int(seed),policy=policy,nominal_budget=int(budget),method=method,n=len(yy))
            scores.append(dict(**fields,**{v:float(s[v]) for v in ['macro_f1','uniform_macro_f1','accuracy']}))
            for j,label in enumerate(cohorts()['classes']):
                services.append(dict(**fields,service=label,n_service=int(conf[j].sum()),**{
                    v:float(s[v][j]) for v in ['precision','recall','f1','uniform_f1']}))
    write_csv(PD/'scores.csv',scores);write_csv(PD/'service_scores.csv',services);write_npz(PD/'confusions.npz',**cmot)
    assert len(scores)==2*2*3*3*3
    write_json(PD/'scoring_receipt.json',dict(n_cells=len(scores),models_new=len(frozen),n_service_rows=len(services),
        mask_counts=mask_counts,files={n:digest(PD/n) for n in ['scores.csv','service_scores.csv','confusions.npz','freeze.json']}))


if __name__=='__main__':
    main()

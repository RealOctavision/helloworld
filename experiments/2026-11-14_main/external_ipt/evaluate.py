"""Local, post-selection external evaluation and paired capture uncertainty."""
import csv,hashlib,json
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import f1_score
from run import ExternalClassifier,configure,metrics,predict,digest,dump,state_digest

HERE=Path(__file__).resolve().parent
def sdhash(x):return hashlib.sha256(np.ascontiguousarray(x[1:]).tobytes()).hexdigest()
def write_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

if __name__=='__main__':
    p=json.loads((HERE/'protocol.json').read_text());env=configure('cpu')
    out=HERE/'evaluation';out.mkdir(exist_ok=False)
    train=HERE/'training';rows=json.loads((train/'results.json').read_text())
    assert len(rows)==4
    for seed in p['seeds']:
        pair=[r for r in rows if r['seed']==seed]
        for k in ['initial_state_sha256','train_sha256','validation_sha256','batch_order_sha256','completed_updates']:
            assert pair[0][k]==pair[1][k],k
    tests={s:dict(np.load(HERE/'data'/f'test_{s}.npz')) for s in 'BE'}
    for s,z in tests.items():assert digest(HERE/'data'/f'test_{s}.npz')==p['test_hashes'][s]
    tests['pooled']={k:np.concatenate([tests[s][k] for s in 'BE']) for k in tests['B']}
    seen=set()
    for name in ['train_s701.npz','train_s702.npz','validation.npz']:
        z=np.load(HERE/'bundle'/name);seen.update(map(sdhash,z['X']))
        for t in tests.values():
            assert not np.intersect1d(z['id'],t['id']).size
            assert not set(z['capture'])&set(t['capture'])
    masks={s:np.array([sdhash(x) not in seen for x in z['X']]) for s,z in tests.items()}
    all_scores=[];predictions={};checks=[]
    val=dict(np.load(HERE/'bundle/validation.npz'))
    for r in rows:
        seed,arm=r['seed'],r['arm'];folder=train/f'{arm}_s{seed}'
        assert digest(folder/'best.pt')==r['best_sha256']
        history=json.loads((folder/'history.json').read_text())
        assert len(history)==50 and history[-1]['updates']==2000
        best=max(history,key=lambda x:(x['macro_f1'],-x['ce'],-x['updates']))
        assert best['updates']==r['selected_updates']
        model=ExternalClassifier(HERE/'bundle/public_checkpoint.pth',seed,arm)
        model.load_state_dict(torch.load(folder/'best.pt',map_location='cpu',weights_only=True)['model'])
        before=state_digest(model);vx=torch.tensor(val['X']);vl=predict(model,vx).numpy()
        saved=np.load(folder/'validation_predictions.npz');delta=float(np.abs(saved['logits']-vl).max())
        assert np.array_equal(saved['id'],val['id']) and np.array_equal(saved['y'],val['y'])
        assert np.array_equal(saved['logits'].argmax(1),vl.argmax(1)), 'CPU/GPU validation predictions changed'
        assert np.allclose(saved['logits'],vl,atol=.002,rtol=.0001),delta
        assert abs(metrics(val['y'],saved['logits'])['macro_f1']-r['validation']['macro_f1'])<1e-12
        if arm=='no_ipt':
            x=vx.clone();x[:,0]=65000
            assert torch.equal(predict(model,vx),predict(model,x))
        checks.append(dict(seed=seed,arm=arm,cpu_gpu_validation_max_logit_difference=delta,selected_checkpoint_verified=True))
        all_scores.append(dict(seed=seed,arm=arm,environment='A_validation',subset='all',**r['validation']))
        for s,z in tests.items():
            logits=predict(model,torch.tensor(z['X'])).numpy();pred=logits.argmax(1)
            predictions[(s,seed,arm)]=pred
            np.savez_compressed(out/f'{s}_{arm}_s{seed}.npz',id=z['id'],y=z['y'],logits=logits,capture=z['capture'])
            for subset,mask in [('all',np.ones(len(pred),dtype=bool)),('size_dir_unseen',masks[s])]:
                if mask.any():all_scores.append(dict(seed=seed,arm=arm,environment=s,subset=subset,**metrics(z['y'][mask],logits[mask])))
        assert state_digest(model)==before
    summary=[];services=[]
    for s in ['A_validation','B','E','pooled']:
        for subset in ['all','size_dir_unseen']:
            pair={a:[r for r in all_scores if r['arm']==a and r['environment']==s and r['subset']==subset] for a in p['arms']}
            if not all(pair.values()):continue
            row=dict(environment=s,subset=subset,n=sum(pair['no_ipt'][0]['support']))
            for a in p['arms']:
                for k in ['macro_f1','accuracy','ce']:row[f'{a}_{k}']=float(np.mean([r[k] for r in pair[a]]))
            row['f1_delta_pp']=100*(row['with_ipt_macro_f1']-row['no_ipt_macro_f1']);summary.append(row)
            for c,app in enumerate(p['classes']):
                v=dict(environment=s,subset=subset,app=app,support=pair['no_ipt'][0]['support'][c])
                for a in p['arms']:
                    for k in ['precision','recall','f1']:v[f'{a}_{k}']=float(np.mean([r[k][c] for r in pair[a]]))
                v['f1_delta_pp']=100*(v['with_ipt_f1']-v['no_ipt_f1']);services.append(v)
    # Resample complete capture clusters within each environment/app. Same draw
    # for both arms and both seeds; uncertainty conditional on observed scenarios.
    uncertainty={};rng=np.random.default_rng(20261115)
    for s,z in tests.items():
        strata=[np.flatnonzero((z['scenario']==sc)&(z['y']==c)) for sc in sorted(set(z['scenario'])) for c in range(3)]
        groups=[[ii[z['capture'][ii]==cap] for cap in sorted(set(z['capture'][ii]))] for ii in strata]
        vals=[]
        for _ in range(1000):
            ix=np.concatenate([g[j] for g in groups for j in rng.integers(0,len(g),len(g))])
            d=[]
            for seed in p['seeds']:
                scores=[f1_score(z['y'][ix],predictions[(s,seed,a)][ix],labels=[0,1,2],average='macro',zero_division=0) for a in p['arms']]
                d.append(scores[1]-scores[0])
            vals.append(100*np.mean(d))
        uncertainty[s]=dict(delta_pp_interval95=np.quantile(vals,[.025,.975]).tolist(),replicates=1000,
            capture_clusters=len(set(z['capture'])),scope='Conditional capture variability; only 2 observed environments, not population geographic CI')
    write_csv(out/'overall.csv',summary);write_csv(out/'services.csv',services)
    write_csv(out/'per_seed.csv',[{k:r[k] for k in ['seed','arm','environment','subset','accuracy','macro_f1','ce']} for r in all_scores])
    dump(out/'scores.json',all_scores);dump(out/'summary.json',dict(overall=summary,uncertainty=uncertainty))
    dump(out/'verification.json',dict(environment=env,paired_training_verified=True,checks=checks,weights_unchanged=True,
         no_ipt_invariance=True,source_capture_disjoint=True,test_hashes_verified=True))
    print(json.dumps(dict(overall=summary,uncertainty=uncertainty),indent=2))

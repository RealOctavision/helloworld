import csv
import json
import sys
from pathlib import Path
import numpy as np
import torch
SWAP=Path(__file__).resolve().parent
sys.path.insert(0,str(SWAP.parent))
from core import HERE,SEEDS,PUBLIC,digest,write_csv,write_json,write_npz,cohorts
from temporal_models import cm,prefix,configure,strict
from score import all_scores,bootstrap_weights
METHODS=['linear','prefix3_ce','prefix3_kd']


@torch.inference_mode()
def main():
    configure();rep=strict.public_encoder();state=cm.lib.Teacher(20,PUBLIC).state_dict()
    frozen=json.loads((SWAP/'freeze.json').read_text())
    assert frozen['anchor_freeze']==digest(HERE/'freeze.json')
    for k,h in frozen['checkpoints'].items():assert digest(SWAP/'weights'/k)==h
    heads,nets={},{};uids=[];uh=[]
    for seed in SEEDS:
        for arm in ['nov_placebo','feb_swap']:
            n=f'{seed}_{arm}'
            with np.load(SWAP/'data'/f'{n}.npz') as z:uids.append(z['id']);uh.append(z['hash'])
            with np.load(SWAP/'weights'/f'{n}_linear.npz') as z:heads[n+'_linear']=(z['coef'],z['bias'])
            for m in METHODS[1:]:
                k=f'{n}_{m}';t=prefix(seed,state)
                t.load_state_dict(torch.load(SWAP/'weights'/f'{k}.pt',weights_only=True,map_location='cpu'));nets[k]=t.eval()
    fit_ids=np.unique(np.concatenate(uids));fit_h=np.unique(np.concatenate(uh))
    rows=[];cl=[];sample=[];effects=[];by_service=[]
    for month in (202503,202504,202505):
        with np.load(HERE/'data'/f'query_{month}.npz') as z:
            all_ids=z['id'];keep=~(np.isin(all_ids,fit_ids)|np.isin(z['hash'],fit_h));x=z['X'][keep]
            y=z['y'][keep].astype('i8');weights=z['population']/z['support'];days,di=np.unique(z['first'][keep]//86400,return_inverse=True)
        sample.append(dict(target=month,original=len(all_ids),common_n=len(y),additional_exclusions=int((~keep).sum())))
        pop=weights*np.bincount(y,minlength=20)
        with np.load(HERE/'predictions'/f'query_{month}.npz') as p:
            np.testing.assert_equal(p['id'],all_ids)
            pred={f'{s}_anchor_{m}':p[f'202501_{s}_mix3_4000_{m}'][keep] for s in SEEDS for m in METHODS}
        pred.update({k:np.empty(len(x),'u1') for k in list(heads)+list(nets)})
        for lo in range(0,len(x),256):
            q=slice(lo,min(len(x),lo+256));batch=torch.from_numpy(x[q].astype('f4'));emb=rep(batch).numpy()
            for k,(c,b) in heads.items():pred[k][q]=(emb@c.T+b).argmax(1)
            for k,m in nets.items():pred[k][q]=m(batch).argmax(1).numpy()
        write_npz(SWAP/f'pred_{month}.npz',id=all_ids[keep],**pred)
        mem={};B=bootstrap_weights(len(days),month)
        for s in SEEDS:
            for a in ['anchor','nov_placebo','feb_swap']:
                for m in METHODS:
                    p=pred[f'{s}_{a}_{m}'].astype('i8')
                    cmatrix=np.bincount(y*20+p,minlength=400).reshape(20,20)*weights[:,None]
                    v=all_scores(cmatrix);byday=np.bincount(di*400+y*20+p,minlength=len(days)*400).reshape(len(days),400)
                    bs=all_scores((B@byday).reshape(-1,20,20)*weights[:,None]);mem[s,a,m]=(v,bs)
                    base=dict(target=month,seed=s,arm=a,method=m,n=len(y),estimated_population=pop.sum())
                    rows.append(dict(**base,**{k:float(v[k]) for k in ['macro_f1','uniform_macro_f1','accuracy']}))
                    for i,c in enumerate(cohorts()['classes']):
                        cl.append(dict(**base,service=c,eval_support=int((y==i).sum()),**{k:float(v[k][i]) for k in ['precision','recall','f1','uniform_f1']}))
        for a,b in [('feb_swap','anchor'),('nov_placebo','anchor'),('feb_swap','nov_placebo')]:
            for m in METHODS:
                for metric in ['macro_f1','uniform_macro_f1','accuracy']:
                    raw=[100*(mem[s,a,m][0][metric]-mem[s,b,m][0][metric]) for s in SEEDS]
                    bs=np.mean([100*(mem[s,a,m][1][metric]-mem[s,b,m][1][metric]) for s in SEEDS],axis=0)
                    lo,hi=np.quantile(bs,[.025,.975])
                    effects.append(dict(target=month,a=a,b=b,method=m,metric=metric,delta_701_pp=raw[0],
                        delta_702_pp=raw[1],mean_pp=np.mean(raw),paired_day_q025_pp=lo,paired_day_q975_pp=hi))
                for i,c in enumerate(cohorts()['classes']):
                    rr=[100*(mem[s,a,m][0]['f1'][i]-mem[s,b,m][0]['f1'][i]) for s in SEEDS]
                    by_service.append(dict(target=month,a=a,b=b,method=m,service=c,d_701=rr[0],d_702=rr[1],mean_f1_pp=np.mean(rr)))
        print('Matched-month scored',month,len(y),flush=True)
    write_csv(SWAP/'scores.csv',rows);write_csv(SWAP/'service_scores.csv',cl);write_csv(SWAP/'effects.csv',effects)
    write_csv(SWAP/'service_deltas.csv',by_service)
    assert len(rows)==54 and len(cl)==1080 and len(effects)==81
    write_json(SWAP/'scoring_receipt.json',dict(samples=sample,score_cells=len(rows),n_service_rows=len(cl),
        files={k:digest(SWAP/k) for k in ['scores.csv','service_scores.csv','effects.csv','service_deltas.csv','freeze.json']}))


if __name__=='__main__':main()

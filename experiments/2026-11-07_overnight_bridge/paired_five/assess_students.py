"""Paired independent student/teacher comparisons with month, service and same-row outputs."""
import csv,sys,os
from pathlib import Path
import numpy as np
import torch
import fit
from fit import q,m,HERE,ROOT,SEEDS,CELLS,ARMS
import importlib.util
# Earlier fitting scripts add a legacy evaluate.py to sys.path. Bind this study by path.
spec=importlib.util.spec_from_file_location("paired_five_matrix_evaluation",fit.TD/"evaluate.py")
te=importlib.util.module_from_spec(spec)
spec.loader.exec_module(te)

def s_data(pop):
    if pop=='S_May':
        x,y,day,ids,w,_=te.get_data('MayS')
    elif pop=='S_April':
        loc=HERE.parent/'unseen_april'
        f=loc/'s_202504.npz'
        assert q.sha(f)==q.read(loc/'sample.json')['sample']
        code=np.array(q.read(ROOT/'side_experiments/2026-11-05_temporal_robustness/protocol.json')['cohorts']['mixed20']['codes'])
        labels=q.read(m.SRC/'data.json')['classes']
        names=q.read(loc/'sample.json')['names'];assert [names[c] for c in code]==labels
        with np.load(f) as z:
            use=np.isin(z['y'],code)
            x,day,ids,w=(z[k][use] for k in ['X','day','id','weight'])
            inverse=np.full(53,-1);inverse[code]=np.arange(20)
            y=inverse[z['y'][use]]
    else:
        x,y,day,ids,w,_=te.get_data(pop)
    return x,y,day,ids,w

def csvout(path,rows):
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]));out.writeheader();out.writerows(rows)
    os.replace(tmp,path)

def metrics(cm):
    counts=cm.sum(1)
    up=cm/counts[:,None]
    def f(a):return 2*np.diag(a)/np.maximum(1e-20,a.sum(1)+a.sum(0))
    return dict(natural=float(f(cm).mean()),uniform=float(f(up).mean()),accuracy=float(cm.trace()/cm.sum())), f(cm)

def run(pop):
    m.setup()
    assert q.sha(HERE/'design.json')==q.read(HERE/'training_complete.json')['design']
    if pop=='S_April':
        # This cohort is held unopened until every nominated active lane has frozen.
        assert (HERE.parent/'review/final_family_lock.json').exists()
    x,y,day,ids,w=s_data(pop)
    rows=[];services=[]
    out=HERE/'predictions'/pop;out.mkdir(exist_ok=True,parents=True)
    keys=CELLS if pop in ('S_April','S_May') else ['q116000']
    labels=q.read(m.SRC/'data.json')['classes']
    clean=np.ones(len(y),dtype=bool)
    if pop!='S_April':
        f=HERE.parent/'compact/audit'/f'{pop}.npz'
        with np.load(f) as z:
            assert np.array_equal(z['id'],ids) and np.array_equal(z['y'],y)
            clean=z['keep_union']
    for key in keys:
        for seed in SEEDS:
            tag=f'{key}_s{seed}'
            source=HERE/tag
            freeze=q.sha(source/'complete.json')
            dest=out/(tag+'.npz')
            if not dest.exists():
                vals={}
                # Use the saved teacher decisions (on the identical source) when available.
                label={'S_May':'MayS','S_April':'AprilS'}.get(pop,pop)
                record=fit.cell_path(key,seed).parents[1]/'readout'/f'{label}_{tag}.npz'
                if pop!='S_April' and record.exists() and record.with_suffix('.json').exists():
                    rec=q.read(record.with_suffix('.json'))
                    assert rec['archive_sha256']==q.sha(record)
                    for axis in ('single','global_raw','global_raw_temporal'):
                        assert rec['model_hashes'][axis]==q.sha(fit.cell_path(key,seed)/(axis+'.pt'))
                    with np.load(record) as z:
                        assert np.array_equal(ids,z['id']) and np.array_equal(y,z['y'])
                        vals.update(single_teacher=z['single'],global_teacher=z['global_raw'],dual_teacher=z['global_raw_temporal'])
                else:
                    cell=fit.cell_path(key,seed)
                    locked={a:q.read(cell/(a+'.json'))['sha256'] for a in ('single','global_raw','global_raw_temporal')}
                    teacher=te.MatrixModel(cell,locked)
                    pred=teacher.predict(x)
                    vals.update(single_teacher=pred['single'],global_teacher=pred['global_raw'],dual_teacher=pred['global_raw_temporal'])
                    del teacher,pred
                for arm,digest in q.read(source/'complete.json').items():
                    file=source/(arm+'.pt');assert q.sha(file)==digest
                    model=q.Prefix(20,3);model.load_state_dict(torch.load(file,weights_only=True,map_location='cpu'))
                    vals[arm]=q.infer(model.eval(),x,batch=256).argmax(1).astype('u1')
                temp=dest.with_suffix('.tmp')
                with temp.open('wb') as f:np.savez_compressed(f,id=ids,freeze=freeze,**vals)
                temp.replace(dest)
            with np.load(dest) as z:
                assert str(z['freeze'])==freeze and np.array_equal(z['id'],ids)
                for a in ('dual_teacher','global_teacher','single_teacher',*ARMS):
                    pred=z[a]
                    for subset,inc in [('all',np.ones(len(y),dtype=bool)),('common_clean',clean)]:
                        ix=y[inc]*20+pred[inc]
                        cm=np.bincount(ix,weights=w[inc],minlength=400).reshape(20,20)
                        score,f1=metrics(cm)
                        common=dict(population=pop,subset=subset,cell=key,seed=seed,arm=a,n=int(inc.sum()))
                        rows.append({**common,**score})
                        services.extend([{**common,'service':c,'f1':f1[i],'weighted_support':cm[i].sum(),
                            'precision':cm[i,i]/max(1e-12,cm[:,i].sum()),'recall':cm[i,i]/cm[i].sum()} for i,c in enumerate(labels)])
            print(pop,tag,flush=True)
    csvout(HERE/f'{pop}_scores.csv',rows);csvout(HERE/f'{pop}_services.csv',services)
if __name__=='__main__':run(sys.argv[1])

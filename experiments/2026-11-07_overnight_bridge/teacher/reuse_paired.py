"""Import verified identical teachers/rows from the independently executed paired lane."""
import time
from pathlib import Path
import numpy as np
import drive
drive.bind()
import matrix as m
import evaluate as ev

PAIR=m.HERE.parent/'paired_five'
OUT=m.HERE/'reuse'
axes={'single':'single_teacher','global_raw':'global_teacher','global_raw_temporal':'dual_teacher'}


def values(pop):
    if pop!='S_April':return ev.get_data({'S_May':'MayS'}.get(pop,pop))
    loc=m.HERE.parent/'unseen_april';source=loc/'s_202504.npz';meta=m.q.read(loc/'sample.json')
    assert (loc.parent/'review/final_family_lock.json').exists()
    assert m.q.sha(source)==meta['sample']
    codes=m.q.read(m.SRC/'data.json')['codes'];assert [meta['names'][c] for c in codes]==m.q.read(m.SRC/'data.json')['classes']
    with np.load(source) as a:
        use=np.isin(a['y'],codes);code=np.full(53,-1,'i8');code[codes]=np.arange(20)
        return a['X'][use],code[a['y'][use]],a['day'][use],a['id'][use],a['weight'][use],meta['sample']


def run():
    OUT.mkdir(exist_ok=True)
    official=m.q.read(PAIR/'training_complete.json')['all_fits']
    for pop in ('S_May','S_April','202504','202505'):
        folder=PAIR/'predictions'/pop
        if not folder.exists():continue
        x,y,day,ids,w,source=values(pop)
        indices=np.concatenate([np.flatnonzero(y==k)[:3] for k in range(20)])
        rows=[]
        for src in sorted(folder.glob('*.npz')):
            tag=src.stem;key,ss=tag.split('_s');seed=int(ss)
            base=m.HERE if seed<303 else m.HERE/'replicate';cell=base/'matrix'/tag
            model=m.q.read(base/'matrix_lock.json')['cells'][tag]
            record=m.q.read(PAIR/tag/'adapted_KD.json')
            assert record['teacher_head']==model['global_raw_temporal'] and record['teacher_encoder']==model['single']
            assert official[tag]==m.q.sha(PAIR/tag/'complete.json')
            with np.load(src) as z:
                assert str(z['freeze'])==official[tag]
                np.testing.assert_array_equal(z['id'],ids)
                p={k:z[v] for k,v in axes.items()}
            receipt=OUT/f'{pop}_{tag}.json'
            if receipt.exists():
                rr=m.q.read(receipt);assert rr['imported_predictions']==m.q.sha(src) and rr['weights']==model
            else:
                local=ev.MatrixModel(cell,model).predict(x[indices])
                for k in p:np.testing.assert_array_equal(local[k],p[k][indices])
                m.q.dump(receipt,dict(imported_predictions=m.q.sha(src),paired_fit=official[tag],weights=model,source=source,
                                      sample_n=len(x),id_sha=m.rowhash(ids),verified_class_stratified_60=len(indices),
                                      acquisition_code=m.q.sha(PAIR/'assess_students.py')))
            for k,v in p.items():
                mm=ev.metrics(ev.confusion(y,v,w))
                rows.append(dict(population=pop,cell=key,seed=seed,readout=k,n=len(y),weighted_n=float(w.sum()),
                                 **{s:float(mm[s]) for s in ('natural','uniform','accuracy')}))
            if pop=='S_April':continue
            label={'S_May':'MayS'}.get(pop,pop);dest=base/'readout';dest.mkdir(exist_ok=True)
            target=dest/f'{label}_{tag}.npz';audit=target.with_suffix('.json')
            if audit.exists():
                aa=m.q.read(audit);assert aa['model_hashes']==model and aa['source_sha256']==source and aa['archive_sha256']==m.q.sha(target)
                with np.load(target) as z:
                    for k in p:np.testing.assert_array_equal(z[k],p[k])
            elif not target.exists():
                # Atomic output incl a separately verified receipt, read by the ordinary evaluator.
                m.to_npz(target,id=ids,y=y,day=day,weight=w,**p)
                m.q.dump(audit,dict(source_sha256=source,archive_sha256=m.q.sha(target),model_hashes=model,
                                    imported_source_sha=m.q.sha(src),import_receipt_sha=m.q.sha(receipt)))
        if rows:ev.csvwrite(OUT/f'{pop}_point.csv',rows)
        print(pop,len(rows)//3,'identical paired teacher cells',flush=True)


if __name__=='__main__':m.setup();run()

"""Confirm positional tree inputs on two seeds, then screen n5000 and SIZE stress."""
import json
from pathlib import Path
import pickle
import statistics
import time
import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
import generalization_lab as g
import run_tree_input_probe as probe


def main():
    root=Path(__file__).resolve().parent
    work=root/'tree_followup'
    work.mkdir(exist_ok=True)
    assert not (work/'summary.json').exists()
    read=lambda p:json.loads(p.read_text())
    digest=g.runner.legacy.digest
    original=read(root/'tree_input_probe/summary.json')
    assert original['status']=='stage_complete' and original['plan']['sklearn_version']==sklearn.__version__
    assert digest(probe.__file__)==original['plan']['source_sha256']['run_tree_input_probe.py']
    manifest=read(root/'current_runtime_results/expanded/data_manifest.json')
    g.runner.legacy.CLASSES=manifest['classes']
    g.runner.torch.set_num_threads(2)
    files=['validation.npz',*[f'train_seed{s}.npz' for s in [42,43,44]]]
    data_hashes={name:digest(root/'data'/name) for name in files}
    assert all(sha==manifest['artifacts'][name] for name,sha in data_hashes.items())
    configs=[(43,1000),(44,1000),(42,5000)]
    plan=dict(new_conditions=[dict(seed=s,budget=n,mode=m) for s,n in configs for m in original['plan']['models']],
        reused=dict(seed=42,budget=1000,source='tree_input_probe/summary.json',sha256=digest(root/'tree_input_probe/summary.json')),
        parameters=original['plan']['parameters'],data_sha256=data_hashes,sklearn_version=sklearn.__version__,
        source_sha256={Path(p).name:digest(p) for p in [__file__,probe.__file__,g.__file__,g.runner.__file__,g.runner.legacy.__file__]},
        stress=['baseline','size0.95','size1.05'],selection='Same February logloss early stopping; no stress-based checkpoint selection',
        scope='Confirm input representation at n1000 on three seeds; n5000 seed42 screen. Identical January/February rows to neural comparisons.',
        limit='Exploratory February comparisons; no independent test or deployment robustness claim.')
    g.runner.atomic_json(work/'plan.json',plan)
    rows=[]

    def evaluate(model,mode,val):
        results={}
        for variant in plan['stress']:
            raw=g.runner.clip(g.perturb(val['X'],variant,np.random.default_rng(20261001)))
            x,_=probe.features(raw,mode)
            with threadpool_limits(limits=2):
                probability=model.predict_proba(x)
            assert np.isfinite(probability).all() and np.allclose(probability.sum(1),1)
            results[variant]=g.runner.metrics(val['y'],probability.argmax(1))
        return results

    _,val,_,_,_,_=g.runner.training_data(root/'data',42,1000,'cpu')
    for saved in original['rows']:
        path=root/'tree_input_probe'/f'{saved["mode"]}.pkl'
        assert digest(path)==saved['checkpoint_sha256']
        model=pickle.loads(path.read_bytes())  # Only our just-created hash-verified local checkpoints.
        scores=evaluate(model,saved['mode'],val)
        assert scores['baseline']['macro_f1']==saved['val']['macro_f1']
        rows.append(dict(seed=42,budget=1000,mode=saved['mode'],scores=scores,reused=True,
            checkpoint_sha256=saved['checkpoint_sha256'],checkpoint_path=str(path)))
    for seed,budget in configs:
        train,val,tx,vx,_,_=g.runner.training_data(root/'data',seed,budget,'cpu')
        assert np.array_equal(np.bincount(train['y']),[budget]*20) and np.array_equal(np.bincount(val['y']),[200]*20)
        assert np.char.startswith(train['date'],'202501').all() and np.char.startswith(val['date'],'202502').all()
        assert not set(train['id'].tolist()) & set(val['id'].tolist())
        for mode in original['plan']['models']:
            started=time.perf_counter()
            x,names=probe.features(tx.numpy(),mode); v,val_names=probe.features(vx.numpy(),mode)
            assert names==val_names
            model=HistGradientBoostingClassifier(**plan['parameters'])
            print('TREE_FOLLOWUP_STARTED',seed,budget,mode,flush=True)
            with threadpool_limits(limits=2):
                model.fit(x,train['y'],X_val=v,y_val=val['y'])
            assert np.array_equal(model.classes_,np.arange(20))
            assert np.isfinite(model.train_score_).all() and np.isfinite(model.validation_score_).all()
            path=work/f'seed{seed}_n{budget}_{mode}.pkl'
            path.write_bytes(pickle.dumps(model,protocol=5))
            scores=evaluate(model,mode,val)
            row=dict(seed=seed,budget=budget,mode=mode,iterations=model.n_iter_,seconds=time.perf_counter()-started,
                scores=scores,checkpoint_sha256=digest(path),checkpoint_path=str(path),reused=False,
                train_score=model.train_score_.tolist(),validation_score=model.validation_score_.tolist())
            rows.append(row)
            g.runner.atomic_json(work/'progress.json',dict(status='running',rows=rows))
            print('TREE_FOLLOWUP_RESULT',json.dumps(dict(seed=seed,budget=budget,mode=mode,
                f1={k:v['macro_f1'] for k,v in scores.items()},seconds=row['seconds'])),flush=True)
    assert len(rows)==8
    summary={}
    for mode in original['plan']['models']:
        group=sorted([r for r in rows if r['budget']==1000 and r['mode']==mode],key=lambda r:r['seed'])
        assert [r['seed'] for r in group]==[42,43,44]
        values=[r['scores']['baseline']['macro_f1'] for r in group]
        summary[mode]=dict(values=values,mean=statistics.mean(values),sd=statistics.stdev(values))
    gains=[b-a for a,b in zip(summary['statistics']['values'],summary['packet_and_statistics']['values'])]
    g.runner.atomic_json(work/'summary.json',dict(status='stage_complete',plan=plan,rows=rows,n1000=summary,
        paired_gains=dict(values=gains,mean=statistics.mean(gains),sd=statistics.stdev(gains))))
    g.runner.atomic_json(work/'progress.json',dict(status='stage_complete',completed=8))
    print('TREE_FOLLOWUP_COMPLETE',json.dumps(summary),flush=True)


if __name__=='__main__':
    main()

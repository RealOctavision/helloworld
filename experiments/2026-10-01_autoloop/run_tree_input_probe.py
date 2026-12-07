"""Paired CPU histogram-tree probe: flow statistics versus packet positions plus statistics."""
import json
from pathlib import Path
import pickle
import time
import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
import runner


def features(ppi, mode):
    assert mode in ['statistics', 'packet_and_statistics']
    values, names = runner.statistics(ppi)
    assert values.shape == (len(ppi), 16)
    if mode == 'packet_and_statistics':
        values = np.column_stack([ppi.reshape(len(ppi), 90), values])
        names = [f'{channel}_packet{index+1}' for channel in ['IPT','DIR','SIZE'] for index in range(30)] + names
    assert values.shape[1] == len(names) and np.isfinite(values).all()
    return values, names


def main():
    root = Path(__file__).resolve().parent
    report = root/'tree_input_probe'
    report.mkdir(exist_ok=True)
    assert not (report/'summary.json').exists(), 'Existing study must remain unchanged'
    manifest = json.loads((root/'current_runtime_results/expanded/data_manifest.json').read_text())
    runner.legacy.CLASSES = manifest['classes']
    runner.torch.set_num_threads(2)
    hashes = {name:runner.legacy.digest(root/'data'/name) for name in ['train_seed42.npz','validation.npz']}
    assert all(sha == manifest['artifacts'][name] for name,sha in hashes.items())
    train,val,tx,vx,_,_ = runner.training_data(root/'data',42,1000,'cpu')
    assert len(train['y']) == 20000 and len(val['y']) == 4000
    assert np.array_equal(np.bincount(train['y']),[1000]*20) and np.array_equal(np.bincount(val['y']),[200]*20)
    assert np.char.startswith(train['date'],'202501').all() and np.char.startswith(val['date'],'202502').all()
    assert not set(train['id'].tolist()) & set(val['id'].tolist())
    config = dict(learning_rate=.1,max_iter=200,max_leaf_nodes=15,min_samples_leaf=20,
        l2_regularization=1.,early_stopping=True,scoring='loss',n_iter_no_change=20,
        random_state=42,categorical_features=None)
    plan = dict(models=['statistics','packet_and_statistics'],seed=42,budget=1000,parameters=config,
        feature_counts=[16,106],device='cpu',threads=2,sklearn_version=sklearn.__version__,
        data_sha256=hashes,source_sha256={Path(p).name:runner.legacy.digest(p) for p in [__file__,runner.__file__,runner.legacy.__file__]},
        selection='Same histogram gradient boosting classifier and January rows; February logloss early stopping; evaluate returned estimator',
        interpretation='Changes only tree input representation within this pair. Different learner from earlier LightGBM M0, so no isolated input-effect comparison against that older model.',
        limits='One seed and one budget; exploratory February result; packet features contain only observed IPT/DIR/SIZE, no SNI or IDs.')
    runner.atomic_json(report/'plan.json',plan)
    rows = []
    for mode in plan['models']:
        started=time.perf_counter()
        x,names=features(tx.numpy(),mode); v,val_names=features(vx.numpy(),mode)
        assert names == val_names
        model=HistGradientBoostingClassifier(**config)
        print('TREE_INPUT_STARTED',mode,x.shape,flush=True)
        with threadpool_limits(limits=2):
            model.fit(x,train['y'],X_val=v,y_val=val['y'])
            probability=model.predict_proba(v)
            train_prediction=model.predict(x)
        assert np.array_equal(model.classes_,np.arange(20)) and np.isfinite(probability).all()
        assert np.allclose(probability.sum(1),1)
        assert np.isfinite(model.train_score_).all() and np.isfinite(model.validation_score_).all()
        path=report/f'{mode}.pkl'
        path.write_bytes(pickle.dumps(model,protocol=5))
        prediction=probability.argmax(1)
        row=dict(mode=mode,features=names,iterations=model.n_iter_,seconds=time.perf_counter()-started,
            train=runner.metrics(train['y'],train_prediction),val=runner.metrics(val['y'],prediction),
            checkpoint_sha256=runner.legacy.digest(path),checkpoint_bytes=path.stat().st_size,
            train_score=model.train_score_.tolist(),validation_score=model.validation_score_.tolist())
        np.savez_compressed(report/f'{mode}_validation.npz',id=val['id'],y=val['y'],pred=prediction,probability=probability)
        rows.append(row)
        runner.atomic_json(report/'progress.json',dict(status='running',rows=rows))
        print('TREE_INPUT_RESULT',json.dumps(dict(mode=mode,f1=row['val']['macro_f1'],iterations=row['iterations'],seconds=row['seconds'])),flush=True)
    summary=dict(status='stage_complete',plan=plan,rows=rows,
        packet_input_gain_pp=100*(rows[1]['val']['macro_f1']-rows[0]['val']['macro_f1']))
    runner.atomic_json(report/'summary.json',summary)
    runner.atomic_json(report/'progress.json',dict(status='stage_complete',completed=2))
    print('TREE_INPUT_COMPLETE',summary['packet_input_gain_pp'],flush=True)


if __name__ == '__main__':
    main()

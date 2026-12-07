"""Paired comparison of the four fitted baselines and two frozen reference CNNs."""
import csv
import hashlib
import json
import numpy as np
from baselines import HERE, SOURCE, C, data, indices, read, dump, metric, sha
from benchmark_latency import entries
from bootstrap_test import score_cm


def csvwrite(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    out=HERE/'results';out.mkdir(exist_ok=True)
    refs=entries();d=data();ix=indices('test');y=np.array(d['y'][ix],dtype='i8')
    _,day_index=np.unique(np.array(d['day'][ix]),return_inverse=True);nd=int(day_index.max()+1)
    timing=read(HERE/'latency.json');timed={(r['model'],r['batch_size']):r for r in timing['rows']}
    rng=np.random.default_rng(1515815)
    weights=rng.multinomial(nd,np.full(nd,1/nd),1000).astype('f8')
    allrows=[];services=[];decisions=[];bootstrap={};point={};source_hashes={};contracts=[]
    expected_ids=hashlib.sha256(np.asarray(d['id'][ix]).tobytes()).hexdigest()
    # Baseline evaluation saves int16 labels; match that original order exactly.
    expected_labels=hashlib.sha256(np.array(d['y'][ix]).tobytes()).hexdigest()
    for r in refs:
        run=r['run'];kind=r['kind'];arm=r['arm'];name=r['name']
        if kind=='cnn_mlp':
            folder=SOURCE/'full_test'/run.name
            pred=np.load(folder/'predictions.npy');saved=read(folder/'metrics.json')['overall']
            proto=read(run/'protocol.json');complete=read(run/'complete.json')
            train_seconds=complete['elapsed_seconds'];emb_seconds=0.;steps=complete['completed_steps']
            parameters=proto['parameters'];source_hashes[str(folder/'evaluation.json')]=sha(folder/'evaluation.json')
            z=np.load(folder/'logits.npy',mmap_mode='r')
            prior=np.array(read(SOURCE/'medium/manifest.json')['train_support'],dtype='f8');prior/=prior.sum()
            bias=np.log(prior)-np.log(np.full(C,1/C))
            for decision,prediction in [('raw',z.argmax(1)),('common_prior',(z+bias).argmax(1)),('selected',pred)]:
                mm=metric(y,prediction)
                decisions.append(dict(model=name,kind=kind,arm=arm,decision=decision,
                    macro_f1_pct=100*mm['macro_f1'],accuracy_pct=100*mm['accuracy']))
        else:
            ev=read(run/'evaluation.json');fr=read(run/'frozen_selection.json')
            if ev['ordered_test_ids_sha256']!=expected_ids or ev['ordered_test_labels_sha256']!=expected_labels:
                raise RuntimeError('Baseline predictions are not on the identical ordered test cohort')
            if ev['freeze_sha256']!=sha(run/'frozen_selection.json'):
                raise RuntimeError('Modified freeze')
            for key,path in [('checkpoint_sha256',run/('best.txt' if kind=='lightgbm' else 'best.pt')),
                             ('bias_sha256',run/'selected_bias.json'),('protocol_sha256',run/'protocol.json'),
                             ('source_data_manifest_sha256',SOURCE/'data/manifest.json'),
                             ('test_indices_sha256',SOURCE/'data/test_indices.npy')]:
                if fr[key]!=sha(path):raise RuntimeError(f'Modified frozen artifact: {path}')
            folder=run/'full_test/selected';pred=np.load(folder/'predictions.npy');saved=read(folder/'metrics.json')['overall']
            proto=read(run/'protocol.json');complete=read(run/'complete.json')
            refproto=read(SOURCE/'runs'/proto['reference_run']/'protocol.json')
            if proto['train_indices_sha256']!=refproto['train_indices_sha256']:raise RuntimeError('Training mismatch')
            if proto['train_manifest_sha256']!=refproto['train_manifest_sha256']:raise RuntimeError('Training manifest mismatch')
            refcomplete=read(SOURCE/'runs'/proto['reference_run']/'complete.json')
            if kind=='frozen_linear' and (not complete['encoder_unchanged'] or
                    complete['batch_order_sha256']!=refcomplete['batch_order_sha256'] or
                    complete['completed_steps']!=refcomplete['completed_steps']):
                raise RuntimeError('Frozen encoder or matched update contract failed')
            contracts.append(dict(model=name,train_rows=proto['train_rows'],
                train_indices_sha256=proto['train_indices_sha256'],
                train_ids_sha256=proto['train_ids_sha256'],
                frozen_artifacts_unchanged=True,
                batch_order_sha256=complete.get('batch_order_sha256'),
                encoder_unchanged=complete.get('encoder_unchanged')))
            train_seconds=complete['elapsed_seconds'];emb_seconds=complete.get('embedding_seconds',0)
            steps=complete.get('completed_steps',complete.get('completed_rounds'))
            parameters=proto.get('total_parameters','tree model')
            source_hashes[str(run/'evaluation.json')]=sha(run/'evaluation.json')
            for score in ev['scores']:
                decisions.append(dict(model=name,kind=kind,arm=arm,**score))
        m=metric(y,pred)
        if abs(m['macro_f1']-saved['macro_f1'])>1e-12:raise RuntimeError('Stored score mismatch')
        point[name]=100*m['macro_f1']
        codes=y*C+pred.astype('i8')
        cms=np.bincount(day_index*C*C+codes,minlength=nd*C*C).reshape(nd,C*C)
        res=(weights@cms).reshape(1000,C,C)
        bootstrap[name]=100*score_cm(res)[0]
        ci=np.quantile(bootstrap[name],[.025,.975])
        p1,p256=timed[name,1],timed[name,256]
        allrows.append(dict(model=name,kind=kind,arm=arm,test_rows=len(y),macro_f1_pct=point[name],
            accuracy_pct=100*m['accuracy'],day_ci_low_pct=ci[0],day_ci_high_pct=ci[1],
            train_rows=proto['train_rows'],training_stage_s=train_seconds,embedding_stage_s=emb_seconds,
            completed_updates_or_rounds=steps,selected_step=read(run/'best_metrics.json').get('step',''),
            budget_unit='boosting rounds (53 trees each)' if kind=='lightgbm' else 'minibatch updates',
            cpu_batch1_p50_ms=p1['p50_ms'],cpu_batch1_p95_ms=p1['p95_ms'],
            cpu_batch256_p50_ms=p256['p50_ms'],cpu_batch256_flows_s=p256['flows_per_second'],
            parameters=parameters,checkpoint_MB=p1['checkpoint_bytes']/1e6,
            tree_budget_overrun_s=complete.get('budget_overrun_seconds',0)))
        for j,service in enumerate(proto.get('classes',read(SOURCE/'data/manifest.json')['classes'])):
            services.append(dict(model=name,arm=arm,service=service,support=m['support'][j],
                precision_pct=100*m['precision'][j],recall_pct=100*m['recall'][j],f1_pct=100*m['f1'][j]))
    effects=[]
    for r in allrows:
        if r['kind']=='cnn_mlp':continue
        ref='cnn_mlp_'+r['arm'];delta=bootstrap[ref]-bootstrap[r['model']]
        ci=np.quantile(delta,[.025,.975])
        effects.append(dict(reference=ref,baseline=r['model'],cnn_minus_baseline_pp=point[ref]-point[r['model']],
            day_ci_low_pp=ci[0],day_ci_high_pp=ci[1]))
    csvwrite(out/'comparison.csv',allrows);csvwrite(out/'services.csv',services);csvwrite(out/'paired_effects.csv',effects)
    csvwrite(out/'decision_rules.csv',decisions)
    dump(out/'verification.json',dict(ordered_test_ids_sha256=expected_ids,rows=len(y),models=len(allrows),
        original_source_hashes=source_hashes,metric_recomputed_from_predictions=True,
        matched_train_indices=True,contracts=contracts,bootstrap_days=nd,bootstrap_replicates=1000,seed=1515815,
        scope='One trained seed; paired day resampling uncertainty, not training-seed or external-site uncertainty'))
    print(json.dumps(allrows,ensure_ascii=False,indent=2))


if __name__=='__main__':main()

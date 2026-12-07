"""Matched first30 histogram statistics, followed by frozen timing sensitivity."""
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import sys
import time

import lightgbm as lgb
import numpy as np

HERE=Path(__file__).resolve().parent
MAIN=HERE.parent
FEATURE_SOURCE=MAIN.parent/'2026-11-02_student_followup/prefix_stats.py'
STRESS_SOURCE=MAIN/'ipt_stress/run.py'


def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


prefix_statistics=load_module('frozen_prefix37',FEATURE_SOURCE).prefix_statistics
perturb=load_module('frozen_ipt_perturb',STRESS_SOURCE).perturb
KEEP=[0,1,3,4]+list(range(5,21))
NAMES=['log_packet_count','log_total_bytes','log_duration_seconds','reverse_packet_fraction','reverse_byte_fraction']
NAMES += [f'{kind}_{direction}_bin{b}' for kind in ['size','ipt'] for direction in ['forward','reverse'] for b in range(8)]
ARMS={'no_ipt':KEEP,'with_ipt':list(range(37))}


def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def dump(path,value):
    path=Path(path);temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');temp.replace(path)


def metrics(y,probabilities):
    y=np.asarray(y,dtype=np.int64);pred=probabilities.argmax(1)
    cm=np.bincount(y*20+pred,minlength=400).reshape(20,20)
    tp=np.diag(cm).astype(float);support=cm.sum(1);count=cm.sum(0)
    def ratio(a,b):return np.divide(a,b,out=np.zeros_like(a,dtype=float),where=b>0)
    p,r=ratio(tp,count),ratio(tp,support);f1=ratio(2*p*r,p+r)
    return dict(accuracy=float(tp.sum()/len(y)),macro_f1=float(f1.mean()),macro_precision=float(p.mean()),
        macro_recall=float(r.mean()),ce=float(-np.log(np.clip(probabilities[np.arange(len(y)),y],1e-30,1)).mean()),
        precision=p.tolist(),recall=r.tolist(),f1=f1.tolist(),support=support.tolist(),confusion=cm.tolist())


def feature_checks():
    x=np.zeros((1,3,30),dtype='int32')
    x[0,:,:4]=[[0,8,8,1024],[1,-1,1,-1],[15,16,1023,1024]]
    a=prefix_statistics(x)
    assert a.shape==(1,37) and len(KEEP)==20 and len(NAMES)==37
    assert np.allclose(a[0,5:13],[.5,0,0,0,0,0,.5,0])
    assert a[0,22]==1 and a[0,36]==1
    scaled,_=perturb(x,dict(kind='scale',factor=2));b=prefix_statistics(scaled)
    assert np.array_equal(a[:,KEEP],b[:,KEEP])
    assert np.isclose(b[0,2],np.log1p(2.080)) and b[0,23]==1 and b[0,22]==0
    y=np.arange(20,dtype=np.uint8);assert metrics(y,np.eye(20))['macro_f1']==1


def main():
    out=HERE/'results'
    if out.exists():raise FileExistsError('Preserve existing fits and evaluation')
    feature_checks()
    config=json.loads((MAIN/'cnn_bundle/protocol.json').read_text())
    basic=json.loads((MAIN/'statistics_development/protocol.json').read_text())
    stress=json.loads((MAIN/'ipt_stress/bundle/protocol.json').read_text())
    previous=json.loads((MAIN/'ipt_stress/results/results.json').read_text())
    previous_audit={a['condition']:a['input_sha256'] for a in previous['perturbation_audits']}
    assert digest(STRESS_SOURCE)==stress['runner_sha256']
    assert digest(MAIN/'prepared/manifest.json')==config['split_manifest_sha256']
    assert digest(MAIN/'prepared/label_budgets/manifest.json')==config['label_manifest_sha256']==basic['label_manifest_sha256']
    assert config['classes']==stress['classes']
    data={};artifacts={}
    for name in ['validation','train_s701','train_s702']:
        path=MAIN/'cnn_bundle'/f'{name}.npz'
        artifacts[name]=digest(path);assert artifacts[name]==config['artifacts'][path.name]
        with np.load(path,allow_pickle=False) as z:data[name]=dict(z)
        original=MAIN/'prepared'/('validation.npz' if name=='validation' else f'label_budgets/{name}.npz')
        assert digest(original)==config['source_records'][name]['source_artifact_sha256']
        with np.load(original,allow_pickle=False) as z:
            assert np.array_equal(data[name]['id'],z['id']) and np.array_equal(data[name]['y'],z['y'])
        assert np.bincount(data[name]['y'],minlength=20).tolist()==[200 if name=='validation' else 2000]*20
    val=data['validation'];vx=prefix_statistics(val['X'])
    for seed in [701,702]:assert not np.intersect1d(data[f'train_s{seed}']['id'],val['id']).size
    settings=basic['settings']
    out.mkdir()
    protocol=dict(classes=config['classes'],seeds=[701,702],arms=list(ARMS),train_per_class=2000,
        validation_per_class=200,settings=settings,max_rounds=500,early_stopping_patience=30,
        selection='clean validation Macro-F1, lower CE, earlier iteration; freeze before all perturbations',
        features={arm:[NAMES[i] for i in cols] for arm,cols in ARMS.items()},feature_columns=ARMS,
        histogram_edges=[16,32,64,128,256,512,1024],
        provenance='Original first30 prefix_stats.py; no full-flow exporter statistics',
        conditions=stress['conditions'],noise_seeds=stress['noise_seeds'],
        stress_rule='Perturb raw stored IPT first, then recompute all 37 summaries; select 20/37 columns afterward',
        stress_caveat=stress['limitation'],test_scored=False,
        artifacts=artifacts,split_manifest_sha256=config['split_manifest_sha256'],
        label_manifest_sha256=config['label_manifest_sha256'],cnn_stress_protocol_sha256=digest(MAIN/'ipt_stress/bundle/protocol.json'),
        code_hashes=dict(runner=digest(Path(__file__)),features=digest(FEATURE_SOURCE),perturb=digest(STRESS_SOURCE)))
    dump(HERE/'protocol.json',protocol)
    dump(out/'environment.json',dict(python=platform.python_version(),numpy=np.__version__,lightgbm=lgb.__version__,
         device='local CPU',cpu_threads=1,protocol_sha256=digest(HERE/'protocol.json')))
    fits=[];models={};baseline_prob={};before={};start_all=time.perf_counter()
    for seed in [701,702]:
        train=data[f'train_s{seed}'];tx=prefix_statistics(train['X'])
        for arm,cols in ARMS.items():
            name=f'{arm}_s{seed}';folder=out/name;folder.mkdir()
            print(f'START {name}: {len(cols)} features, 40000 training, 4000 validation',flush=True)
            history=[];best={'key':None,'iteration':None}
            def evaluate(probabilities,dataset):
                m=metrics(val['y'],probabilities);step=len(history)+1;key=(m['macro_f1'],-m['ce'],-step)
                history.append(dict(iteration=step,macro_f1=m['macro_f1'],ce=m['ce']))
                if best['key'] is None or key>best['key']:best.update(key=key,iteration=step)
                return [('macro_f1',m['macro_f1'],True)]
            trainset=lgb.Dataset(tx[:,cols],label=train['y'],feature_name=[NAMES[i] for i in cols])
            valset=lgb.Dataset(vx[:,cols],label=val['y'],reference=trainset)
            t=time.perf_counter()
            model=lgb.train(dict(settings,seed=seed),trainset,num_boost_round=500,
                valid_sets=[valset],feval=evaluate,keep_training_booster=True,
                callbacks=[lgb.early_stopping(30,first_metric_only=True,verbose=False)])
            model.save_model(str(folder/'best.txt'),num_iteration=best['iteration'])
            frozen=lgb.Booster(model_file=str(folder/'best.txt'));prob=frozen.predict(vx[:,cols],num_threads=1)
            assert np.array_equal(prob,model.predict(vx[:,cols],num_iteration=best['iteration'],num_threads=1))
            record=dict(seed=seed,arm=arm,feature_count=len(cols),selected_iteration=best['iteration'],
                completed_iterations=len(history),elapsed_seconds=time.perf_counter()-t,validation=metrics(val['y'],prob),
                train_artifact_sha256=artifacts[f'train_s{seed}'],validation_artifact_sha256=artifacts['validation'],
                model_sha256=digest(folder/'best.txt'))
            dump(folder/'metrics.json',record);dump(folder/'history.json',history)
            np.savez_compressed(folder/'validation_predictions.npz',id=val['id'],y=val['y'],probabilities=prob)
            fits.append(record);models[name]=frozen;baseline_prob[name]=prob
            before[name]=hashlib.sha256(frozen.model_to_string().encode()).hexdigest()
            dump(out/'status.json',dict(state='training',completed_fits=len(fits),last_fit=name))
            print(json.dumps(dict(completed=name,f1=record['validation']['macro_f1'],
                                 best_iteration=best['iteration'],seconds=record['elapsed_seconds'])),flush=True)
    dump(out/'fits.json',fits)
    # No checkpoint changes or new fitting below this point.
    records=[];predictions=[];gt_logs=[];run_names=[];audits=[];start_stress=time.perf_counter()
    for condition in protocol['conditions']:
        altered,audit=perturb(val['X'],condition)
        assert audit['input_sha256']==previous_audit[condition['name']], 'Different CNN perturbation input'
        features=prefix_statistics(altered)
        assert np.array_equal(features[:,KEEP],vx[:,KEEP]), 'Timing entered non-time statistics'
        audits.append(dict(condition=condition['name'],**audit))
        for seed in [701,702]:
            for arm,cols in ARMS.items():
                name=f'{arm}_s{seed}';prob=models[name].predict(features[:,cols],num_threads=1)
                assert np.isfinite(prob).all() and np.allclose(prob.sum(1),1)
                baseline=baseline_prob[name]
                if arm=='no_ipt' or condition['kind']=='clean':assert np.array_equal(prob,baseline)
                record=dict(condition=condition['name'],group=condition['group'],seed=seed,arm=arm,
                    noise_seed=condition.get('noise_seed'),metrics=metrics(val['y'],prob),
                    changed_prediction_fraction=float(np.mean(prob.argmax(1)!=baseline.argmax(1))),
                    max_probability_change=float(np.abs(prob-baseline).max()))
                records.append(record);predictions.append(prob.argmax(1).astype('u1'))
                gt_logs.append(np.log(np.clip(prob[np.arange(len(val['y'])),val['y']],1e-30,1)))
                run_names.append(condition['name']+'__'+name)
        print(json.dumps(dict(condition=condition['name'],completed_evaluations=len(records),
                              seconds=time.perf_counter()-start_stress)),flush=True)
        dump(out/'status.json',dict(state='stress',completed_evaluations=len(records)))
    for name,model in models.items():assert hashlib.sha256(model.model_to_string().encode()).hexdigest()==before[name]
    np.savez_compressed(out/'predictions.npz',id=val['id'],y=val['y'],run_names=np.array(run_names),
                        pred=np.stack(predictions),gt_log_probability=np.stack(gt_logs))
    dump(out/'results.json',dict(status='complete',test_scored=False,model_state_unchanged=True,
        same_perturbed_inputs_as_cnn=True,no_ipt_features_and_probabilities_unchanged=True,
        fits=fits,records=records,perturbation_audits=audits,
        training_seconds=sum(f['elapsed_seconds'] for f in fits),stress_seconds=time.perf_counter()-start_stress,
        total_seconds=time.perf_counter()-start_all))
    dump(out/'status.json',dict(state='complete',completed_fits=4,completed_evaluations=56,test_scored=False))
    print('COMPLETE: four fresh LightGBM fits and 56 frozen-model evaluations',flush=True)


if __name__=='__main__':main()

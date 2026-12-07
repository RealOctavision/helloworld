"""Fixed low-confidence gate simulated exactly from previously saved predictions."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
import runner
from run_deadline_encoding_fusion import READ, local_path, fuse
from run_deadline_teacher_ensemble import evaluate_scores, EXCLUSIONS_SHA
from run_frozen_rejector import read_npz
from run_monthly_open_set import input_keys


def route(clean_pred, clean_score, fused_pred, fused_score, threshold):
    arrays=[np.asarray(x) for x in [clean_pred,clean_score,fused_pred,fused_score]]
    if not arrays[0].size or any(x.ndim!=1 or x.shape!=arrays[0].shape for x in arrays):
        raise ValueError('Expected equally sized nonempty prediction vectors')
    if not np.isfinite(threshold) or not 0<=threshold<=1:
        raise ValueError('Invalid gate threshold')
    for x in [arrays[1],arrays[3]]:
        if not np.isfinite(x).all() or (x<0).any() or (x>1).any():raise ValueError('Invalid confidence')
    if any(not np.issubdtype(x.dtype,np.integer) or (x<0).any() for x in [arrays[0],arrays[2]]):
        raise ValueError('Invalid class predictions')
    called=arrays[1]<threshold
    return np.where(called,arrays[2],arrays[0]),np.where(called,arrays[3],arrays[1]).astype(np.float64),called


def digest_predictions(data,pred,score,called):
    arrays={'id':data['id'].astype('<u4'),'y':data['y'].astype('<i8'),
        'pred':pred.astype('<i2'),'confidence':score.astype('<f8'),'secondary_called':called.astype('u1')}
    return {k:dict(shape=list(v.shape),dtype=v.dtype.str,sha256=hashlib.sha256(v.tobytes()).hexdigest()) for k,v in arrays.items()}


def routing_counts(data,called,pred,clean_pred,masks):
    y=data['y'];known=y>=0;bg=(y<0)&np.isin(data['app'],[0,51,52]);named=(y<0)&~bg
    output={}
    for name,mask in masks.items():
        entry={label:dict(rows=int((mask&kind).sum()),secondary_calls=int(called[mask&kind].sum()),
            secondary_rate=float(called[mask&kind].mean())) for label,kind in [('known',known),('named_unknown_apps',named),('background',bg),('all',np.ones(len(y),bool))]}
        k=mask&known
        entry['known_prediction_changes']=int((k&(pred!=clean_pred)).sum())
        entry['known_errors_corrected']=int((k&(clean_pred!=y)&(pred==y)).sum())
        entry['known_correct_broken']=int((k&(clean_pred==y)&(pred!=y)).sum())
        output[name]=entry
    return output


def main(root):
    root=root.resolve();report=root/'deadline_encoding_gate';report.mkdir(exist_ok=True)
    study_path=root/'deadline_encoding_fusion/summary.json';study=READ(study_path)
    assert study['status']=='stage_complete' and len(study['rows'])==30
    pairs=study['plan']['pairs'];assert len(pairs)==3 and all([m['role'] for m in pair]==['clean','joint'] for pair in pairs)
    exclusions_path=root/'deadline_teacher_ensemble/historical_exclusions.json';assert runner.legacy.digest(exclusions_path)==EXCLUSIONS_SHA
    negative_path=root/'deadline_encoding_student/work/january_rejector_train.npz'
    assert runner.legacy.digest(negative_path)=='e0596209f43ebee8d85494570452e1915c28f76d20d705f13b814f441619f607'
    validation_path=root/'deadline_encoding_student/work/validation.npz'
    assert runner.legacy.digest(validation_path)=='0eaae4fb8fb7402ad61e58082b4879a9a2c2aa15a3f0c3b5981c11fc3947a528'
    sources=[Path(__file__),study_path,negative_path,validation_path,exclusions_path,Path(runner.__file__),Path(runner.legacy.__file__),
        Path(__import__('run_deadline_encoding_fusion').__file__),Path(__import__('run_deadline_teacher_ensemble').__file__),
        Path(__import__('run_monthly_open_set').__file__),Path(__import__('run_scaled_open_set').__file__),Path(__import__('analyze_matched_coverage').__file__)]
    plan=dict(fusion_summary_sha256=runner.legacy.digest(study_path),pairs=pairs,evaluation_inputs=study['plan']['evaluation_inputs'],
        evaluations=30,new_fits=0,new_model_forwards=0,
        gate='Call secondstudent and use fixed1:1fusion iff cleanconfidence < its existingoriginalFebruary90%-retentionthreshold. Equality keepsclean. Otherwisekeepcleanprediction/confidence. No gate/weightsearch.',
        calibration='Mixedscore10thquantile(method=lower) on originalFebruary4000knownvalidation. Freeze mixedthreshold andgate acrossallmonths/variants.',
        storage='Derived prediction arrays are deterministically reconstructible from the already backedup clean/fusion predictions, fixedgate and thissource. Record canonicalarray hashes instead of duplicating30large NPZ files.',
        cost='Report secondarycall fractions perknown/namedoutside/background. Artificial50/50cohort; no wall-clocklatency inferred fromcounts.',
        limitations=study['plan']['limitations']+['Fixed posthoc gate evaluated on alreadyobservedcohorts; doesnotrepairhigh-confidencecleanerrors. Bothmodels stillneeded inmemory.'],
        source_sha256={str(p.relative_to(root)) if p.is_relative_to(root) else p.name:runner.legacy.digest(p) for p in sources})
    if (report/'plan.json').exists():assert READ(report/'plan.json')==plan
    else:runner.atomic_json(report/'plan.json',plan)
    validation=read_npz(validation_path);calibrations=[]
    for repeat,pair in enumerate(pairs):
        path=root/f'deadline_encoding_fusion/order{repeat}/validation_predictions.npz'
        previous=next(c for c in study['calibrations'] if c['repeat']==repeat)
        assert runner.legacy.digest(path)==previous['predictions_sha256'];saved=read_npz(path)
        assert all(np.array_equal(saved[k],validation[k]) for k in ['id','y']) and len(saved['y'])==4000
        assert np.array_equal(fuse(*saved['member_probabilities']),saved['probabilities'])
        clean=saved['member_probabilities'][0];combined=saved['probabilities'];gate=pair[0]['calibration']['rejection_threshold']
        assert float(np.quantile(clean.max(1),.1,method='lower'))==gate
        assert float(np.quantile(combined.max(1),.1,method='lower'))==previous['threshold']
        pred,score,called=route(clean.argmax(1),clean.max(1),combined.argmax(1),combined.max(1),gate)
        threshold=float(np.quantile(score,.1,method='lower'))
        record=dict(repeat=repeat,gate_threshold=gate,operating_threshold=threshold,
            known_retention=float((score>=threshold).mean()),secondary_rate=float(called.mean()),
            validation_macro_f1=runner.metrics(saved['y'],pred)['macro_f1'],source_predictions_sha256=previous['predictions_sha256'],
            derived_prediction_digests=digest_predictions(saved,pred,score,called))
        calibrations.append(record);runner.atomic_json(report/f'calibration_order{repeat}.json',record)
        print('ENCODING_GATE_CALIBRATION',repeat,record['secondary_rate'],record['validation_macro_f1'],flush=True)
    negatives=read_npz(negative_path);negative_keys=input_keys(negatives['X'][negatives['y']<0]);exclusions=READ(exclusions_path)
    names=READ(root/'evaluation/open_set_manifest.json')['app_names'];rows=[]
    for month,receipt in study['plan']['evaluation_inputs'].items():
        path=local_path(root,receipt['path']);assert runner.legacy.digest(path)==receipt['cropped_sha256'];data=read_npz(path)
        assert len(data['id'])==len(np.unique(data['id']))==200000 and np.char.startswith(data['date'],month).all()
        assert all(not np.intersect1d(data['id'],d['id']).size for d in [validation,negatives])
        masks={'all':np.ones(len(data['id']),bool),'without_original_exact_negative_training_inputs':~np.isin(input_keys(data['X']),negative_keys)}
        if month=='202410':masks['without_prior_exact_development_inputs']=~np.isin(data['id'],exclusions['matched_ids'])
        for old in [x for x in study['rows'] if x['month']==month]:
            repeat=old['repeat'];variant=old['variant'];cal=calibrations[repeat]
            runner.atomic_json(report/'progress.json',dict(status='evaluating_cached_predictions',repeat=repeat,month=month,variant=variant,completed=len(rows)))
            clean_ref=pairs[repeat][0]['prediction_references'][month][variant];clean_path=local_path(root,clean_ref['path'])
            fused_path=local_path(root,old['predictions_path'])
            assert runner.legacy.digest(clean_path)==clean_ref['sha256'] and runner.legacy.digest(fused_path)==old['predictions_sha256']
            clean=read_npz(clean_path);combined=read_npz(fused_path)
            assert all(np.array_equal(d[k],data[k]) for d in [clean,combined] for k in ['id','y'])
            pred,score,called=route(clean['pred'],clean['confidence'],combined['pred'],combined['confidence'],cal['gate_threshold'])
            assert np.array_equal(pred[~called],clean['pred'][~called]) and np.array_equal(score[~called],clean['confidence'][~called])
            groups=evaluate_scores(data,pred,score,cal['operating_threshold'],names,masks)
            assert all(groups[k]['rows']==old['groups'][k]['rows'] for k in groups)
            row=dict(repeat=repeat,month=month,variant=variant,groups=groups,
                routing=routing_counts(data,called,pred,clean['pred'],masks),
                references={'clean':clean_ref,'fusion':dict(path=str(fused_path),sha256=old['predictions_sha256'])},
                derived_prediction_digests=digest_predictions(data,pred,score,called))
            runner.atomic_json(report/f'order{repeat}_{month}_{variant}.json',row);rows.append(row)
            a=groups['all'];print('ENCODING_GATE_RESULT',repeat,month,variant,
                dict(f1=a['metrics']['natural']['macro_f1'],named_far=a['breakdown']['named_unknown_apps']['accept_rate'],routing=row['routing']['all']),flush=True)
            runner.atomic_json(report/'summary.json',dict(status='running',plan=plan,calibrations=calibrations,rows=rows))
    assert len(rows)==30
    runner.atomic_json(report/'summary.json',dict(status='stage_complete',plan=plan,calibrations=calibrations,rows=rows))
    runner.atomic_json(report/'progress.json',dict(status='stage_complete',completed=30,new_model_forwards=0))
    print('ENCODING_GATE_COMPLETE',30,flush=True)


def self_check():
    c=np.array([0,1,2]);f=np.array([2,0,1]);score=np.array([.4,.5,.6],np.float32);other=np.array([.7,.8,.9],np.float64)
    p,s,called=route(c,score,f,other,.5)
    assert np.array_equal(p,[2,1,2]) and np.array_equal(c,[0,1,2]) and np.array_equal(called,[True,False,False])
    assert np.array_equal(s,np.where(called,other,score))
    assert np.array_equal(route(c,score,f,other,0)[0],c) and np.array_equal(route(c,score,f,other,1)[0],f)
    for bad in [np.array([.1]),np.array([.1,np.nan,.9]),np.array([-.1,.5,.6])]:
        try:route(c,bad,f,other,.5)
        except ValueError:pass
        else:raise AssertionError('Invalid route input accepted')
    print('PASS: strictgate boundary, selected-only replacement, all/none gating, source preserved, invalid vectors rejected.')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path);parser.add_argument('--self-check',action='store_true');args=parser.parse_args()
    if args.self_check:self_check()
    elif args.root:main(args.root)
    else:parser.error('--root or --self-check required')

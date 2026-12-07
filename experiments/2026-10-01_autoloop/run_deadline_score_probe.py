"""Frozen-model MSP, normalized negative entropy and top-two margin comparison."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import torch
import runner
import student_lab as s
import student_selective_encoding as selective
import generalization_lab as g
from run_deadline_encoding_order import VARIANTS
from run_deadline_teacher_ensemble import evaluate_scores, EXCLUSIONS_SHA
from run_frozen_rejector import read_npz
from run_monthly_open_set import input_keys

READ=lambda p:json.loads(Path(p).read_text())
SCORES=['msp','entropy','margin']


def array_digest(value, dtype):
    array=np.ascontiguousarray(value,dtype=dtype)
    return dict(shape=list(array.shape),dtype=array.dtype.str,sha256=hashlib.sha256(array.tobytes()).hexdigest())


def ranking_scores(logits, temperature):
    if (logits.ndim!=2 or logits.shape[1]!=20 or not len(logits) or not torch.isfinite(logits).all()
            or isinstance(temperature,bool) or not math.isfinite(temperature) or temperature<=0):
        raise ValueError('Expected finite N-by-20 logits and positive temperature')
    probabilities=(logits/temperature).softmax(1)
    top=probabilities.topk(2,dim=1).values
    p=probabilities.double()
    entropy=(1+(p*p.clamp_min(torch.finfo(p.dtype).tiny).log()).sum(1)/math.log(20)).clamp(0,1)
    result=dict(msp=probabilities.max(1).values.numpy(),entropy=entropy.numpy(),margin=(top[:,0]-top[:,1]).numpy())
    assert all(np.isfinite(v).all() and ((v>=0)&(v<=1)).all() for v in result.values())
    return result


def main(root):
    root=root.resolve();report=root/'deadline_score_probe';report.mkdir(exist_ok=True)
    reference_path=root/'score_probe_references.json';references=READ(reference_path)
    assert references['status']=='verified_local_reference' and len(references['models'])==2
    for rel,sha in references['source_sha256'].items():assert runner.legacy.digest(root/rel)==sha,rel
    for model in references['models']:
        assert runner.legacy.digest(Path(model['run_dir'])/'best.pt')==model['checkpoint_sha256']
    identity={Path(path).name:runner.legacy.digest(path) for path in [__file__,g.__file__,s.__file__,runner.__file__,
        runner.legacy.__file__,selective.__file__,__import__('student_trainable_encoding').__file__,
        __import__('student_teacher_encoding').__file__,__import__('student_width4').__file__,
        __import__('run_deadline_teacher_ensemble').__file__,__import__('run_monthly_open_set').__file__,
        __import__('run_scaled_open_set').__file__,__import__('analyze_matched_coverage').__file__]}
    plan=dict(models=references['models'],reference_sha256=runner.legacy.digest(reference_path),source_sha256=identity,
        variants=VARIANTS,new_fits=0,model_input_conditions=20,score_evaluations=60,
        scoring='Use original February temperature. MSP=maxsoftmax; entropy=1+sum(p*log(p))/log20 inFP64 clipped[0,1]; margin=top1-top2 probability. Larger always means more likely accepted.',
        selection='No model/class prediction changes. Each score threshold is originalFebruary known10th percentile(method=lower), thenfixed. No evaluation-label tuning.',
        limitations=['Adaptive single-order screening on previouslyobserved CESNET months andsyntheticSIZE stress.',
            'Ranking scores are not probabilities of belonging to a known class. No entropy/margin ECE interpretation.',
            'Outside categories may be OE/pretraining-exposed. Exact exclusion does not remove allnear/syntheticduplicates.',
            'Matched-retention operatingpoints use evaluationlabels for diagnosis only. No deployment or CPU-speed claim.'])
    if (report/'plan.json').exists():assert READ(report/'plan.json')==plan
    else:runner.atomic_json(report/'plan.json',plan)
    assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    names=READ(root/'evaluation/open_set_manifest.json')['app_names']
    negative_path=root/'deadline_encoding_student/work/january_rejector_train.npz'
    assert runner.legacy.digest(negative_path)==references['negative_sha256']
    negative=read_npz(negative_path);negative_keys=input_keys(negative['X'][negative['y']<0])
    exclusions_path=root/'deadline_teacher_ensemble/historical_exclusions.json'
    assert runner.legacy.digest(exclusions_path)==EXCLUSIONS_SHA
    exclusions=READ(exclusions_path);rows=[];validations={}
    with selective.enabled():
        for ref in references['models']:
            run=Path(ref['run_dir']);work=run.parents[2]
            model,config,record=g.load_run(work,run,'cuda');model.requires_grad_(False)
            assert record['checkpoint_sha256']==ref['checkpoint_sha256']
            before=s.parameter_digest(model)
            val_path=work/'validation.npz';assert runner.legacy.digest(val_path)==references['validation_sha256']
            val=read_npz(val_path);val_logits=g.scores(model,val['X'],config,'cuda')
            val_pred=val_logits.argmax(1).numpy();temperature=ref['calibration']['temperature']
            val_scores=ranking_scores(val_logits,temperature)
            assert array_digest(val_pred,'<i8')==ref['validation_prediction_digest']
            thresholds={k:float(np.quantile(v[val['y']>=0],.1,method='lower')) for k,v in val_scores.items()}
            assert thresholds['msp']==ref['calibration']['rejection_threshold']
            directory=report/ref['label'];directory.mkdir(exist_ok=True)
            val_output=directory/'validation_scores.npz';np.savez_compressed(val_output,id=val['id'],y=val['y'],pred=val_pred,**val_scores)
            validations[ref['label']]=dict(temperature=temperature,thresholds=thresholds,validation_predictions_exact=True,
                msp_threshold_exact=True,predictions_sha256=runner.legacy.digest(val_output))
            runner.atomic_json(directory/'calibration.json',validations[ref['label']])
            print('SCORE_PROBE_CALIBRATION',json.dumps(dict(label=ref['label'],**validations[ref['label']])),flush=True)
            for month,variants in VARIANTS.items():
                source=root/f'deadline_encoding_student/evaluation/open_set_{month}_1000ms.npz'
                assert runner.legacy.digest(source)==references['evaluation_sha256'][month]
                data=read_npz(source)
                assert not np.intersect1d(data['id'],val['id']).size
                masks={'all':np.ones(len(data['y']),bool),
                    'without_original_exact_negative_training_inputs':~np.isin(input_keys(data['X']),negative_keys)}
                if month=='202410':masks['without_prior_exact_development_inputs']=~np.isin(data['id'],exclusions['matched_ids'])
                for variant in variants:
                    runner.atomic_json(report/'progress.json',dict(status='evaluating',model=ref['label'],month=month,variant=variant,completed_conditions=len(rows)))
                    logits=g.scores(model,data['X'],config,'cuda',variant);pred=logits.argmax(1).numpy()
                    values=ranking_scores(logits,temperature);expected=ref['conditions'][month+'/'+variant]
                    for key,dtype,value in [('id','<u8',data['id']),('y','<i8',data['y']),('pred','<i8',pred),('confidence','<f8',values['msp'])]:
                        assert array_digest(value,dtype)==expected['arrays'][key],(ref['label'],month,variant,key)
                    groups={name:evaluate_scores(data,pred,values[name],thresholds[name],names,masks) for name in SCORES}
                    for group,original in expected['groups'].items():
                        actual=groups['msp'][group]
                        assert actual['rows']==original['rows'] and actual['metrics']['natural']['macro_f1']==original['f1']
                        assert actual['operating']['known_coverage']==original['known_retention']
                        assert actual['breakdown']['named_unknown_apps']['accept_rate']==original['named_far']
                    for group in masks:
                        assert all(groups[name][group]['metrics']==groups['msp'][group]['metrics'] for name in SCORES)
                    output=directory/(month+'_'+variant+'_scores.npz')
                    np.savez_compressed(output,id=data['id'],y=data['y'],pred=pred,**values)
                    row=dict(label=ref['label'],month=month,variant=variant,checkpoint_sha256=ref['checkpoint_sha256'],
                        groups=groups,msp_arrays_exact=True,class_metrics_unchanged=True,scores_path=str(output),scores_sha256=runner.legacy.digest(output))
                    rows.append(row);runner.atomic_json(directory/(month+'_'+variant+'.json'),row)
                    print('SCORE_PROBE_RESULT',json.dumps(dict(label=ref['label'],month=month,variant=variant,
                        far90={name:next(x['named_false_accept'] for x in groups[name]['all']['matched'] if x['target_known_retention']==.9) for name in SCORES})),flush=True)
            assert s.parameter_digest(model)==before and runner.legacy.digest(run/'best.pt')==ref['checkpoint_sha256']
            del model;torch.cuda.empty_cache()
    assert len(rows)==20
    runner.atomic_json(report/'summary.json',dict(status='stage_complete',plan=plan,validations=validations,rows=rows))
    runner.atomic_json(report/'progress.json',dict(status='stage_complete',model_input_conditions=20,score_evaluations=60))
    print('SCORE_PROBE_COMPLETE',60,flush=True)


def self_check():
    torch.set_num_threads(1)
    logits=torch.zeros(4,20);logits[1,0]=1000;logits[1,1:]=-1000
    logits[2,:2]=5;logits[3]=torch.arange(20)/4
    values=ranking_scores(logits,1.25)
    assert np.array_equal(values['msp'],g.confidence(logits,1.25))
    assert abs(values['entropy'][0])<1e-7 and values['margin'][0]==0
    assert values['entropy'][1]==values['margin'][1]==values['msp'][1]==1
    assert values['margin'][2]==0 and values['entropy'][2]>values['entropy'][0]
    precise=ranking_scores(logits.double(),1.25)
    shifted=ranking_scores(logits.double()+32,1.25)
    for name in SCORES:np.testing.assert_allclose(precise[name],shifted[name],rtol=1e-12,atol=1e-12)
    for bad,t in [(logits,float('nan')),(logits,0),(logits[:,:2],1),(logits*float('inf'),1)]:
        try:ranking_scores(bad,t)
        except ValueError:pass
        else:raise AssertionError('Invalid inputs accepted')
    assert array_digest(np.array([.25,.5],dtype=np.float32),'<f8')==array_digest(np.array([.25,.5]),'<f8')
    print('PASS: exactFP32MSP, uniform/confident/tied predictions, entropy/margin range, FP64logitshift invariance, invalid input rejection, canonical digest')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path);parser.add_argument('--self-check',action='store_true');args=parser.parse_args()
    if args.self_check:self_check()
    elif args.root:main(args.root)
    else:parser.error('--root required')

"""V: exact TRAIN-negative cache join, then bounded frozen U-head diagnostics."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import inspect
import json
import math
import sys
import numpy as np
import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE.parent/'2026-10-03_domain_adaptation'))
import train_pilot as base
sys.path.insert(0,str(HERE.parent/'2026-10-01_autoloop'))
from run_deadline_score_probe import ranking_scores
SHA,READ,WRITE=base.SHA,base.READ,base.write
NOW=lambda:datetime.now(timezone.utc).isoformat()
BATCH=256


def arrays(path):
    with np.load(path,allow_pickle=False) as data:return {key:data[key].copy() for key in data.files}


def logit_stats(logits,temperature,gate):
    assert logits.dtype==torch.float64 and logits.ndim==2 and logits.shape[1]==20 and torch.isfinite(logits).all()
    lp=F.log_softmax(logits,dim=1)
    calibrated=F.log_softmax(logits/temperature,dim=1);p=calibrated.exp()
    entropy_confidence=(1+(p*calibrated).sum(1)/math.log(20)).clamp(0,1)
    policy=ranking_scores(logits.float(),temperature)['entropy']
    return dict(confidence=entropy_confidence.numpy(),msp=p.max(1).values.numpy(),
        uniform_oe_loss=(-lp.mean(1)).numpy(),uniform_oe_excess=(-lp.mean(1)-math.log(20)).numpy(),
        policy_score=policy,accepted=policy>=gate,argmax=logits.argmax(1).numpy())


def weighted_mean(values,weights):
    return float(np.dot(np.asarray(values,np.float64),weights)/weights.sum())


def metrics(stats,weights):
    fields=['confidence','msp','uniform_oe_loss','uniform_oe_excess']
    return dict(unique_rows=len(weights),training_weight=float(weights.sum()),
        unweighted={key:float(np.mean(stats[key])) for key in fields},
        U_training_weighted={key:weighted_mean(stats[key],weights) for key in fields},
        accepted_unique=int(stats['accepted'].sum()),rejected_unique=int((~stats['accepted']).sum()),
        accepted_training_weight=float(weights[stats['accepted']].sum()),rejected_training_weight=float(weights[~stats['accepted']].sum()),
        accepted_fraction_unique=float(stats['accepted'].mean()),accepted_fraction_weighted=weighted_mean(stats['accepted'],weights),
        argmax_class_counts=np.bincount(stats['argmax'],minlength=20).tolist(),
        argmax_class_training_weights=np.bincount(stats['argmax'],weights=weights,minlength=20).tolist(),
        accepted_class_counts=np.bincount(stats['argmax'][stats['accepted']],minlength=20).tolist())


def check_calculation():
    # One synthetic calculation, no optimizer or real input/head scoring.
    x=torch.zeros((2,20),dtype=torch.float64);x[1,0]=8
    stats=logit_stats(x,1.,.5);weights=np.asarray([1.,3.])
    assert abs(stats['uniform_oe_loss'][0]-math.log(20))<1e-14
    assert abs(stats['confidence'][0])<1e-14 and not stats['accepted'][0] and stats['accepted'][1]
    expanded=np.repeat(stats['uniform_oe_loss'],weights.astype(int))
    error=abs(weighted_mean(stats['uniform_oe_loss'],weights)-float(expanded.mean()))
    assert error<1e-14 and metrics(stats,weights)['accepted_training_weight']==3
    return dict(uniform_minimum_exact=True,weighted_mean_matches_expanded_error=error,synthetic_only=True,new_fits=0)


def prepare():
    assert not (HERE/'plan.json').exists() and not (HERE/'joins').exists(),'No overwrite or repeat registration'
    draft=READ(HERE/'design.draft.json');sources={}
    def verify(path,expected=None):
        path=Path(path);path=path if path.is_absolute() else ROOT/path
        key=str(path.resolve().relative_to(ROOT));digest=SHA(path)
        assert expected is None or digest==expected,key
        assert key not in sources or sources[key]==digest
        sources[key]=digest;return path
    for path,digest in draft['sources_sha256'].items():verify(path,digest)
    verify(HERE/'design.draft.json');verify(Path(__file__))
    protocol_path=verify('experiments/2026-10-03_input_contract/frozen_protocol.json');protocol=READ(protocol_path)
    eplan_path=verify('experiments/2026-10-04_source_consistency/plan.json');ep=READ(eplan_path)
    etrainer=verify(ep['paths']['trainer'],ep['sources_sha256'][ep['paths']['trainer']])
    esummary_path=verify('experiments/2026-10-04_source_consistency/runs/summary.json');esummary=READ(esummary_path)
    assert esummary['plan_sha256']==SHA(eplan_path) and esummary['trainer_sha256']==SHA(etrainer)
    design_path=verify(ep['paths']['original_design'],ep['sources_sha256'][ep['paths']['original_design']]);source=READ(design_path)['source_outside']
    corpus_path=verify(source['path'],source['sha256']);corpus=arrays(corpus_path)
    eligible=np.flatnonzero(corpus['y']<0);assert len(eligible)==10000 and np.char.startswith(corpus['date'][eligible],'202501').all()
    raw=base.r.cropped(corpus['X'][eligible],500);normalized=base.r.runner.clip(raw);ids=corpus['id'][eligible]
    assert base.ARRAY_SHA(raw,'<i4')==source['raw500_X_sha256']
    assert base.ARRAY_SHA(ids,'<u4')==source['training_ids_little_endian_uint32_sha256'] and len(np.unique(ids))==10000
    upath=verify('experiments/2026-10-04_matched_instagram_support/training_plan.json');up=READ(upath)
    uspath=verify('experiments/2026-10-04_matched_instagram_support/runs/summary.json');us=READ(uspath)
    verify(up['paths']['fitter'],us['fitter_sha256']);assert us['plan_sha256']==SHA(upath)
    assert us['status']=='training_only_solves_terminal' and us['development_forward_rows']==us['calibration_fits']==0
    joins=HERE/'joins';joins.mkdir();receipts={};entries={}
    for seed in [42,43,44]:
        key=str(seed);eh=HERE.parent/f'2026-10-04_source_consistency/runs/seed{seed}';uh=HERE.parent/f'2026-10-04_matched_instagram_support/runs/seed{seed}'
        em=READ(verify(eh/'metrics.json'));es=READ(verify(eh/'summary.json'));er=READ(verify(eh/'training_register.json',em['identity']['training_register_sha256']))
        assert es==esummary['seeds'][key] and es['arms']['E']==em and em['identity']==es['identity']
        assert em['target_receipt']==er['targets'] and er['targets']['teacher_state_unchanged'] and er['targets']['development_forward_rows']==0
        assert er['source_equivalence'].get('outside_raw500_sha256',er['source_equivalence'].get('source_outside_raw500_sha256'))==source['raw500_X_sha256']
        control_path=ep['per_seed'][key]['control_B_metrics'];bm=READ(verify(control_path,ep['sources_sha256'][control_path]))
        verify(bm['checkpoint_path'],bm['checkpoint_sha256'])
        assert er['targets']['checkpoint_path']==bm['checkpoint_path'] and er['targets']['checkpoint_sha256']==bm['checkpoint_sha256']
        assert er['targets']['state_sha256']==bm['final_state_sha256'] and bm['steps']==100 and bm['status']=='complete'
        assert em['identity']['control_B_checkpoint_sha256']==bm['checkpoint_sha256']
        schedule_path=ep['per_seed'][key]['base_schedule'];schedule=arrays(verify(schedule_path,em['identity']['schedule_sha256']))
        target_path=verify(eh/'source_targets.npz',er['targets']['target_file_sha256']);target=arrays(target_path)
        assert target['logits'].shape==(100,96,20) and target['logits'].dtype==np.float32 and np.isfinite(target['logits']).all()
        assert base.ARRAY_SHA(target['logits'],'<f4')==er['targets']['logits_array_sha256']
        assert np.array_equal(target['source_outside_indices'],schedule['outside'][:,:48])
        assert np.array_equal(target['source_known_indices'],schedule['common_source'])
        outside_idx=target['source_outside_indices'].ravel();b_logits=target['logits'][:,48:,:].reshape(4800,20)
        assert len(outside_idx)==4800 and ((outside_idx>=0)&(outside_idx<10000)).all()
        unique,inverse,occurrences=np.unique(outside_idx,return_inverse=True,return_counts=True)
        means=np.zeros((len(unique),20),np.float64);np.add.at(means,inverse,b_logits.astype(np.float64));means/=occurrences[:,None]
        max_range=0.;nonidentical=0;duplicate_groups=0
        for i,index in enumerate(unique):
            values=b_logits[outside_idx==index]
            if len(values)>1:
                duplicate_groups+=1;spread=float(np.ptp(values.astype(np.float64),axis=0).max());max_range=max(max_range,spread)
                nonidentical+=int(spread>0)
        saved=READ(verify(uh/'summary.json'));assert saved==us['seeds'][key]
        ur=READ(verify(uh/'feature_receipt.json',saved['identity']['feature_receipt_sha256']))
        assert ur==saved['feature_receipt'] and ur['extractor_state_unchanged']
        u=arrays(verify(uh/'features.npz',ur['feature_file_sha256']));um=READ(verify(uh/'input_manifest.json',ur['input_manifest_sha256']))
        for field,dtype,receipt_key in [('features','<f4','feature_array_sha256'),('y','<i8','labels_sha256'),
                ('multiplicity','<f8','multiplicity_float64_sha256'),('group','<i8','group_sha256')]:assert base.ARRAY_SHA(u[field],dtype)==ur[receipt_key]
        result=READ(verify(uh/'result.json',saved['result_sha256']));head_path=verify(uh/'terminal_head.pt',result['terminal_head_sha256'])
        assert result['finite_state'] and result['failure'] is None and result['precision']=='float64'
        u_positions=np.flatnonzero(u['group']==2);u_rows=[um['rows'][int(i)] for i in u_positions]
        u_indices=np.asarray([row['input_index'] for row in u_rows],np.int64)
        assert len(set(u_indices.tolist()))==len(u_indices)
        assert all(row['split']=='train' and row['group']==2 and row['y']==-1 and not row['known'] for row in u_rows)
        ih=HERE.parent/f'2026-10-04_frozen_feature_fit/runs/seed{seed}'
        ir=READ(verify(ih/'feature_receipt.json'));im=READ(verify(ih/'input_manifest.json',ir['input_manifest_sha256']))
        inp=arrays(verify(ih/'inputs.npz',ir['input_file_sha256']));feat=arrays(verify(ih/'features.npz',ir['feature_file_sha256']))
        assert base.ARRAY_SHA(inp['X'],'<f4')==ir['input_array_sha256'] and base.ARRAY_SHA(feat['features'],'<f4')==ir['feature_array_sha256']
        assert ir['extractor_state_sha256']==ur['extractor_state_sha256'] and ir['extractor_state_unchanged']
        i_lookup={row['id']:i for i,row in enumerate(im['rows'])}
        for position,index,row in zip(u_positions,u_indices,u_rows):
            original_i=i_lookup[row['id']]
            assert row==im['rows'][original_i]
            assert row['source_path']==source['path'] and row['source_id']==int(ids[index]) and row['source_file_row']==int(eligible[index])
            assert np.array_equal(inp['X'][original_i],normalized[index])
            assert np.array_equal(u['features'][position],feat['features'][original_i])
            assert u['y'][position]==-1 and u['multiplicity'][position]==row['multiplicity']
        matched=np.intersect1d(u_indices,unique);u_lookup={int(index):int(position) for index,position in zip(u_indices,u_positions)}
        b_lookup={int(index):i for i,index in enumerate(unique)}
        positions=np.asarray([u_lookup[int(index)] for index in matched]);bp=np.asarray([b_lookup[int(index)] for index in matched])
        assert len(matched)>0
        assert np.array_equal(u['multiplicity'][positions],occurrences[bp].astype(np.float64))
        join_path=joins/f'seed{seed}.npz'
        np.savez_compressed(join_path,features=u['features'][positions],y=u['y'][positions],U_multiplicity=u['multiplicity'][positions],
            source_indices=matched,source_ids=ids[matched],source_file_rows=eligible[matched],B_logits_mean=means[bp],B_occurrences=occurrences[bp],
            raw500_sha256=np.asarray([base.ARRAY_SHA(raw[i],'<i4') for i in matched]),normalized_input_sha256=np.asarray([base.ARRAY_SHA(normalized[i],'<f4') for i in matched]))
        verify(join_path)
        receipts[key]=dict(seed=seed,U_group2_unique_rows=len(u_positions),U_group2_training_weight=float(u['multiplicity'][u_positions].sum()),
            E_outside_target_draws=4800,E_outside_unique_indices=len(unique),matched_unique_rows=len(matched),matched_U_training_weight=float(u['multiplicity'][positions].sum()),
            unmatched_U_source_indices=np.setdiff1d(u_indices,unique).tolist(),unmatched_E_source_indices=np.setdiff1d(unique,u_indices).tolist(),
            coverage_of_U_group2=len(matched)/len(u_positions),coverage_of_E_unique=len(matched)/len(unique),coverage_of_full_TRAIN_outside10000=len(matched)/10000,
            raw_corpus_sha256=SHA(corpus_path),raw500_corpus_array_sha256=source['raw500_X_sha256'],
            source_index_ID_file_row_raw_normalized_input_join_exact=True,U_feature_identity_matches_I_exact=True,
            U_weights_match_E_occurrence_counts=True,all_labels_outside_and_split_TRAIN=True,known_target_columns_excluded=True,
            B_checkpoint_path=bm['checkpoint_path'],B_checkpoint_sha256=bm['checkpoint_sha256'],B_state_sha256=bm['final_state_sha256'],
            B_target_file_sha256=SHA(target_path),B_target_shape=[100,96,20],B_target_batch=96,B_target_dtype='float32',
            B_target_duplicate_groups=duplicate_groups,B_duplicate_nonidentical_groups=nonidentical,B_duplicate_max_logit_range=max_range,
            B_aggregation='Per-source-index arithmetic mean of logits in Float64, independent of all U scores',
            U_cached_feature_dtype='float32',U_feature_extractor_state_sha256=ur['extractor_state_sha256'],
            U_terminal_head_sha256=result['terminal_head_sha256'],join_path=str(join_path.relative_to(ROOT)),join_sha256=SHA(join_path),
            new_U_head_scores_before_registration=0,new_encoder_forwards=0)
        entries[key]=dict(join_path=str(join_path.relative_to(ROOT)),U_head_path=str(head_path.relative_to(ROOT)),
            operating_point=protocol['seeds'][key]['calibration'],unique_rows=len(matched),head_batch=BATCH,head_batches=(len(matched)+BATCH-1)//BATCH)
        del u,inp,feat
    for path in ['experiments/2026-10-04_source_consistency/readout.json','experiments/2026-10-04_source_consistency/decision.json',
        'experiments/2026-10-04_known_consistency/readout.json','experiments/2026-10-04_known_consistency/decision.json']:verify(path)
    for module in list(sys.modules.values()):
        filename=getattr(module,'__file__',None)
        if filename:
            path=Path(filename).resolve()
            if path.is_file() and path.suffix=='.py' and path.is_relative_to(ROOT) and '.venv' not in path.parts:verify(path)
    check=check_calculation();WRITE(HERE/'join_receipt.json',dict(status='TRAIN_join_verified_before_U_head_scoring',completed_utc=NOW(),seeds=receipts,calculation_check=check))
    verify(HERE/'join_receipt.json')
    plan=dict(status='registered_before_U_head_scoring',registered_utc=NOW(),stage=draft['stage'],seeds=[42,43,44],per_seed=entries,
        executor=str(Path(__file__).relative_to(ROOT)),join_receipt=str((HERE/'join_receipt.json').relative_to(ROOT)),sources_sha256=sources,
        scoring=dict(device='cpu',threads=1,interop_threads=1,nnpack=False,head_dtype='float64',cached_features='float32 cast to float64',
            head_batch=BATCH,B_cached_logits='float32, batch96 in eval with frozen full B; per-index mean in float64',
            confidence='Float64 softmax at original per-seed A temperature; one minus normalized entropy and MSP',
            uniform_OE='Float64 mean negative logsoftmax at T1; excess subtracts log20',
            fixed_policy='Original A temperature and >= entropy gate, exact existing ranking_scores arithmetic on logits cast FP32',
            T2_target_diagnostics='KL(Bmean_T2 || uniform), KL(Bmean_T2 || U_T2); descriptive only, no new loss fit',
            counting='Matched unique source indices and U training multiplicities, separately; no pooling seeds into independent samples'),
        declared_new_U_head_rows=sum(e['unique_rows'] for e in entries.values()),declared_new_U_head_batches=sum(e['head_batches'] for e in entries.values()),
        new_captures=0,new_fits=0,new_calibrations=0,new_encoder_forwards=0,evaluation_reference_rows_scored=0,development_rows_scored=0,
        U_head_scored_before_registration=False,threshold_sweeps=0,next_objective_chosen=False,policy_adopted=False,final_test_opened=False,
        limitations=['This is the scheduled TRAIN-negative intersection, not all10000 source negatives or any new evaluation sample.',
            'B cached logits come from full B with its own encoder; no B-head-on-A-feature substitution.',
            'B repeated inputs may differ slightly under varying batch96 positions/composition in FP32; the prespecified mean is diagnostic.',
            'U uses an FP64 terminal head on cached FP32 A features. It is not exactly the FP32 end-to-end deployed/readout model.',
            'Original policy thresholds are reused, with explicit FP32 scoring projection; no temperature/gate is fitted.',
            'E/F trained all897641 parameters with AdamW100/dropout; U fits8980 head parameters with LBFGS500/frozen encoder.'])
    WRITE(HERE/'plan.json',plan)
    print(json.dumps(dict(status=plan['status'],plan_sha256=SHA(HERE/'plan.json'),rows=plan['declared_new_U_head_rows'],batches=plan['declared_new_U_head_batches'],seeds=receipts)))


def main():
    plan_path=HERE/'plan.json';plan=READ(plan_path)
    assert plan['status']=='registered_before_U_head_scoring' and not plan['U_head_scored_before_registration']
    assert not (HERE/'readout.json').exists() and not (HERE/'scores').exists(),'No repeat scoring'
    for path,digest in plan['sources_sha256'].items():assert SHA(ROOT/path)==digest,path
    assert plan['executor']==str(Path(__file__).relative_to(ROOT)) and plan['seeds']==[42,43,44]
    join=READ(ROOT/plan['join_receipt']);output=HERE/'scores';output.mkdir();results={};counts=[]
    for seed in plan['seeds']:
        key=str(seed);entry=plan['per_seed'][key];data=arrays(ROOT/entry['join_path']);weights=data['U_multiplicity']
        assert len(weights)==entry['unique_rows'] and data['features'].dtype==np.float32
        head=torch.load(ROOT/entry['U_head_path'],map_location='cpu',weights_only=True)
        assert set(head)=={'weight','bias'} and head['weight'].dtype==head['bias'].dtype==torch.float64
        assert head['weight'].shape==(20,448) and head['bias'].shape==(20,)
        x=torch.from_numpy(data['features']).double();before={name:value.clone() for name,value in head.items()}
        U=torch.cat([F.linear(x[i:i+BATCH],head['weight'],head['bias']) for i in range(0,len(x),BATCH)])
        B=torch.from_numpy(data['B_logits_mean']);assert U.shape==B.shape==(len(weights),20) and U.dtype==B.dtype==torch.float64
        assert all(torch.equal(head[name],value) for name,value in before.items()) and torch.isfinite(U).all()
        policy=entry['operating_point'];a=logit_stats(B,policy['temperature'],policy['accept_threshold']);b=logit_stats(U,policy['temperature'],policy['accept_threshold'])
        pair_masks=dict(both_reject=~a['accepted']&~b['accepted'],B_accept_only=a['accepted']&~b['accepted'],
            U_accept_only=~a['accepted']&b['accepted'],both_accept=a['accepted']&b['accepted'])
        def subset(mask):
            return dict(unique_rows=int(mask.sum()),U_training_weight=float(weights[mask].sum()),
                source_indices=data['source_indices'][mask].tolist(),source_ids=data['source_ids'][mask].astype(np.int64).tolist())
        confidence_delta=b['confidence']-a['confidence'];oe_delta=b['uniform_oe_loss']-a['uniform_oe_loss']
        blp=F.log_softmax(B/2,dim=1);ulp=F.log_softmax(U/2,dim=1)
        target_uniform_kl=(blp.exp()*(blp+math.log(20))).sum(1).numpy()
        b_to_u_kl=(blp.exp()*(blp-ulp)).sum(1).numpy()
        both=dict(B=metrics(a,weights),U=metrics(b,weights))
        extra=dict(U_confidence_above_B=subset(confidence_delta>0),U_confidence_equal_B=subset(confidence_delta==0),
            U_confidence_below_B=subset(confidence_delta<0),U_above_B_on_B_rejected=subset((confidence_delta>0)&~a['accepted']),
            U_higher_uniform_OE_loss=subset(oe_delta>0),
            mean_confidence_delta=float(confidence_delta.mean()),weighted_mean_confidence_delta=weighted_mean(confidence_delta,weights),
            mean_uniform_OE_delta=float(oe_delta.mean()),weighted_mean_uniform_OE_delta=weighted_mean(oe_delta,weights))
        path=output/f'seed{seed}.npz'
        np.savez_compressed(path,source_indices=data['source_indices'],source_ids=data['source_ids'],U_multiplicity=weights,
            B_logits_mean=data['B_logits_mean'],U_logits=U.numpy(),B_confidence=a['confidence'],U_confidence=b['confidence'],
            B_uniform_OE=a['uniform_oe_loss'],U_uniform_OE=b['uniform_oe_loss'],B_policy_score=a['policy_score'],U_policy_score=b['policy_score'],
            B_accepted=a['accepted'],U_accepted=b['accepted'],B_T2_KL_to_uniform=target_uniform_kl,B_T2_KL_to_U=b_to_u_kl)
        results[key]=dict(coverage=join['seeds'][key],operating_point=policy,metrics=both,paired_policy={name:subset(mask) for name,mask in pair_masks.items()},
            relative_confidence=extra,target_distribution=dict(T=2.,B_KL_to_uniform_mean=float(target_uniform_kl.mean()),
                B_KL_to_uniform_weighted=weighted_mean(target_uniform_kl,weights),B_nonuniform_rows_above_1e_12=int((target_uniform_kl>1e-12).sum()),
                B_KL_to_U_mean=float(b_to_u_kl.mean()),B_KL_to_U_weighted=weighted_mean(b_to_u_kl,weights)),
            score_file=str(path.relative_to(ROOT)),score_file_sha256=SHA(path),head_rows=len(weights),head_batches=entry['head_batches'],weights_unchanged=True)
        counts.append(dict(seed=seed,unique_rows=len(weights),training_weight=float(weights.sum()),B_accept_unique=both['B']['accepted_unique'],
            U_accept_unique=both['U']['accepted_unique'],B_accept_weight=both['B']['accepted_training_weight'],U_accept_weight=both['U']['accepted_training_weight'],
            U_only_accept_unique=int(pair_masks['U_accept_only'].sum()),B_only_accept_unique=int(pair_masks['B_accept_only'].sum()),
            B_uniform_OE=both['B']['U_training_weighted']['uniform_oe_loss'],U_uniform_OE=both['U']['U_training_weighted']['uniform_oe_loss']))
        print(json.dumps(counts[-1]),flush=True)
    for path,digest in plan['sources_sha256'].items():assert SHA(ROOT/path)==digest,path
    prior_context=dict(E_F_parameter_count=897641,U_parameter_count=8980,E_F_optimizer='AdamW100 with training dropout',U_optimizer='LBFGS500 frozen encoder',
        source_known_correct_accepts=dict(D=933,E=949,F=948,denominator=1536),source_outside_accepts=dict(D=333,E=342,F=342,denominator=1536),
        all_global_guards_passed=dict(E=False,F=False),outside_KL_removal='Mixed per-seed/cohort effects; not uniform evidence for or against every outside-consistency loss',
        B_targets='Full source-only B last100 checkpoint with its own encoder; F reused E target cache bytes but omitted outside half',
        counting='Historical source numbers pool2cohorts×3seeds; shared rows are not independent1536 observations')
    result=dict(status='TRAIN_source_outside_confidence_diagnostic_complete',completed_utc=NOW(),plan_sha256=SHA(plan_path),executor_sha256=SHA(Path(__file__)),
        seeds=results,compact_summary=counts,prior_EF_context=prior_context,new_U_head_rows=sum(x['unique_rows'] for x in counts),
        new_U_head_batches=sum(value['head_batches'] for value in results.values()),new_encoder_forwards=0,new_fits=0,new_calibrations=0,new_captures=0,
        source_reference_rows_scored=0,development_rows_scored=0,threshold_sweeps=0,next_objective_chosen=False,
        all_source_hashes_unchanged=True,sources_sha256=plan['sources_sha256'],limitations=plan['limitations'],policy_adopted=False,final_test_opened=False)
    WRITE(HERE/'readout.json',result)
    decision=dict(status='TRAIN_diagnostic_complete_no_next_objective_selected',completed_utc=result['completed_utc'],readout_sha256=SHA(HERE/'readout.json'),
        seeds={key:dict(matched_unique_rows=value['coverage']['matched_unique_rows'],U_exceeds_B_mean_confidence=value['relative_confidence']['mean_confidence_delta']>0,
            U_accepts_B_rejected_rows=value['paired_policy']['U_accept_only']['unique_rows'],B_nonuniform_T2_rows=value['target_distribution']['B_nonuniform_rows_above_1e_12']) for key,value in results.items()},
        justified=['Exact TRAIN input/feature/index pairing supports a descriptive B-versus-U confidence comparison on the declared intersection.',
            'A nonuniform B distribution and a uniform OE target have different optima; preserving B also preserves its existing TRAIN-negative class preferences.',
            'Separately report U-only accepts and B-only accepts rather than treating all consistency as uniformly beneficial or harmful.'],
        not_justified=['No evidence of held-out generalization, restored source guards, or policy adoption is created by this TRAIN analysis.',
            'No proposed new loss has been trained or selected; E/F differences cannot be transferred unchanged to a frozen-head regime.',
            'Head-only FP64 and cached B batch96 diagnostics do not establish exact FP32 end-to-end score equivalence.'],
        prior_EF_context=prior_context,next_objective_chosen=False,new_fits=0,policy_adopted=False,final_test_opened=False)
    WRITE(HERE/'decision.json',decision)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);actions=parser.add_mutually_exclusive_group(required=True)
    actions.add_argument('--prepare-and-register',action='store_true');actions.add_argument('--execute',action='store_true');args=parser.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    with torch.inference_mode(),torch.backends.nnpack.flags(enabled=False):
        if args.prepare_and_register:prepare()
        else:main()

"""W: fixed January TRAIN exposure strata; no fit or A-encoder forward."""
from pathlib import Path
import argparse
import importlib.util
import inspect
import json
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
VPATH=HERE.parent/'2026-10-04_source_confidence_diagnostic/diagnose_train_confidence.py'
spec=importlib.util.spec_from_file_location('W_immutable_V',VPATH)
V=importlib.util.module_from_spec(spec);spec.loader.exec_module(V)
base=V.base
SHA,READ,WRITE,NOW=V.SHA,V.READ,V.WRITE,V.NOW
SEEDS=[42,43,44]
STRATA=['seen_by_both_final_stages','B_continuation_only','U_head_only','neither_final_stage']
VHOME=VPATH.parent
MH=HERE.parent/'2026-10-04_full_source_oe_head'
UH=HERE.parent/'2026-10-04_matched_instagram_support'


def rel(path):return str(Path(path).resolve().relative_to(ROOT))

def source_data(plan):
    corpus=V.arrays(ROOT/plan['input']['path']);eligible=np.flatnonzero(corpus['y']<0)
    assert len(eligible)==10000 and np.char.startswith(corpus['date'][eligible],'202501').all()
    raw=base.r.cropped(corpus['X'][eligible],500)
    x=np.ascontiguousarray(base.r.runner.clip(raw),dtype=np.float32)
    result={key:corpus[key][eligible] for key in ['id','y','app','date']}
    result.update(X=x,raw=raw,file_rows=eligible)
    assert len(np.unique(result['id']))==10000
    return result


def m_features(seed):
    folder=MH/f'runs/seed{seed}';receipt=READ(folder/'feature_receipt.json')
    data=V.arrays(folder/'features.npz');manifest=READ(folder/'input_manifest.json')
    positions=np.flatnonzero(data['group']==2);rows=[manifest['rows'][int(i)] for i in positions]
    assert np.array_equal([row['input_index'] for row in rows],np.arange(10000))
    assert len(positions)==10000 and (data['y'][positions]==-1).all() and (data['multiplicity'][positions]==1).all()
    return data['features'][positions].copy(),rows,receipt


def summarize(a,b,mask,background):
    n=int(mask.sum())
    result=dict(rows=n,background_rows=int((mask&background).sum()),named_outside_rows=int((mask&~background).sum()))
    for label,stats in [('B',a),('U',b)]:
        result[label]=dict(accepted=int(stats['accepted'][mask].sum()),rejected=int((~stats['accepted'][mask]).sum()),
            accept_fraction=float(stats['accepted'][mask].mean()) if n else None,
            means={key:float(stats[key][mask].mean()) if n else None for key in ['confidence','msp','uniform_oe_loss','uniform_oe_excess']})
    result['paired']=dict(both_reject=int((mask&~a['accepted']&~b['accepted']).sum()),
        B_accept_only=int((mask&a['accepted']&~b['accepted']).sum()),U_accept_only=int((mask&~a['accepted']&b['accepted']).sum()),
        both_accept=int((mask&a['accepted']&b['accepted']).sum()))
    result['U_minus_B_accepts']=result['U']['accepted']-result['B']['accepted']
    return result


def prepare():
    assert not (HERE/'plan.json').exists() and not (HERE/'scores').exists(),'No repeat registration'
    draft_path=HERE/'design.draft.json';draft=READ(draft_path)
    draft['motivation']='V found lower U mean confidence, U-training-weighted uniform-OE loss and total false acceptance on all three matched TRAIN subsets. Unweighted uniform-OE increased slightly for seed43. An overall TRAIN-overconfidence explanation is not supported; inspect final-stage exposure before considering a new suppression loss.'
    draft['metadata_summary']='Preserve January app/date and describe background codes0/51/52 versus other named outside categories; no additional scoring or per-service search.'
    WRITE(draft_path,draft)
    sources={}
    def pin(path,expected=None):
        path=Path(path);path=path if path.is_absolute() else ROOT/path
        digest=SHA(path);key=rel(path)
        assert expected is None or digest==expected,key
        assert key not in sources or sources[key]==digest
        sources[key]=digest;return path
    for path,digest in draft['sources_sha256'].items():pin(path,digest)
    pin(draft_path);pin(Path(__file__));pin(VPATH)
    vp=READ(pin(VHOME/'plan.json'));vr=READ(pin(VHOME/'readout.json'));vj=READ(pin(VHOME/'join_receipt.json'))
    assert vr['plan_sha256']==SHA(VHOME/'plan.json') and vr['executor_sha256']==SHA(VPATH)
    ep=READ(pin('experiments/2026-10-04_source_consistency/plan.json'))
    original=READ(pin(ep['paths']['original_design']))['source_outside']
    protocol=READ(pin(ep['paths']['protocol']))
    corpus=source_data(draft);background=np.isin(corpus['app'],[0,51,52])
    assert background.sum()==5000
    builder=pin('experiments/2026-10-01_autoloop/prepare_rejector_data.py')
    appmanifest=READ(pin('experiments/2026-10-01_autoloop/rejector_data/data_manifest.json'))
    assert {k:appmanifest['app_names'][str(k)] for k in [0,51,52]}=={0:'default-background',51:'google-background',52:'facebook-background'}
    assert appmanifest['npz_sha256']==SHA(ROOT/draft['input']['path']) and '[0,51,52]' in builder.read_text()
    assert base.ARRAY_SHA(corpus['raw'],'<i4')==original['raw500_X_sha256']
    assert base.ARRAY_SHA(corpus['id'],'<u4')==original['training_ids_little_endian_uint32_sha256']
    trainer=pin(Path(base.__file__))
    train_source=inspect.getsource(base.train_arm)
    assert "data['outside'][draws['outside'][step]]" in train_source and 'for step in range(100)' in train_source
    confirmation=pin('experiments/2026-10-04_native_oe_confirmation/train.py')
    assert 'base.train_arm(' in confirmation.read_text()
    receipts={};entries={}
    for seed in SEEDS:
        key=str(seed);ee=ep['per_seed'][key];ve=vp['per_seed'][key]
        bm=READ(pin(ee['control_B_metrics']));pin(bm['checkpoint_path'],bm['checkpoint_sha256'])
        schedule=V.arrays(pin(ee['base_schedule']));outside=schedule['outside']
        assert outside.shape==(100,64) and bm['steps']==100 and bm['outside_draws']==6400 and bm['arm']=='B'
        assert bm['checkpoint_sha256']==vj['seeds'][key]['B_checkpoint_sha256']
        assert bm['final_state_sha256']==vj['seeds'][key]['B_state_sha256']
        # E/V proves the same schedule first48 provided the exact B-cache inputs.
        assert SHA(ROOT/ee['base_schedule'])==ep['sources_sha256'][ee['base_schedule']]
        um=READ(pin(UH/f'runs/seed{seed}/input_manifest.json'))
        urows=[row for row in um['rows'] if row['group']==2]
        ui=np.asarray([row['input_index'] for row in urows],np.int64)
        assert len(np.unique(ui))==len(ui) and sum(row['multiplicity'] for row in urows)==4800
        assert np.array_equal(ui,np.unique(outside[:,:48]))
        for row in urows:
            index=row['input_index']
            assert row['split']=='train' and row['y']==-1 and row['source_path']==draft['input']['path']
            assert row['source_id']==int(corpus['id'][index]) and row['source_file_row']==int(corpus['file_rows'][index])
        vjoin=V.arrays(pin(ve['join_path'],vj['seeds'][key]['join_sha256']))
        vs=V.arrays(pin(vr['seeds'][key]['score_file'],vr['seeds'][key]['score_file_sha256']))
        assert np.array_equal(vjoin['source_indices'],ui) and np.array_equal(vs['source_indices'],ui)
        assert np.array_equal(vs['source_ids'],corpus['id'][ui]) and np.array_equal(vjoin['source_file_rows'],corpus['file_rows'][ui])
        for name in ['features.npz','input_manifest.json','feature_receipt.json']:pin(MH/f'runs/seed{seed}/{name}')
        features,mrows,mr=m_features(seed);ir=mr['input_receipt']
        assert SHA(MH/f'runs/seed{seed}/features.npz')==mr['feature_file_sha256']
        assert SHA(MH/f'runs/seed{seed}/input_manifest.json')==mr['input_manifest_sha256']
        assert mr['extractor_state_unchanged'] and mr['extractor_state_sha256']==vj['seeds'][key]['U_feature_extractor_state_sha256']
        assert mr['A_checkpoint_sha256']==ee['initial_model']['checkpoint_sha256']
        for field,array,dtype in [('raw500_source_OE_sha256',corpus['raw'],'<i4'),('normalized_full_source_OE_input_sha256',corpus['X'],'<f4'),('source_OE_ids_sha256',corpus['id'],'<u4'),('eligible_file_rows_sha256',corpus['file_rows'],'<i8')]:
            assert ir[field]==base.ARRAY_SHA(array,dtype)
        for i,row in enumerate(mrows):
            assert row['source_id']==int(corpus['id'][i]) and row['source_file_row']==int(corpus['file_rows'][i]) and row['source_path']==draft['input']['path']
            assert row['split']=='train' and row['y']==-1 and not row['known']
        assert np.array_equal(features[ui],vjoin['features']) and features.dtype==np.float32
        assert np.array_equal(vs['B_logits_mean'],vjoin['B_logits_mean']) and vs['U_logits'].dtype==np.float64
        pin(ve['U_head_path'],vj['seeds'][key]['U_terminal_head_sha256'])
        assert ve['operating_point']==protocol['seeds'][key]['calibration']
        bseen=np.zeros(10000,bool);bseen[np.unique(outside)]=True
        useen=np.zeros(10000,bool);useen[ui]=True
        masks=[bseen&useen,bseen&~useen,~bseen&useen,~bseen&~useen]
        assert np.stack(masks).sum(0).tolist()==[1]*10000
        strata={name:dict(rows=int(mask.sum()),background_rows=int((mask&background).sum()),named_outside_rows=int((mask&~background).sum()),indices_sha256=base.ARRAY_SHA(np.flatnonzero(mask),'<i8')) for name,mask in zip(STRATA,masks)}
        missing=np.flatnonzero(~useen)
        receipts[key]=dict(B_outside_draws=6400,B_outside_unique=int(bseen.sum()),U_outside_draws=4800,U_outside_unique=int(useen.sum()),
            strata=strata,all_rows_unique_exhaustive=True,M_V_U_overlap_feature_exact=True,source_index_ID_file_row_exact=True,
            M_A_extractor_matches_U=True,extractor_state_sha256=mr['extractor_state_sha256'],
            outside_schedule_sha256=base.ARRAY_SHA(outside,'<i8'),source_normalized_sha256=base.ARRAY_SHA(corpus['X'],'<f4'),
            new_U_indices_sha256=base.ARRAY_SHA(missing,'<i8'),reused_U_logits_sha256=base.ARRAY_SHA(vs['U_logits'],'<f8'))
        entries[key]=dict(B_metrics=ee['control_B_metrics'],B_checkpoint=bm['checkpoint_path'],B_schedule=ee['base_schedule'],
            U_head=ve['U_head_path'],V_join=ve['join_path'],V_scores=vr['seeds'][key]['score_file'],M_features=rel(MH/f'runs/seed{seed}/features.npz'),
            operating_point=ve['operating_point'],new_B_rows=10000,new_B_batches=105,new_U_rows=len(missing),new_U_batches=(len(missing)+255)//256,reused_U_rows=len(ui))
        del features
    # Pin actually imported repository code, not unrelated historic data graphs.
    for module in list(sys.modules.values()):
        filename=getattr(module,'__file__',None)
        if filename:
            path=Path(filename).resolve()
            if path.is_file() and path.suffix=='.py' and path.is_relative_to(ROOT) and '/.venv/' not in str(path):pin(path)
    receipt=dict(status='identity_and_exposure_verified_before_scoring',created_utc=NOW(),seeds=receipts,
        B_schedule_evidence=dict(trainer=rel(trainer),trainer_sha256=SHA(trainer),confirmation_trainer=rel(confirmation),expression="data['outside'][draws['outside'][step]]",steps=100,per_step_rows=64),
        background_mapping={str(k):appmanifest['app_names'][str(k)] for k in [0,51,52]},background_rows=5000,named_outside_rows=5000,
        V_synthetic_calculation_inherited='Unchanged V.logit_stats; V prior calculation passed. W introduces no new probability/weight formula.',
        all_inputs_TRAIN=True,model_scores_before_registration=0)
    WRITE(HERE/'identity_receipt.json',receipt);pin(HERE/'identity_receipt.json')
    work=dict(B_full_model_rows=sum(e['new_B_rows'] for e in entries.values()),B_full_model_batches=sum(e['new_B_batches'] for e in entries.values()),
        new_U_head_rows=sum(e['new_U_rows'] for e in entries.values()),new_U_head_batches=sum(e['new_U_batches'] for e in entries.values()),reused_V_U_head_rows=sum(e['reused_U_rows'] for e in entries.values()))
    for field,value in work.items():assert value==draft['expected_work_if_registered'][field],field
    plan=dict(status='registered_before_any_W_scoring',registered_utc=NOW(),stage=draft['stage'],seeds=SEEDS,executor=rel(__file__),
        input=draft['input'],per_seed=entries,sources_sha256=sources,identity_receipt=rel(HERE/'identity_receipt.json'),
        runtime=dict(device='cpu',threads=1,precision_B='float32',precision_U='float64 on cached float32 A features',B_batch=96,U_batch=256,NNPACK=False,torch_version=torch.__version__,deterministic=True),
        scoring='Unchanged V.logit_stats: original A temperature and >= entropy gate; FP32 ranking projection; unweighted unique corpus rows',
        strata=STRATA,background_codes=[0,51,52],work=work,limitations=draft['limitations']+[draft['comparison']['precision_limit']],
        new_fits=0,new_calibrations=0,new_captures=0,new_A_encoder_forwards=0,development_rows=0,source_reference_rows=0,threshold_sweeps=0,policy_adopted=False,final_test_opened=False)
    WRITE(HERE/'plan.json',plan)
    print(json.dumps(dict(status=plan['status'],plan_sha256=SHA(HERE/'plan.json'),work=work,strata={k:v['strata'] for k,v in receipts.items()})),flush=True)


def execute():
    plan=READ(HERE/'plan.json');assert plan['status']=='registered_before_any_W_scoring' and plan['seeds']==SEEDS
    assert not (HERE/'scores').exists() and not (HERE/'readout.json').exists(),'No duplicate scoring'
    for path,digest in plan['sources_sha256'].items():assert SHA(ROOT/path)==digest,path
    receipt=READ(HERE/'identity_receipt.json');corpus=source_data(plan);background=np.isin(corpus['app'],plan['background_codes'])
    protocol=READ(ROOT/'experiments/2026-10-03_input_contract/frozen_protocol.json')
    base.r.runner.legacy.CLASSES=protocol['class_order'];base.teacher.legacy.CLASSES=protocol['class_order']
    output=HERE/'scores';output.mkdir();results={};compact=[];started=NOW();clock=time.monotonic()
    for seed in SEEDS:
        key=str(seed);entry=plan['per_seed'][key];bm=READ(ROOT/entry['B_metrics'])
        model=base.teacher.make_model(bm['config']);state=torch.load(ROOT/entry['B_checkpoint'],map_location='cpu',weights_only=True)
        assert base.state_digest(state)==bm['final_state_sha256']
        model.load_state_dict(state,strict=True);model.eval();model.requires_grad_(False)
        x=torch.from_numpy(corpus['X']);B=torch.cat([model(x[i:i+96]) for i in range(0,10000,96)])
        assert B.shape==(10000,20) and B.dtype==torch.float32 and torch.isfinite(B).all()
        assert base.state_digest(model.state_dict())==bm['final_state_sha256']
        del model,state
        cached=V.arrays(ROOT/entry['V_scores']);ui=cached['source_indices'];useen=np.zeros(10000,bool);useen[ui]=True
        missing=np.flatnonzero(~useen);features,_,_=m_features(seed)
        head=torch.load(ROOT/entry['U_head'],map_location='cpu',weights_only=True)
        assert set(head)=={'weight','bias'} and all(v.dtype==torch.float64 for v in head.values())
        before=base.state_digest(head);U=torch.empty((10000,20),dtype=torch.float64)
        U[ui]=torch.from_numpy(cached['U_logits'])
        for offset in range(0,len(missing),256):
            index=missing[offset:offset+256];U[index]=F.linear(torch.from_numpy(features[index]).double(),head['weight'],head['bias'])
        assert torch.isfinite(U).all() and base.state_digest(head)==before and np.array_equal(U[ui].numpy(),cached['U_logits'])
        policy=entry['operating_point'];a=V.logit_stats(B.double(),policy['temperature'],policy['accept_threshold']);b=V.logit_stats(U,policy['temperature'],policy['accept_threshold'])
        assert np.array_equal(b['accepted'][ui],cached['U_accepted']) and np.array_equal(b['policy_score'][ui],cached['U_policy_score'])
        assert np.array_equal(b['confidence'][ui],cached['U_confidence']) and np.array_equal(b['uniform_oe_loss'][ui],cached['U_uniform_OE'])
        schedule=V.arrays(ROOT/entry['B_schedule']);bseen=np.zeros(10000,bool);bseen[np.unique(schedule['outside'])]=True
        masks=[bseen&useen,bseen&~useen,~bseen&useen,~bseen&~useen]
        codes=np.empty(10000,np.int8)
        for i,mask in enumerate(masks):
            assert base.ARRAY_SHA(np.flatnonzero(mask),'<i8')==receipt['seeds'][key]['strata'][STRATA[i]]['indices_sha256'];codes[mask]=i
        groups={name:summarize(a,b,mask,background) for name,mask in zip(STRATA,masks)}
        allmask=np.ones(10000,bool)
        for name,mask in list(zip(STRATA,masks))+[('full_pool',allmask),('U_head_unused',~useen)]:
            target=groups.get(name)
            if target is None:target=groups[name]=summarize(a,b,mask,background)
            target['outside_kind']={kind:summarize(a,b,mask&kmask,background) for kind,kmask in [('background',background),('named_outside',~background)]}
        flip=a['accepted'][ui]!=cached['B_accepted'];diff=B[ui].double().numpy()-cached['B_logits_mean']
        overlap=dict(rows=len(ui),max_abs_logit_difference=float(np.abs(diff).max()),mean_abs_logit_difference=float(np.abs(diff).mean()),
            max_abs_policy_score_difference=float(np.abs(a['policy_score'][ui]-cached['B_policy_score']).max()),acceptance_flip_count=int(flip.sum()),
            flip_source_indices=ui[flip].tolist(),new_B_accepted=int(a['accepted'][ui].sum()),V_B_accepted=int(cached['B_accepted'].sum()),
            reused_U_logits_and_all_V_statistics_exact=True,
            explanation='W common canonical batch96 vs E cached batch96 positions/composition; V averaged per-index repeated logits. No repeat inference for this comparison.')
        path=output/f'seed{seed}.npz'
        np.savez_compressed(path,source_indices=np.arange(10000),source_ids=corpus['id'],source_file_rows=corpus['file_rows'],app=corpus['app'],date=corpus['date'],
            stratum=codes,B_seen=bseen,U_head_seen=useen,B_logits=B.numpy(),U_logits=U.numpy(),B_accepted=a['accepted'],U_accepted=b['accepted'],
            B_policy_score=a['policy_score'],U_policy_score=b['policy_score'],B_confidence=a['confidence'],U_confidence=b['confidence'],
            B_uniform_OE=a['uniform_oe_loss'],U_uniform_OE=b['uniform_oe_loss'])
        results[key]=dict(seed=seed,operating_point=policy,groups=groups,B_overlap_with_V=overlap,identity=receipt['seeds'][key],
            B_state_unchanged=True,U_head_state_unchanged=True,score_file=rel(path),score_file_sha256=SHA(path),work={k:entry[k] for k in ['new_B_rows','new_B_batches','new_U_rows','new_U_batches','reused_U_rows']})
        compact.append(dict(seed=seed,full_B_accepts=groups['full_pool']['B']['accepted'],full_U_accepts=groups['full_pool']['U']['accepted'],
            unused_rows=groups['U_head_unused']['rows'],unused_B_accepts=groups['U_head_unused']['B']['accepted'],unused_U_accepts=groups['U_head_unused']['U']['accepted'],
            B_overlap_flips=overlap['acceptance_flip_count']))
        print(json.dumps(compact[-1]),flush=True)
        del features,head,B,U
    for path,digest in plan['sources_sha256'].items():assert SHA(ROOT/path)==digest,path
    context=READ(MH/'decision.json')
    observations={key:dict(U_accepts_less_full=value['groups']['full_pool']['U_minus_B_accepts']<0,
        U_accepts_less_head_unused=value['groups']['U_head_unused']['U_minus_B_accepts']<0,
        head_unused_background_delta=value['groups']['U_head_unused']['outside_kind']['background']['U_minus_B_accepts'],
        head_unused_named_delta=value['groups']['U_head_unused']['outside_kind']['named_outside']['U_minus_B_accepts']) for key,value in results.items()}
    all_unused=all(v['U_accepts_less_head_unused'] for v in observations.values())
    interpretation=('All three seeds retain lower total U acceptance on head-unused January TRAIN indices. This does not support final-head sample omission as an overall January acceptance regression; period/environment/composition deserves a controlled comparison before another suppression objective.' if all_unused else
        'Head-unused January TRAIN results vary by seed; final-stage exposure heterogeneity warrants a controlled comparison, without attributing causality or selecting a new loss.')
    limitations=plan['limitations']+['Seeds share the same10000 corpus; seed rows are not independent observations.',
        'Named outside categories include infrastructure traffic; outside-kind aggregate differences are descriptive, not matched period/environment causal effects.']
    prior=dict(M_all_source_guards_pass=context['all_source_guards_pass'],M_all_native_preservation_guards_pass=context['all_native_preservation_guards_pass'],
        M_recovered_G_source_seeds=context['recovered_G_source_seeds'],meaning='M already used all10000 uniform January outside rows and still failed overall source guards; simple pool expansion is not established as a remedy.')
    completed=NOW()
    readout=dict(status='TRAIN_source_exposure_diagnostic_complete',started_utc=started,completed_utc=completed,seconds=time.monotonic()-clock,
        plan_sha256=SHA(HERE/'plan.json'),executor_sha256=SHA(__file__),identity_receipt_sha256=SHA(HERE/'identity_receipt.json'),
        seeds=results,compact_summary=compact,observations=observations,interpretation=interpretation,prior_M_context=prior,
        work=plan['work'],all_source_hashes_unchanged=True,sources_sha256=plan['sources_sha256'],limitations=limitations,
        new_fits=0,new_calibrations=0,new_captures=0,new_A_encoder_forwards=0,development_rows_scored=0,reference_rows_scored=0,
        threshold_sweeps=0,next_objective_chosen=False,policy_adopted=False,final_test_opened=False)
    WRITE(HERE/'readout.json',readout)
    decision=dict(status='TRAIN_diagnostic_complete_no_candidate_or_loss_selected',completed_utc=completed,readout_sha256=SHA(HERE/'readout.json'),
        observations=observations,interpretation=interpretation,prior_M_context=prior,
        justified=['All10000 canonical January TRAIN outside rows are covered once perseed, with fixed exposure and outside-kind strata.',
            'Exact V U scores are reused; full B rescoring quantifies batch/cache numerical changes directly.',
            'Exposure strata identify final-stage use only, not complete model training history.'],
        not_justified=['No development source guard is repaired or retested, and no final test is opened.',
            'Observational strata do not isolate a causal sample-coverage, period, environment, or composition effect.',
            'No new suppression objective, threshold, policy, or model has been chosen or fitted.'],
        new_fits=0,next_objective_chosen=False,policy_adopted=False,final_test_opened=False)
    WRITE(HERE/'decision.json',decision)
    print(json.dumps(dict(readout_sha256=SHA(HERE/'readout.json'),decision_sha256=SHA(HERE/'decision.json'),interpretation=interpretation)),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--prepare-and-register',action='store_true');group.add_argument('--execute',action='store_true');args=parser.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    with torch.inference_mode(),torch.backends.nnpack.flags(enabled=False):
        if args.prepare_and_register:prepare()
        else:execute()

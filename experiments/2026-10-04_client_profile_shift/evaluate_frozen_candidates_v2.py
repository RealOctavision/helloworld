"""AC fixed A/U readout on paired fresh desktop/mobile-emulation development inputs."""
from datetime import datetime,timezone
from pathlib import Path
import argparse,copy,hashlib,importlib.util,json,sys,time
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
SOURCE=HERE.parent/'2026-10-04_independent_environment_development/evaluate_frozen_candidates.py'
spec=importlib.util.spec_from_file_location('AC_immutable_O_evaluation',SOURCE)
O=importlib.util.module_from_spec(spec);spec.loader.exec_module(O)
r,calibration,prior,head=O.r,O.calibration,O.prior,O.head
write,relative,array_sha=O.write,O.relative,O.array_sha
ARMS=['A_original','U']
PAIRS=[('A_original','U')]
RUNTIME=dict(device='cpu',dtype='float32',terminal_head_storage_dtype='float64',threads=1,
    interop_threads=1,deterministic=True,nnpack=False,native_batch=1)


def read_design(digest):
    assert len(digest)==64 and r.sha256(HERE/'design.json')==digest
    d=r.READ(HERE/'design.json')
    assert d['status'].startswith('registered_') and d['stage']=='AC_small_paired_mobile_emulation'
    assert d['fixed_comparison']['primary']==['A_original','U'] and d['fixed_comparison']['secondary']==[]
    assert d['fixed_comparison']['seeds']==[42,43,44]
    a=d['allocation'];assert a['known_sessions']==a['outside_sessions']==12
    assert a['known_services']==['youtube','instagram'] and a['outside_services']==['python','bing']
    assert a['modes']==['fullpage'] and a['profiles']==['desktop','mobile_emulation']
    assert len(d['sessions'])==len({row['id'] for row in d['sessions']})==24
    assert [row['order'] for row in d['sessions']]==list(range(1,25))
    assert all(row['split']=='development' and row['mode']=='fullpage' and not row['model_inference_permitted'] for row in d['sessions'])
    expected={(service,profile):3 for service in a['known_services']+a['outside_services'] for profile in a['profiles']}
    assert {cell:sum((row['service'],row['client_profile'])==cell for row in d['sessions']) for cell in expected}==expected
    assert len({row['pair_id'] for row in d['sessions']})==12
    for pair_id in {row['pair_id'] for row in d['sessions']}:
        pair=[row for row in d['sessions'] if row['pair_id']==pair_id]
        assert len(pair)==2 and {row['client_profile'] for row in pair}=={'desktop','mobile_emulation'}
        assert len({(row['service'],row['repetition']) for row in pair})==1
    # The immutable AC design pins registry files in sources_sha256 directly.
    registry_path=relative(HERE/'novelty_registry.json')
    metadata_path=relative(HERE/'novelty_registry.npz')
    assert registry_path in d['sources_sha256'] and metadata_path in d['sources_sha256']
    d['novelty_registry']=dict(path=registry_path,sha256=d['sources_sha256'][registry_path],
        metadata_path=metadata_path,metadata_sha256=d['sources_sha256'][metadata_path])
    return d


def count(rows,arm):
    value=O.count(rows,arm)
    value['correct_argmax_rejected']=sum(row['y']>=0 and row['models'][arm]['argmax_index']==row['y']
        and row['models'][arm]['prediction_index']<0 for row in rows)
    return value


def paired(rows,before,after,threshold):
    a,b=count(rows,before),count(rows,after)
    result=dict(before=a,after=b,delta={key:b[key]-a[key] for key in a},**prior.paired(rows,before,after))
    changes=[]
    def outcome(row,model):
        if row['y']<0:return 'outside_accept' if model['prediction_index']>=0 else 'outside_reject'
        if model['prediction_index']<0:return 'known_reject'
        return 'correct_accept' if model['prediction_index']==row['y'] else 'wrong_accept'
    for row in rows:
        old,new=row['models'][before],row['models'][after]
        if old['argmax_index']==new['argmax_index'] and old['prediction_index']==new['prediction_index']:continue
        changes.append(dict(id=row['id'],capture_id=row['capture_id'],service=row['service'],mode=row['mode'],client_profile=row['client_profile'],pair_id=row['pair_id'],y=row['y'],
            before=copy.deepcopy(old),after=copy.deepcopy(new),before_outcome=outcome(row,old),after_outcome=outcome(row,new),
            argmax_changed=old['argmax_index']!=new['argmax_index'],policy_changed=old['prediction_index']!=new['prediction_index'],
            before_score_minus_fixed_gate=old['entropy_score']-threshold,after_score_minus_fixed_gate=new['entropy_score']-threshold))
    result.update(changes=changes,policy_changes=sum(v['policy_changed'] for v in changes),argmax_changes=sum(v['argmax_changed'] for v in changes),
        score_differences_descriptive_not_causal=True)
    return result



def profile_pairs(rows,design):
    """Profile contrasts use only complete registered pairs; all missing pairs remain visible."""
    def outcome(row,arm):
        prediction=row['models'][arm]['prediction_index']
        if not row['known']:return 'outside_accept' if prediction>=0 else 'outside_reject'
        if prediction<0:return 'known_reject'
        return 'correct_accept' if prediction==row['y'] else 'wrong_accept'
    planned=design['sessions'];pairs=[]
    for pair_id in dict.fromkeys(row['pair_id'] for row in planned):
        registered=[row for row in planned if row['pair_id']==pair_id]
        selected={row['client_profile']:row for row in rows if row['pair_id']==pair_id}
        complete=set(selected)=={'desktop','mobile_emulation'}
        entry=dict(pair_id=pair_id,service=registered[0]['service'],known=registered[0]['known'],
            repetition=registered[0]['repetition'],registered_sessions=2,admitted_sessions=len(selected),complete=complete,
            missing_profiles=[profile for profile in ['desktop','mobile_emulation'] if profile not in selected],
            capture_ids={row['client_profile']:row['id'] for row in registered})
        if complete:
            entry['models']={}
            for arm in ARMS:
                desktop=count([selected['desktop']],arm);mobile=count([selected['mobile_emulation']],arm)
                entry['models'][arm]=dict(desktop=desktop,mobile_emulation=mobile,
                    outcome_transition=outcome(selected['desktop'],arm)+' -> '+outcome(selected['mobile_emulation'],arm),
                    argmax_changed=selected['desktop']['models'][arm]['argmax_index']!=selected['mobile_emulation']['models'][arm]['argmax_index'],
                    policy_changed=selected['desktop']['models'][arm]['prediction_index']!=selected['mobile_emulation']['models'][arm]['prediction_index'],
                    mobile_minus_desktop={key:mobile[key]-desktop[key] for key in desktop})
            entry['U_minus_A']={profile:{key:count([selected[profile]],'U')[key]-count([selected[profile]],'A_original')[key]
                for key in count([selected[profile]],'A_original')} for profile in ['desktop','mobile_emulation']}
            entry['U_minus_A_mobile_minus_desktop']={key:entry['U_minus_A']['mobile_emulation'][key]-entry['U_minus_A']['desktop'][key]
                for key in entry['U_minus_A']['desktop']}
        pairs.append(entry)
    groups={}
    for name,selected in [('all',pairs),('known',[p for p in pairs if p['known']]),('outside',[p for p in pairs if not p['known']])]+[
            ('service='+service,[p for p in pairs if p['service']==service]) for service in design['allocation']['known_services']+design['allocation']['outside_services']]:
        complete=[p for p in selected if p['complete']]
        keys=list(count([],'A_original'))
        groups[name]=dict(registered_pairs=len(selected),complete_pairs=len(complete),incomplete_pairs=len(selected)-len(complete),
            missing_pair_ids=[p['pair_id'] for p in selected if not p['complete']],
            transitions={arm:dict(outcomes={value:sum(p['models'][arm]['outcome_transition']==value for p in complete)
                for value in sorted({p['models'][arm]['outcome_transition'] for p in complete})},
                argmax_changes=sum(p['models'][arm]['argmax_changed'] for p in complete),
                policy_changes=sum(p['models'][arm]['policy_changed'] for p in complete)) for arm in ARMS},
            mobile_minus_desktop={arm:{key:sum(p['models'][arm]['mobile_minus_desktop'][key] for p in complete) for key in keys} for arm in ARMS},
            U_minus_A_mobile_minus_desktop={key:sum(p['U_minus_A_mobile_minus_desktop'][key] for p in complete) for key in keys})
    return dict(registered_pairs=len(pairs),complete_pairs=sum(p['complete'] for p in pairs),pairs=pairs,groups=groups,
        pairing_basis='Same registered service/repetition; two fresh separate homepage visits under a composite CDP profile change.',
        causal_or_physical_mobile_claim=False,failed_pairs_retained=True)


def summarize(rows,design,threshold):
    services=design['allocation']['known_services']+design['allocation']['outside_services']
    selectors={'all':lambda row:True,'known':lambda row:row['known'],'outside':lambda row:not row['known']}
    for field,values in [('service',services),('client_profile',design['allocation']['profiles'])]:
        for value in values:selectors[field+'='+value]=lambda row,f=field,v=value:row[f]==v
    for service in services:
        for profile in design['allocation']['profiles']:
            selectors[service+'/'+profile]=lambda row,s=service,p=profile:row['service']==s and row['client_profile']==p
    result=dict(summaries={},paired={},denominators={})
    for name,select in selectors.items():
        selected=[row for row in rows if select(row)];registered=[row for row in design['sessions'] if select(row)]
        ids={row['capture_id'] for row in selected}
        result['denominators'][name]=dict(registered_sessions=len(registered),admitted_sessions=len(selected),
            missing_sessions=len(registered)-len(selected),missing_capture_ids=[row['id'] for row in registered if row['id'] not in ids])
        result['summaries'][name]={arm:count(selected,arm) for arm in ARMS}
        result['paired'][name]={before+'_to_'+after:paired(selected,before,after,threshold) for before,after in PAIRS}
    result['client_profile_pairs']=profile_pairs(rows,design)
    return result


def prepare_plan(design_sha):
    design=read_design(design_sha)
    paths=dict(design=relative(HERE/'design.json'),evaluator=relative(Path(__file__)),preparer=relative(HERE/'prepare_cloud_development.py'),
        input_manifest=relative(HERE/'admitted_data/input_manifest.json'),inputs=relative(HERE/'admitted_data/inputs.npz'),
        admission=relative(HERE/'admission.json'),protocol='experiments/2026-10-03_input_contract/frozen_protocol.json',
        U_readout='experiments/2026-10-04_matched_instagram_support/readout.json',
        U_decision='experiments/2026-10-04_matched_instagram_support/decision.json',
        novelty_registry=design['novelty_registry']['path'],novelty_metadata=design['novelty_registry']['metadata_path'])
    protocol=r.READ(ROOT/paths['protocol']);sources=dict(design['sources_sha256']);pending=[]
    def add(path):
        if not (ROOT/path).is_file():pending.append(path);return
        digest=r.sha256(ROOT/path);assert path not in sources or sources[path]==digest,path;sources[path]=digest
    for path in list(sources)+list(paths.values()):add(path)
    configs={}
    for seed in [42,43,44]:
        key=str(seed);c=design['fixed_comparison']['candidates'][key]
        configs[key]=dict(A_original=dict(path=protocol['seeds'][key]['models']['original']['config_source'],field=None))
        for value in configs[key].values():add(value['path'])
        add(c['A_original']['checkpoint_path'])
        for field in ['terminal_head_path','result_path','feature_receipt_path']:add(c['U'][field])
    n,ids,cohort_status=None,None,'pending_admission'
    if (ROOT/paths['input_manifest']).is_file():
        m=r.READ(ROOT/paths['input_manifest'])
        assert m['status']=='cloud_development_admission_frozen' and m['admission_frozen_before_model_scores']
        assert m['design_sha256']==design_sha and m['registered_sessions']==24
        n,ids,cohort_status=m['input_count'],[row['id'] for row in m['rows']],m['cohort_status']
        assert n>0,'No admitted inputs: preserve admission outcome without scoring'
        for path,digest in m['source_sha256'].items():
            add(path);assert sources[path]==digest
    for module in list(sys.modules.values()):
        filename=getattr(module,'__file__',None)
        if filename:
            path=Path(filename).resolve()
            if path.is_file() and path.suffix=='.py' and path.is_relative_to(ROOT) and '.venv' not in path.parts:add(relative(path))
    plan=dict(status='draft_pending_admission' if pending else 'draft_ready_for_evaluation_registration',
        created_utc=datetime.now(timezone.utc).isoformat(),design_sha256=design_sha,stage=design['stage'],
        seeds=[42,43,44],arms=ARMS,primary_pair=['A_original','U'],secondary_pairs=[list(p) for p in PAIRS[1:]],
        paths=paths,model_configs=configs,candidates=design['fixed_comparison']['candidates'],
        input_count=n,input_ids=ids,cohort_status=cohort_status,output_dir='runs/evaluation',
        sources_sha256=dict(sorted(sources.items())),pending_paths=sorted(set(pending)),runtime=RUNTIME,
        inference_performed_before_registration=False,planned_candidate_seed_readouts=6,
        planned_model_rows=None if n is None else n*6,new_fits=0,new_calibrations=0,new_captures=0,
        policy_adopted=False,final_test_opened=False,model_quality_pass_not_preregistered=True,
        registration_requirements=['Freeze input admission and exclusions, then refresh this plan with exact artifacts.',
            'Root copies this draft to evaluation_plan.json with registered_before_model_readout and registered_utc before model loads.',
            'One batch1 FP32 run of each fixed arm/seed on every identical admitted row; no fit/calibration/model selection.',
            'A shortfall remains a partial diagnostic; do not replace failed captures or extrapolate absent cells.'])
    write(HERE/'evaluation_plan.draft.json',plan)
    print(json.dumps(dict(status=plan['status'],input_count=n,pending_paths=plan['pending_paths'],
        evaluator_sha256=r.sha256(Path(__file__)),draft_sha256=r.sha256(HERE/'evaluation_plan.draft.json'))))


def main(design_sha):
    started=time.perf_counter();plan_path=HERE/'evaluation_plan.json';plan=r.READ(plan_path)
    assert plan['status']=='registered_before_model_readout' and not plan['pending_paths']
    assert plan['runtime']==RUNTIME and plan['seeds']==[42,43,44] and plan['arms']==ARMS
    assert plan['primary_pair']==['A_original','U'] and plan['secondary_pairs']==[list(p) for p in PAIRS[1:]]
    assert not plan['inference_performed_before_registration'] and plan['planned_candidate_seed_readouts']==6
    sources=plan['sources_sha256']
    for path,digest in sources.items():assert r.sha256(ROOT/path)==digest,path
    paths={key:ROOT/value for key,value in plan['paths'].items()}
    assert all(relative(path) in sources for path in paths.values()) and paths['evaluator'].resolve()==Path(__file__).resolve()
    assert design_sha==plan['design_sha256'];design=read_design(design_sha)
    protocol,manifest,admission,u_decision=[r.READ(paths[key]) for key in ['protocol','input_manifest','admission','U_decision']]
    assert manifest==admission and manifest['status']=='cloud_development_admission_frozen'
    assert manifest['design_sha256']==design_sha and manifest['admission_frozen_before_model_scores']
    assert manifest['registered_sessions']==24 and not manifest['model_inference_performed'] and manifest['new_model_forwards']==0
    assert datetime.fromisoformat(design['registered_utc'])<=datetime.fromisoformat(manifest['completed_utc'])<=datetime.fromisoformat(plan['registered_utc'])<=datetime.now(timezone.utc)
    assert not u_decision['diagnostic_success'] and not u_decision['policy_adopted']
    assert design['fixed_comparison']['candidates']==plan['candidates']
    for path,digest in manifest['source_sha256'].items():assert sources[path]==digest and r.sha256(ROOT/path)==digest,path
    classes=protocol['class_order'];r.runner.legacy.CLASSES=classes;head.expanded.teacher_lab.legacy.CLASSES=classes
    assert len(classes)==20 and manifest['class_order']==classes and r.sha256(paths['inputs'])==manifest['inputs_sha256']
    data=calibration.load_npz(paths['inputs']);raw,labels,rows=data['X'],data['y'],manifest['rows'];n=len(rows)
    assert 0<n<=24 and n==manifest['input_count']==plan['input_count']
    assert raw.dtype==np.int32 and raw.shape==(n,3,30) and labels.dtype==np.int64
    assert np.array_equal(labels,[row['y'] for row in rows]) and array_sha(raw)==manifest['raw500_array_sha256']
    assert [row['id'] for row in rows]==plan['input_ids'] and len({row['id'] for row in rows})==len({row['capture_id'] for row in rows})==n
    assert [row['order'] for row in rows]==sorted(row['order'] for row in rows)
    cases={row['id']:row for row in design['sessions']}
    for i,row in enumerate(rows):
        case=cases[row['capture_id']]
        assert row['split']=='development' and row['capture_id'].startswith('AC_development_') and row['role']=='main_document'
        assert all(row[key]==case[key] for key in ['service','known','mode','client_profile','pair_id','pair_order','within_pair_order','repetition','order'])
        assert row['y']==case['expected_class_index']==(classes.index(row['service']) if row['known'] else -1)
        assert not row['model_scored'] and r.sha256(ROOT/row['source_npy'])==row['input_sha256']
        assert np.array_equal(raw[i],np.load(ROOT/row['source_npy'],allow_pickle=False))
    assert manifest['full_cohort_complete']==(n==24 and all(v['registered']==v['admitted'] for v in manifest['cells'].values()))
    assert manifest['cohort_status']==plan['cohort_status']
    assert manifest['novelty']['within_batch_first_admissible_by_registered_order'] and manifest['novelty']['conservative_exact_equality_exclusion']
    assert not manifest['novelty']['reserved_inputs_opened'] and not manifest['novelty']['reserved_labels_opened']
    assert all(row['novelty_passed'] for row in rows)
    clipped=r.runner.clip(raw) # Already first500ms from raw packet timestamps; no second crop.
    assert clipped.dtype==np.float32 and clipped.shape==raw.shape
    raw_hashes=[array_sha(row) for row in raw]
    normalized_hashes=[hashlib.sha256(np.ascontiguousarray(row,dtype='<f4').tobytes()).hexdigest() for row in clipped]
    assert len(set(raw_hashes))==len(set(normalized_hashes))==n
    assert hashlib.sha256(np.ascontiguousarray(clipped,dtype='<f4').tobytes()).hexdigest()==manifest['normalized_array_sha256']
    assert all(raw_hashes[i]==row['raw500_tensor_sha256'] and normalized_hashes[i]==row['normalized_input_sha256'] for i,row in enumerate(rows))
    registry=r.READ(paths['novelty_registry']);registered=design['novelty_registry']
    assert registry['status']=='frozen_before_AC_admission_and_model_readout'
    assert not registry['reserved_inputs_opened'] and not registry['reserved_labels_opened'] and registry['new_model_forwards']==0
    assert r.sha256(paths['novelty_registry'])==registered['sha256']==manifest['novelty_registry_sha256']
    assert relative(paths['novelty_registry'])==manifest['novelty_registry_path']
    assert r.sha256(paths['novelty_metadata'])==registered['metadata_sha256']==registry['registry_data_sha256']==manifest['novelty_registry_data_sha256']
    assert relative(paths['novelty_metadata'])==registry['registry_data_path']
    assert datetime.fromisoformat(registry['frozen_utc'])<=datetime.fromisoformat(manifest['completed_utc'])
    with np.load(paths['novelty_metadata'],allow_pickle=False) as known:
        assert not np.isin(np.asarray(raw_hashes,dtype='S64'),known['raw500']).any()
        assert not np.isin(np.asarray(normalized_hashes,dtype='S64'),known['normalized']).any()
        assert not np.isin(np.asarray([row['capture_id'] for row in rows]),known['capture_ids']).any()
        pcaps=np.asarray([row['original_pcap_sha256'] for row in rows],dtype='S64')
        assert len(np.unique(pcaps))==n and not np.isin(pcaps,known['pcap_sha256']).any()
    novelty_proof=dict(registry_path=relative(paths['novelty_registry']),registry_sha256=registered['sha256'],
        registry_metadata_sha256=registered['metadata_sha256'],all_admitted_raw500_disjoint=True,
        all_admitted_normalized_disjoint=True,all_capture_ids_and_original_pcaps_disjoint=True,
        within_batch_raw500_normalized_session_pcap_unique=True,metadata_only_no_reserved_inputs_or_labels=True)
    x=torch.from_numpy(clipped);output=HERE/plan['output_dir'];output.parent.mkdir(parents=True,exist_ok=True);output.mkdir(exist_ok=False)
    frozen=dict(frozen_utc=datetime.now(timezone.utc).isoformat(),evaluation_plan_sha256=r.sha256(plan_path),design_sha256=design_sha,
        admission_sha256=r.sha256(paths['admission']),inputs_sha256=manifest['inputs_sha256'],input_ids=plan['input_ids'],
        candidates=plan['candidates'],runtime=RUNTIME,before_model_load=True)
    write(output/'frozen_evaluation_identity.json',frozen);frozen_sha=r.sha256(output/'frozen_evaluation_identity.json')
    results={};inference=[]
    for seed in [42,43,44]:
        key=str(seed);candidates=plan['candidates'][key];policy=candidates['operating_point']
        assert policy==protocol['seeds'][key]['calibration'] and policy['accept_operator']=='>='
        a=candidates['A_original'];u=candidates['U']
        assert a['checkpoint_sha256']==protocol['seeds'][key]['models']['original']['checkpoint_sha256']
        assert u['base_checkpoint']==a and r.sha256(ROOT/a['checkpoint_path'])==a['checkpoint_sha256']
        initial=torch.load(ROOT/a['checkpoint_path'],map_location='cpu',weights_only=True)
        receipt=r.READ(ROOT/u['feature_receipt_path']);fit=r.READ(ROOT/u['result_path'])
        assert receipt['A_checkpoint_sha256']==a['checkpoint_sha256'] and receipt['extractor_state_unchanged']
        assert head.state_digest(initial)==receipt['extractor_state_sha256']
        assert fit['finite_state'] and fit['failure'] is None and fit['model_selection']=='Sole terminal LBFGS iterate'
        assert fit['terminal_head_sha256']==u['terminal_head_sha256']==r.sha256(ROOT/u['terminal_head_path'])
        scored=[dict(copy.deepcopy(row),models={}) for row in rows];proofs={}
        for arm in ARMS:
            candidate=candidates[arm];rounding=None
            if arm=='U':
                config=copy.deepcopy(candidate['config']);configuration=dict(source='registered_design_U_config',config=config)
                terminal=torch.load(ROOT/candidate['terminal_head_path'],map_location='cpu',weights_only=True)
                assert set(terminal)=={'weight','bias'};state={k:v.clone() for k,v in initial.items()};rounding={}
                for short,shape in [('weight',(20,448)),('bias',(20,))]:
                    value=terminal[short];assert value.dtype==torch.float64 and tuple(value.shape)==shape and torch.isfinite(value).all()
                    rounded=value.float();error=rounded.double()-value
                    rounding[short]=dict(max_abs_error=float(error.abs().max()),l2_error=float(error.norm()),changed_elements=int(torch.count_nonzero(error)))
                    state['backbone.classifier.'+short]=rounded
                assert all(torch.equal(value,initial[name]) for name,value in state.items() if name not in head.HEAD)
            else:
                configuration=plan['model_configs'][key][arm];config=r.READ(ROOT/configuration['path'])
                if configuration['field']:config=config[configuration['field']]
                assert r.sha256(ROOT/candidate['checkpoint_path'])==candidate['checkpoint_sha256']
                assert arm=='A_original';state=initial
            assert config['seed']==seed and config['drop'] is None
            model=head.expanded.teacher_lab.make_model(config);model.load_state_dict(state,strict=True);model.eval().requires_grad_(False)
            assert not any(m.training for m in model.modules()) and all(p.dtype==torch.float32 for p in model.parameters())
            before=head.state_digest(model.state_dict());logits=torch.cat([model(x[i:i+1]) for i in range(n)])
            assert logits.shape==(n,20) and logits.dtype==torch.float32 and torch.isfinite(logits).all()
            assert head.state_digest(model.state_dict())==before
            calibration.score_rows(scored,arm,logits,policy['temperature'],policy['accept_threshold'],classes)
            path=output/f'seed{seed}_{arm}_logits.npz'
            np.savez_compressed(path,id=np.asarray(plan['input_ids']),y=labels,logits=logits.numpy(),
                source_inputs_sha256=np.asarray(manifest['inputs_sha256']),raw500_array_sha256=np.asarray(manifest['raw500_array_sha256']))
            inference.append(dict(seed=seed,arm=arm,n=n,batch=1,batches=n,path=relative(path),sha256=r.sha256(path),
                source_inputs_sha256=manifest['inputs_sha256'],raw500_array_sha256=manifest['raw500_array_sha256']))
            proofs[arm]=dict(candidate=candidate,configuration=configuration,state_sha256=before,weights_and_buffers_unchanged=True,
                head_rounding_float64_to_float32=rounding,nonclassifier_exact_A=arm in ['A_original','U'])
            del model,state
        results[key]=dict(rows=scored,operating_point=policy,model_identity=proofs,**summarize(scored,design,policy['accept_threshold']))
        print(json.dumps(dict(seed=seed,cohort_status=manifest['cohort_status'],counts=results[key]['summaries']['all'])),flush=True)
    assert len(inference)==6 and sum(v['n'] for v in inference)==6*n
    assert r.sha256(output/'frozen_evaluation_identity.json')==frozen_sha
    for path,digest in sources.items():assert r.sha256(ROOT/path)==digest,path
    old_U=r.READ(paths['U_readout'])
    prior_context={seed:{cohort:copy.deepcopy(run['cohorts'][cohort]['summaries']['all']['U'])
        for cohort in ['202505','QUIC22_Week47','O_cloud','R_known']} for seed,run in old_U['seeds'].items()}
    result=dict(status='client_profile_shift_readout_complete',completed_utc=datetime.now(timezone.utc).isoformat(),
        cohort_status=manifest['cohort_status'],full_cohort_complete=manifest['full_cohort_complete'],registered_sessions=24,
        admitted_sessions=n,cells=manifest['cells'],pair_coverage=manifest['pair_coverage'],missing_or_failed_sessions=manifest['missing_or_failed_sessions'],
        admission_novelty=manifest['novelty'],registered_known_sessions=12,registered_outside_sessions=12,
        admitted_known_sessions=int((labels>=0).sum()),admitted_outside_sessions=int((labels<0).sum()),
        admission_sha256=r.sha256(paths['admission']),input_manifest_sha256=r.sha256(paths['input_manifest']),
        class_order=classes,arms=ARMS,primary_pair=['A_original','U'],secondary_pairs=[list(p) for p in PAIRS[1:]],
        seeds=results,inference=inference,new_candidate_seed_readouts=6,new_model_forward_batches=6*n,scored_rows_total=6*n,
        unique_development_sessions=n,repeated_seed_predictions_not_independent_sessions=True,novelty_proof=novelty_proof,
        new_fits=0,new_calibrations=0,new_capture_sessions=0,preflight_rows_scored=0,final_test_opened=False,
        policy_adopted=False,best_candidate_selected=False,prior_U_guard_failure_preserved=True,
        prior_failure_context=dict(U_decision_sha256=r.sha256(paths['U_decision']),U_global_guards=u_decision['global_guards_passed']),
        prior_U_saved_counts=prior_context,prior_context_scope='Existing source/O/R saved counts only; no old-model forward or cross-cohort session pairing.',
        evaluation_plan_sha256=r.sha256(plan_path),frozen_evaluation_identity_sha256=frozen_sha,
        sources_sha256=sources,sources_unchanged_at_end=True,weights_and_buffers_unchanged=True,
        limitations=design['limitations'],total_seconds=time.perf_counter()-started)
    write(HERE/'readout.json',result)
    write(HERE/'decision.json',dict(status='descriptive_client_profile_shift_complete',cohort_status=manifest['cohort_status'],
        registered_sessions=24,admitted_sessions=n,full_cohort_complete=manifest['full_cohort_complete'],
        model_quality_pass_not_preregistered=True,candidate_selected=False,policy_adopted=False,final_test_opened=False,
        prior_U_guard_failure_preserved=True,readout_sha256=r.sha256(HERE/'readout.json')))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--design-sha',required=True)
    action=parser.add_mutually_exclusive_group(required=True);action.add_argument('--prepare-plan',action='store_true');action.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    if args.prepare_plan:prepare_plan(args.design_sha)
    else:
        torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
        with torch.inference_mode(),torch.backends.nnpack.flags(enabled=False):main(args.design_sha)

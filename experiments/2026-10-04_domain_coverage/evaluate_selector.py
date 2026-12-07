"""AE: replay frozen AD feature/expert caches; forward only prospective DEV once."""
from datetime import datetime, timezone
from pathlib import Path
import argparse, copy, hashlib, importlib.util, json, time
import numpy as np
import torch
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
AD_DIR=HERE.parent/'2026-10-04_domain_selector'
spec=importlib.util.spec_from_file_location('AE_immutable_AD_evaluator',AD_DIR/'evaluate_selector_v2.py')
AD=importlib.util.module_from_spec(spec);spec.loader.exec_module(AD)
r,calibration,head=AD.r,AD.calibration,AD.head
write,relative=AD.write,AD.relative
SEEDS=AD.SEEDS;REFS=AD.REFS;EXPECTED=AD.EXPECTED
NEW='AE_prospective';ARMS=['B','U','AD','AE'];RUNTIME=AD.RUNTIME


def array_sha(value,dtype):
    return hashlib.sha256(np.ascontiguousarray(value,dtype=dtype).tobytes()).hexdigest()


def prepare_plan():
    design_path=HERE/('design.json' if (HERE/'design.json').exists() else 'design.draft.json')
    design=r.READ(design_path);ad_plan=r.READ(AD_DIR/'evaluation_plan_v2.json');old=r.READ(AD_DIR/'readout.json')
    paths=dict(design=relative(design_path),evaluator=relative(Path(__file__)),
        AD_evaluator=relative(AD_DIR/'evaluate_selector_v2.py'),AD_plan=relative(AD_DIR/'evaluation_plan_v2.json'),
        AD_readout=relative(AD_DIR/'readout.json'),AD_readiness=relative(AD_DIR/'readiness.json'),
        protocol=ad_plan['paths']['protocol'],fitter=relative(HERE/'fit_gate.py'),fit_plan=relative(HERE/'training_plan.json'),
        fit_summary=relative(HERE/'runs/summary.json'),admission=relative(HERE/'development/admission.json'),
        manifest=relative(HERE/'development/admitted_data/input_manifest.json'),inputs=relative(HERE/'development/admitted_data/inputs.npz'))
    sources=copy.deepcopy(ad_plan['sources_sha256']);sources.update(design['sources_sha256'])
    pending=[]
    def pin(path):
        path=Path(path);path=path if path.is_absolute() else ROOT/path
        if path.exists():sources[relative(path)]=r.sha256(path)
        else:pending.append(relative(path))
    for path in paths.values():pin(path)
    cohorts=copy.deepcopy(ad_plan['cohorts']);per_seed={}
    for seed in SEEDS:
        key=str(seed);per_seed[key]=dict(gate=relative(HERE/f'runs/seed{seed}/gate.pt'),result=relative(HERE/f'runs/seed{seed}/result.json'))
        for path in per_seed[key].values():pin(path)
    for name,entry in cohorts.items():
        entry['A_cache_records']={str(seed):next(v for v in old['inference'] if v['seed']==seed and v['cohort']==name and v['arm']=='A_features') for seed in SEEDS}
        for record in entry['A_cache_records'].values():
            assert r.sha256(ROOT/record['path'])==record['sha256'];pin(record['path'])
    if (ROOT/paths['admission']).exists():
        admission=r.READ(ROOT/paths['admission'])
        paths['capture_plan']=admission['plan_path'];pin(paths['capture_plan'])
        paths['capture_manifest']=admission['capture_manifest_path'];pin(paths['capture_manifest'])
        for key,value in admission['source_sha256'].items():
            if key in sources:assert sources[key]==value,key
            sources[key]=value
        rows=admission['rows'];n=admission['input_count']
        assert len(rows)==n and admission['inputs_path']==paths['inputs']
        cohorts[NEW]=dict(input_path=paths['inputs'],input_sha256=admission['inputs_sha256'],indices=list(range(n)),
            ids=[row['id'] for row in rows],labels=[row['y'] for row in rows],n=n,batch=1,input_transform='already_raw500',
            raw500_array_sha256=admission['raw500_array_sha256'],normalized_array_sha256=admission['normalized_array_sha256'])
    if (ROOT/paths['fit_plan']).exists():
        for key,value in r.READ(ROOT/paths['fit_plan'])['sources_sha256'].items():
            if key in sources:assert sources[key]==value,key
            sources[key]=value
    n=cohorts.get(NEW,{}).get('n')
    plan=dict(status='draft_pending_artifacts' if pending else 'draft_ready_for_evaluation_registration',
        stage=design['stage'],created_utc=datetime.now(timezone.utc).isoformat(),seeds=SEEDS,paths=paths,per_seed=per_seed,
        cohorts=cohorts,runtime=RUNTIME,sources_sha256=sources,pending_paths=sorted(set(pending)),
        design_basis_sha256=r.sha256(design_path),output_dir='runs/evaluation',
        reused_old_feature_rows=3720,old_encoder_forward_rows=0,
        planned_new_A_feature_rows=None if n is None else 3*n,planned_new_B_rows=None if n is None else 3*n,
        planned_new_A_feature_batches=None if n is None else 3*n,planned_new_B_batches=None if n is None else 3*n,
        planned_total_rows=None if n is None else 3720+3*n,planned_new_U_encoder_rows=0,
        inference_performed_before_registration=False,new_fits=0,new_calibrations=0,new_capture_sessions=0,
        cost_measurement_performed=False,final_test_opened=False,policy_adopted=False,
        interpretation='Existing nine cohorts are adaptive observed diagnostics; prospective sessions start only after all three TRAIN gates freeze. Partial admission never counts as full-cohort completion.')
    assert not (HERE/plan['output_dir']).exists()
    write(HERE/'evaluation_plan.draft.json',plan)
    print(json.dumps(dict(status=plan['status'],pending=plan['pending_paths'],evaluator_sha256=r.sha256(Path(__file__)),draft_sha256=r.sha256(HERE/'evaluation_plan.draft.json'))))


def verify_plan(plan):
    assert plan['status']=='registered_before_model_readout' and not plan['pending_paths']
    assert plan['seeds']==SEEDS and plan['runtime']==RUNTIME
    assert not plan['inference_performed_before_registration'] and plan['old_encoder_forward_rows']==0
    assert not plan['cost_measurement_performed'] and not plan['final_test_opened']
    for path,digest in plan['sources_sha256'].items():assert r.sha256(ROOT/path)==digest,path
    assert (ROOT/plan['paths']['evaluator']).resolve()==Path(__file__).resolve()
    design=r.READ(ROOT/plan['paths']['design'])
    assert design['status'].startswith('registered_') and design['stage']==plan['stage']
    assert r.sha256(ROOT/plan['paths']['design'])==plan['design_basis_sha256']
    assert design['gate']['gate_cut']==.5 and design['scope']['seeds']==SEEDS
    old_plan=r.READ(ROOT/plan['paths']['AD_plan']);old_design=r.READ(ROOT/old_plan['paths']['design'])
    for seed in SEEDS:
        key=str(seed);fixed=design['frozen_experts_and_operating_points'][key];prior=old_design['training_data']['per_seed'][key]
        for field in ['checkpoint_path','checkpoint_sha256']:assert fixed['A_encoder'][field]==prior['original_A_checkpoint'][field]
        for field in ['checkpoint_path','checkpoint_sha256']:assert fixed['B'][field]==prior['fixed_experts']['B'][field]
        for field in ['terminal_head_path','terminal_head_sha256']:assert fixed['U'][field]==prior['fixed_experts']['U'][field]
        assert fixed['AD_gate_reference']['path']==old_plan['per_seed'][key]['gate']
        assert fixed['AD_gate_reference']['sha256']==r.sha256(ROOT/old_plan['per_seed'][key]['gate'])
        assert fixed['operating_point']==prior['fixed_operating_point']
    summary=r.READ(ROOT/plan['paths']['fit_summary'])
    assert summary['status']=='all_three_TRAIN_gates_terminal' and set(summary['seeds'])=={'42','43','44'}
    assert summary['new_gate_fits']==3 and summary['development_forward_rows']==0
    assert datetime.fromisoformat(summary['completed_utc'])<=datetime.fromisoformat(plan['registered_utc'])
    for seed in SEEDS:
        key=str(seed);result=r.READ(ROOT/plan['per_seed'][key]['result'])
        assert result['status']=='terminal_gate_recorded' and result['finite_state']
        assert result['gate_sha256']==r.sha256(ROOT/plan['per_seed'][key]['gate'])
        assert summary['seeds'][key]['gate_sha256']==result['gate_sha256']
        assert result['identity']['plan_sha256']==r.sha256(ROOT/plan['paths']['fit_plan'])
        assert result['identity']['fitter_sha256']==r.sha256(ROOT/plan['paths']['fitter'])
        assert result['identity']['design_sha256']==plan['design_basis_sha256']
    check_prospective_freeze(plan,summary)
    return design


def check_prospective_freeze(plan,summary):
    """Concrete collector receipt fields are checked before any model load."""
    capture=r.READ(ROOT/plan['paths']['capture_plan'])
    assert capture['split']=='development'
    proof=capture['gate_freeze']
    assert proof['summary_sha256']==r.sha256(ROOT/plan['paths']['fit_summary'])
    assert proof['training_plan_sha256']==r.sha256(ROOT/plan['paths']['fit_plan'])
    assert datetime.fromisoformat(capture['registered_utc'])>=datetime.fromisoformat(summary['completed_utc'])
    for seed in SEEDS:
        key=str(seed);record=proof['seeds'][key]
        assert record['gate_sha256']==r.sha256(ROOT/plan['per_seed'][key]['gate'])
        assert record['result_sha256']==r.sha256(ROOT/plan['per_seed'][key]['result'])
        result=r.READ(ROOT/plan['per_seed'][key]['result'])
        assert record['completed_utc']==result['completed_utc']
        assert datetime.fromisoformat(capture['registered_utc'])>=datetime.fromisoformat(record['completed_utc'])


def load_old_caches(plan):
    old=r.READ(ROOT/plan['paths']['AD_readout']);ad_plan=r.READ(ROOT/plan['paths']['AD_plan'])
    assert old['status']=='domain_selector_development_readout_complete'
    assert old['evaluation_plan_sha256']==r.sha256(ROOT/plan['paths']['AD_plan'])
    result={}
    for name,n in EXPECTED.items():
        entry=plan['cohorts'][name]
        for field in ['input_path','input_sha256','indices','ids','labels','n','raw500_array_sha256','normalized_array_sha256','batch','input_transform']:
            assert entry[field]==ad_plan['cohorts'][name][field],(name,field)
        assert r.sha256(ROOT/entry['input_path'])==entry['input_sha256']
        inputs=calibration.load_npz(ROOT/entry['input_path']);raw=inputs['X'][entry['indices']]
        raw=r.cropped(raw,500) if name in REFS else raw
        normalized=r.runner.clip(raw)
        assert raw.dtype==np.int32 and raw.shape==(n,3,30) and array_sha(raw,'<i4')==entry['raw500_array_sha256']
        assert normalized.dtype==np.float32 and array_sha(normalized,'<f4')==entry['normalized_array_sha256']
        assert np.array_equal(inputs['y'][entry['indices']],entry['labels'])
        by_seed={}
        for seed in SEEDS:
            key=str(seed);sd=old['seeds'][key];rows=sd['cohorts'][name]['rows'];record=entry['A_cache_records'][key]
            assert record in old['inference'] and record['arm']=='A_features' and record['n']==n
            assert record['batch']==entry['batch'] and r.sha256(ROOT/record['path'])==record['sha256']
            cache=calibration.load_npz(ROOT/record['path'])
            assert [row['id'] for row in rows]==entry['ids'] and [row['y'] for row in rows]==entry['labels']
            assert np.array_equal(cache['id'],entry['ids']) and np.array_equal(cache['y'],entry['labels'])
            assert str(cache['source_inputs_sha256'])==entry['input_sha256']
            assert str(cache['raw500_array_sha256'])==entry['raw500_array_sha256']
            assert str(cache['normalized_array_sha256'])==entry['normalized_array_sha256']
            assert str(cache['A_state_sha256'])==sd['model_identity']['A']
            assert str(cache['gate_sha256'])==sd['gate_sha256']
            features=cache['features'];assert features.dtype==np.float32 and features.shape==(n,448) and np.isfinite(features).all()
            assert np.array_equal(cache['route_U'],[row['route']=='U' for row in rows])
            assert np.array_equal(cache['gate_logit'],[row['gate_logit'] for row in rows])
            assert all(row['models']['AD']==row['models'][row['route']] for row in rows)
            by_seed[key]=dict(rows=copy.deepcopy(rows),features=features,gate_logit=cache['gate_logit'],route_U=cache['route_U'])
        result[name]=by_seed
    assert sum(len(v['42']['rows']) for v in result.values())==1240
    return result


def load_new_inputs(plan):
    admission=r.READ(ROOT/plan['paths']['admission']);manifest=r.READ(ROOT/plan['paths']['manifest']);entry=plan['cohorts'][NEW]
    assert admission==manifest and admission['status']=='cloud_development_admission_frozen'
    assert admission['admission_frozen_before_model_scores'] and not admission['model_inference_performed']
    assert admission['registered_sessions']==24 and admission['registered_known_sessions']==admission['registered_outside_sessions']==12
    assert admission['inputs_sha256']==entry['input_sha256']==r.sha256(ROOT/entry['input_path'])
    assert admission['plan_sha256']==r.sha256(ROOT/plan['paths']['capture_plan'])
    assert admission['capture_manifest_sha256']==r.sha256(ROOT/plan['paths']['capture_manifest'])
    rows=admission['rows'];assert [row['id'] for row in rows]==entry['ids'] and [row['y'] for row in rows]==entry['labels']
    design=r.READ(ROOT/plan['paths']['design']);registered=design['allocation']['development']['sessions']
    assert admission['class_order']==r.READ(ROOT/plan['paths']['protocol'])['class_order']
    orders={row['id']:i for i,row in enumerate(registered)}
    assert all(row['capture_id'] in orders and row['split']=='development' and row['novelty_passed'] for row in rows)
    for row in rows:
        planned=registered[orders[row['capture_id']]]
        assert all(row[field]==planned[field] for field in ['service','known','mode','workload','repetition'])
    assert [orders[row['capture_id']] for row in rows]==sorted(orders[row['capture_id']] for row in rows)
    assert len({row['capture_id'] for row in rows})==len(rows)==entry['n']==admission['input_count']
    cells={service+'/'+mode:0 for service in design['allocation']['known_services']+design['allocation']['outside_services'] for mode in design['allocation']['modes']}
    for row in rows:cells[row['service']+'/'+row['mode']]+=1
    assert len(cells)==12 and all(v<=2 for v in cells.values())
    assert admission['full_cohort_complete']==(len(rows)==24 and all(v==2 for v in cells.values()))
    assert all(admission['cells'][cell]==dict(registered=2,admitted=n,missing=2-n) for cell,n in cells.items())
    data=calibration.load_npz(ROOT/entry['input_path']);raw=data['X'];normalized=r.runner.clip(raw)
    assert raw.dtype==np.int32 and raw.shape==(len(rows),3,30) and np.array_equal(data['y'],entry['labels'])
    assert array_sha(raw,'<i4')==entry['raw500_array_sha256']==admission['raw500_array_sha256']
    assert normalized.dtype==np.float32 and array_sha(normalized,'<f4')==entry['normalized_array_sha256']==admission['normalized_array_sha256']
    for index,row in enumerate(rows):
        assert array_sha(raw[index],'<i4')==row['raw500_tensor_sha256']
        assert array_sha(normalized[index],'<f4')==row['normalized_input_sha256']
    return dict(raw=raw,normalized=normalized,rows=[dict(copy.deepcopy(row),models={}) for row in rows],admission=admission)


def load_AE_gate(plan,seed,runtime):
    key=str(seed);result=r.READ(ROOT/plan['per_seed'][key]['result'])
    gate=torch.load(ROOT/plan['per_seed'][key]['gate'],map_location='cpu',weights_only=True)
    assert gate['identity']==result['identity'] and gate['seed']==seed and gate['threshold']==.5
    design=r.READ(ROOT/plan['paths']['design']);fixed=design['frozen_experts_and_operating_points'][key]
    assert gate['A_checkpoint_sha256']==fixed['A_encoder']['checkpoint_sha256']
    assert gate['feature_extractor_state_sha256']==runtime['identity']['A']
    for name,shape in [('weight',(448,)),('bias',()),('mu',(448,)),('std',(448,))]:
        assert gate[name].dtype==torch.float64 and tuple(gate[name].shape)==shape and torch.isfinite(gate[name]).all()
    assert (gate['std']>0).all()
    return gate


def apply_gate(rows,features,gate,arm):
    logits,route,probability=AD.gate_values(features,gate)
    for i,row in enumerate(rows):
        branch='U' if route[i] else 'B';row['models'][arm]=copy.deepcopy(row['models'][branch])
        row.setdefault('routes',{})[arm]=dict(expert=branch,logit=float(logits[i]),native_probability=float(probability[i]))
    return logits,route


def summarize(rows,policy,expected_native):
    groups=dict(all=rows,known=[row for row in rows if row['y']>=0],outside=[row for row in rows if row['y']<0])
    for field in ['service','mode','client_profile']:
        for value in sorted({row[field] for row in rows if field in row}):groups[field+'='+value]=[row for row in rows if row.get(field)==value]
    for field in ['mode','client_profile']:
        for service,value in sorted({(row['service'],row[field]) for row in rows if field in row and 'service' in row}):
            groups[service+'/'+field+'='+value]=[row for row in rows if row.get(field)==value and row.get('service')==service]
    out=dict(summaries={},paired={},domain_route={})
    for group,selected in groups.items():
        out['summaries'][group]={arm:AD.AC.count(selected,arm) for arm in ARMS}
        out['paired'][group]={arm+'_to_AE':AD.paired_generic(selected,arm,'AE',policy['accept_threshold']) for arm in ['B','U','AD']}
        out['domain_route'][group]={}
        for arm in ['AD','AE']:
            nU=sum(row['routes'][arm]['expert']=='U' for row in selected)
            out['domain_route'][group][arm]=dict(n=len(selected),route_U=nU,route_B=len(selected)-nU,
                expected_native_domain=expected_native,domain_correct=nU if expected_native else len(selected)-nU,
                unique_capture_sessions=len({row.get('capture_id',row['id']) for row in selected}))
    return out


def decide(cohorts,complete):
    sources={};native={}
    for name,value in cohorts.items():
        c=value['summaries']['all'];after=c['AE']
        if name in REFS:
            before=c['B'];checks=dict(known_CA_strict_no_loss=after['correct_accepts']>=before['correct_accepts'],
                outside_no_increase=after['unknown_accepts']<=before['unknown_accepts'],
                known_CA_historical_loss_le2=after['correct_accepts']>=before['correct_accepts']-2)
            sources[name]=dict(before=before,after=after,AD=c['AD'],checks=checks,
                strict_passed=checks['known_CA_strict_no_loss'] and checks['outside_no_increase'],
                historical_passed=checks['known_CA_historical_loss_le2'] and checks['outside_no_increase'],
                wrong_accept_delta_vs_B=after['wrong_accepts']-before['wrong_accepts'],
                wrong_accept_delta_vs_AD=after['wrong_accepts']-c['AD']['wrong_accepts'],
                wrong_accepts_descriptive_not_hidden_by_CA_OA=True)
        else:
            before=c['U'];checks=dict(raw_no_loss=after['argmax_correct']>=before['argmax_correct'],
                correct_accept_no_loss=after['correct_accepts']>=before['correct_accepts'],
                wrong_accept_no_increase=after['wrong_accepts']<=before['wrong_accepts'],
                outside_accept_no_increase=after['unknown_accepts']<=before['unknown_accepts'])
            native[name]=dict(before=before,after=after,checks=checks,passed=all(checks.values()),
                partial=name=='AC_profile' or (name==NEW and not complete),has_admitted_rows=after['n']>0)
    source_pass=all(v['strict_passed'] for v in sources.values());old_pass=all(v['passed'] for n,v in native.items() if n!=NEW)
    new_pass=native[NEW]['passed'] and native[NEW]['has_admitted_rows']
    return dict(source_B_protection=sources,native_U_retention=native,source_strict_passed=source_pass,
        source_historical_passed=all(v['historical_passed'] for v in sources.values()),existing_native_passed=old_pass,
        prospective_partial_retention_passed=new_pass,prospective_full_cohort_complete=complete,
        all_admitted_checks_passed=source_pass and old_pass and new_pass,
        all_declared_full_cohort_checks_passed=source_pass and old_pass and new_pass and complete,
        interpretation='Adaptive development diagnostic, including prior partial AC. No independent final-test pass, seed/model selection, new gate threshold or adoption.')


def execute(plan_path):
    started=time.perf_counter();plan_path=Path(plan_path).resolve();plan=r.READ(plan_path);design=verify_plan(plan)
    AD.configure_runtime();old_caches=load_old_caches(plan);new=load_new_inputs(plan)
    old=r.READ(ROOT/plan['paths']['AD_readout']);ad_plan=r.READ(ROOT/plan['paths']['AD_plan'])
    output=HERE/plan['output_dir'];output.parent.mkdir(parents=True,exist_ok=True);output.mkdir(exist_ok=False)
    frozen=dict(evaluation_plan_sha256=r.sha256(plan_path),sources_sha256=plan['sources_sha256'],
        gate_hashes={str(s):r.sha256(ROOT/plan['per_seed'][str(s)]['gate']) for s in SEEDS},before_any_model_load=True,
        frozen_utc=datetime.now(timezone.utc).isoformat())
    write(output/'frozen_evaluation_identity.json',frozen);frozen_sha=r.sha256(output/'frozen_evaluation_identity.json')
    results={};inference=[];n=len(new['rows'])
    with torch.inference_mode(),torch.backends.nnpack.flags(enabled=False):
        for seed in SEEDS:
            key=str(seed);runtime=AD.load_runtime(ad_plan,seed);gate=load_AE_gate(plan,seed,runtime)
            fixed=design['frozen_experts_and_operating_points'][key];policy=runtime['policy'];cohorts={}
            assert policy==fixed['operating_point']==old['seeds'][key]['operating_point']
            assert runtime['identity']==old['seeds'][key]['model_identity']
            for name in EXPECTED:
                cached=old_caches[name][key];features=torch.from_numpy(cached['features']);rows=copy.deepcopy(cached['rows'])
                for row in rows:row['routes']={'AD':dict(expert=row['route'],logit=row['gate_logit'],native_probability=row['gate_native_probability'])}
                g,route,_=AD.gate_values(features,runtime['gate'])
                assert np.array_equal(g.numpy(),cached['gate_logit']) and np.array_equal(route.numpy(),cached['route_U'])
                assert all(row['models']['AD']==row['models']['U' if route[i] else 'B'] for i,row in enumerate(rows))
                apply_gate(rows,features,gate,'AE')
                for a,b in zip(rows,old['seeds'][key]['cohorts'][name]['rows']):
                    assert all(a['models'][arm]==b['models'][arm] for arm in ['B','U','AD'])
                cohorts[name]=dict(rows=rows,**summarize(rows,policy,name not in REFS))
            rows=copy.deepcopy(new['rows']);features=torch.empty((0,448),dtype=torch.float32)
            if n:
                A,B=runtime['A'],runtime['B'];captures=[];blocks=[];Blogits=[];Ulogits=[];max_error=0.
                hook=A.backbone.classifier.register_forward_pre_hook(lambda module,args:captures.append(args[0].detach().clone()))
                try:
                    for i in range(n):
                        x=torch.from_numpy(new['normalized'][i:i+1]);captures.clear();logits=A(x)
                        assert len(captures)==1;feature=captures[0]
                        assert feature.shape==(1,448) and feature.dtype==torch.float32 and torch.isfinite(feature).all()
                        error=float((F.linear(feature,A.backbone.classifier.weight,A.backbone.classifier.bias)-logits).abs().max())
                        assert error<=1e-6;max_error=max(max_error,error)
                        blocks.append(feature);Blogits.append(B(x));Ulogits.append(F.linear(feature,runtime['U_head']['weight'],runtime['U_head']['bias']))
                finally:hook.remove()
                features=torch.cat(blocks);bl=torch.cat(Blogits);ul=torch.cat(Ulogits)
                for arm,logits in [('B',bl),('U',ul)]:
                    assert logits.shape==(n,20) and logits.dtype==torch.float32 and torch.isfinite(logits).all()
                    calibration.score_rows(rows,arm,logits,policy['temperature'],policy['accept_threshold'],runtime['classes'])
                cache_path=output/f'seed{seed}_{NEW}_features_logits.npz';entry=plan['cohorts'][NEW]
                np.savez_compressed(cache_path,id=np.asarray(entry['ids']),y=np.asarray(entry['labels']),features=features.numpy(),B_logits=bl.numpy(),U_logits=ul.numpy(),
                    source_inputs_sha256=np.asarray(entry['input_sha256']),raw500_array_sha256=np.asarray(entry['raw500_array_sha256']),
                    normalized_array_sha256=np.asarray(entry['normalized_array_sha256']),A_state_sha256=np.asarray(runtime['identity']['A']),B_state_sha256=np.asarray(runtime['identity']['B']))
                inference.append(dict(seed=seed,cohort=NEW,n=n,batch=1,A_feature_rows=n,A_feature_batches=n,B_rows=n,B_batches=n,
                    U_head_rows=n,U_encoder_rows=0,classifier_reconstruction_max_error=max_error,path=relative(cache_path),sha256=r.sha256(cache_path)))
            apply_gate(rows,features,runtime['gate'],'AD');apply_gate(rows,features,gate,'AE')
            cohorts[NEW]=dict(rows=rows,**summarize(rows,policy,True))
            unchanged={arm:head.state_digest(runtime[arm].state_dict())==runtime['identity'][arm] for arm in ['A','B']};assert all(unchanged.values())
            ready=r.READ(ROOT/plan['paths']['AD_readiness']);nonoverlap={}
            for name in REFS:
                check=ready['overlap_summary'][key][name]
                excluded={row['development_id'] for field in ['identity','capture_session','raw500','normalized'] for row in check[field]}
                selected=[row for row in cohorts[name]['rows'] if row['id'] not in excluded]
                nonoverlap[name]=dict(original_n=512,excluded_n=len(excluded),excluded_ids=sorted(excluded),descriptive_only=True,
                    full_cohort_criteria_unchanged=True,**summarize(selected,policy,False))
            results[key]=dict(cohorts=cohorts,strict_nonoverlap_source=nonoverlap,decision=decide(cohorts,new['admission']['full_cohort_complete']),
                operating_point=policy,model_identity=runtime['identity'],weights_and_buffers_unchanged=unchanged,
                gate_sha256=r.sha256(ROOT/plan['per_seed'][key]['gate']),old_AD_gate_replay_exact=True)
            print(json.dumps(dict(seed=seed,decision=results[key]['decision'])),flush=True)
            del runtime,gate
    assert sum(v['A_feature_rows'] for v in inference)==sum(v['B_rows'] for v in inference)==3*n<=72
    for path,digest in plan['sources_sha256'].items():assert r.sha256(ROOT/path)==digest,path
    assert r.sha256(output/'frozen_evaluation_identity.json')==frozen_sha
    keys=['source_strict_passed','source_historical_passed','existing_native_passed','prospective_partial_retention_passed',
        'prospective_full_cohort_complete','all_admitted_checks_passed','all_declared_full_cohort_checks_passed']
    aggregate={k:all(v['decision'][k] for v in results.values()) for k in keys}
    readout=dict(status='domain_coverage_development_readout_complete',completed_utc=datetime.now(timezone.utc).isoformat(),seeds=results,aggregate_decision=aggregate,
        inference=inference,reused_old_A_feature_rows=3720,old_encoder_forward_rows=0,new_A_feature_rows=3*n,new_A_feature_batches=3*n,
        new_B_rows=3*n,new_B_batches=3*n,new_U_encoder_rows=0,new_U_head_rows=3*n,
        scored_rows_per_seed=1240+n,scored_rows_total=3720+3*n,old_B_U_AD_predictions_unchanged=True,
        evaluation_plan_sha256=r.sha256(plan_path),frozen_evaluation_identity_sha256=frozen_sha,sources_sha256=plan['sources_sha256'],sources_unchanged_at_end=True,
        prospective_cohort={k:new['admission'][k] for k in ['registered_sessions','admitted_sessions','registered_known_sessions','registered_outside_sessions',
            'admitted_known_sessions','admitted_outside_sessions','full_cohort_complete','cells','missing_or_failed_sessions']},
        all_TRAIN_gates_frozen_before_new_DEV_collection=True,AC_partial=old['AC_partial'],prior_AD_source_wrong_accept_increase_vs_B=2,
        new_gate_fits_in_this_evaluation=0,new_expert_fits=0,new_captures=0,new_calibrations=0,cost_measurement_performed=False,
        final_test_opened=False,policy_adopted=False,limitations=design['limitations']+[design['evaluation']['source_overlap_limit']],total_seconds=time.perf_counter()-started)
    write(HERE/'readout.json',readout);write(HERE/'decision.json',dict(status='domain_coverage_development_decision_complete',**aggregate,
        seeds={s:v['decision'] for s,v in results.items()},readout_sha256=r.sha256(HERE/'readout.json'),policy_adopted=False,final_test_opened=False))
    print(json.dumps(dict(status=readout['status'],aggregate=aggregate,readout_sha256=r.sha256(HERE/'readout.json'))))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--plan',type=Path,default=HERE/'evaluation_plan.json')
    mode=parser.add_mutually_exclusive_group(required=True);mode.add_argument('--prepare-plan',action='store_true');mode.add_argument('--execute',action='store_true')
    args=parser.parse_args();prepare_plan() if args.prepare_plan else execute(args.plan)

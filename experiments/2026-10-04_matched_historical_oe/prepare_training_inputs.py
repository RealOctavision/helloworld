"""Y TRAIN-only admission: fixed APP quotas with exact input and ID exclusions."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,inspect,json,sys
from collections import Counter
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
AUTO=ROOT/'experiments/2026-10-01_autoloop'
sys.path.insert(0,str(ROOT/'experiments/2026-10-03_domain_adaptation'))
import train_pilot as base
READ=lambda p:json.loads(Path(p).read_text())
NOW=lambda:datetime.now(timezone.utc).isoformat()
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()
def rel(p):
    p=Path(p).resolve()
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)
def write(p,value):
    Path(p).parent.mkdir(parents=True,exist_ok=True)
    Path(p).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def arrsha(a,dtype):return hashlib.sha256(np.ascontiguousarray(a,dtype=dtype).tobytes()).hexdigest()
def rowhash(a,dtype):return [arrsha(row,dtype) for row in a]


def specifications():
    """Explicit observed-input scope; no recursive data discovery or outcomes."""
    s=[]
    def add(path,role,key='X',id_key='id',namespace='CESNET-QUICEXT-25',transform='crop500',seed=None):
        s.append(dict(path=path,role=role,key=key,id_key=id_key,namespace=namespace,transform=transform,seed=seed))
    for name in ['domain_pretrain_validation','validation']:
        add(f'experiments/2026-10-01_autoloop/data/{name}.npz','validation')
    add('pilot/data/split_seed42.npz','pilot_validation','X_val','id_val')
    for month in ['202503','202504','202505']:
        add(f'experiments/2026-10-01_autoloop/evaluation/open_set_{month}.npz','observed_source_reference')
    add('experiments/2026-10-01_autoloop/historical_open_set/cohort.npz','observed_historical_reference')
    add('experiments/2026-10-01_autoloop/current_runtime_results/cross_period_quic22/cohort_raw.npz',
        'observed_source_reference',namespace='CESNET-QUIC22')
    for seed in [42,43,44]:
        add(f'experiments/2026-10-01_autoloop/data/train_seed{seed}.npz','current_U_source_known',transform='U_mixture500',seed=seed)
    add('experiments/2026-10-01_autoloop/rejector_data/january_rejector_train.npz','current_January_source_OE',transform='January_OE500')
    native=[
        ('2026-10-03_domain_adaptation/preflight/inputs.npz','early_native_preflight'),
        ('2026-10-03_domain_adaptation/python_preflight/inputs.npz','early_native_preflight'),
        ('2026-10-03_domain_adaptation/outside_preflight/inputs.npz','early_native_preflight'),
        ('2026-10-03_native_outside/preflight/inputs.npz','early_native_preflight'),
        ('2026-10-03_domain_adaptation/admitted_data/inputs.npz','native_TRAIN_and_development'),
        ('2026-10-03_native_outside/development/inputs.npz','native_TRAIN_and_development'),
        ('2026-10-04_native_diversity/runs/native_pool.npz','current_native_TRAIN'),
        ('2026-10-04_native_diversity/admitted_development/inputs.npz','native_development'),
        ('2026-10-04_native_diversity/development/inputs.npz','original_native_development_attempts'),
        ('2026-10-04_native_diversity/development_replacement/inputs.npz','native_development_replacement'),
        ('2026-10-04_native_diversity/preflight_shutdown10/inputs.npz','native_preflight'),
        ('2026-10-04_independent_environment_probe/preflight_admission/inputs.npz','N_preflight'),
        ('2026-10-04_known_endpoint_readiness/browser_preflight_admission/inputs.npz','Q_preflight'),
        ('2026-10-04_independent_environment_development/admitted_data/inputs.npz','O_native_development'),
        ('2026-10-04_known_retention_development/admitted_data/inputs.npz','R_native_development'),
        ('2026-10-04_native_known_coverage/admitted_data/inputs.npz','S_native_TRAIN'),
        ('2026-10-04_matched_instagram_support/admitted_data/inputs.npz','U_native_TRAIN')]
    for path,role in native:add('experiments/'+path,role,id_key=None,namespace='native_capture',transform='already_raw500')
    for service in ['youtube','instagram','spotify','snapchat','discord']:
        add(f'experiments/2026-10-03_input_contract/results/{service}_500ms.npy','early_scored_native_fixture',
            id_key=None,namespace='native_capture',transform='already_raw500_npy')
    add('experiments/2026-10-04_independent_environment_probe/duration_exclusion_diagnostic.json',
        'excluded_N_preflight_duration_diagnostic',id_key=None,namespace='native_capture',transform='prefix_receipt_raw500')
    return s


def register():
    target=HERE/'admission_plan.json';assert not target.exists(),'Admission plan already frozen'
    design_path=HERE/'design.draft.json';design=READ(design_path)
    audit_path=ROOT/'experiments/2026-10-04_outside_data_scope/audit.json';audit=READ(audit_path)
    assert design['candidate_pool_sha256']==sha(ROOT/design['candidate_pool'])
    specs=specifications()
    id_specs=[]
    for value in audit['id_overlap_checks']:
        if value['candidate']!='domain_pretrain_train.npz':continue
        if value['role'] in ['known TRAIN','pilot TRAIN','June TRAIN']:continue
        id_specs.append(dict(path=value['source'],key=value['field'],namespace='CESNET-QUICEXT-25',role=value['role']))
    id_specs.append(dict(path='experiments/2026-10-01_autoloop/historical_open_set/cohort.npz',key='id',namespace='CESNET-QUICEXT-25',role='observed_historical_reference'))
    helper_files=[Path(__file__),Path(base.__file__),Path(base.r.cropped.__code__.co_filename),
        AUTO/'runner.py',AUTO/'run_one_second_input.py',AUTO/'run_scaled_size_mixture.py',AUTO/'run_size_augmentation.py',
        Path(inspect.getsourcefile(type(base.r.runner.legacy.Model_30pktTCNET_256_Weights.DEFAULT.transforms['ppi_transform'])))]
    files={rel(p) for p in helper_files+[design_path,audit_path,AUTO/'data_manifest.json',AUTO/'rejector_data/data_manifest.json',
        AUTO/'current_runtime_results/cross_period_quic22/cohort_manifest.json',AUTO/'ensemble_historical_exclusions.json',
        ROOT/'experiments/2026-10-04_frozen_feature_fit/execution_plan.json']}
    files.update(x['path'] for x in specs+id_specs);files.add(design['candidate_pool'])
    for seed in [42,43,44]:
        files.add(f'experiments/2026-10-04_full_source_head/runs/seed{seed}/feature_receipt.json')
        if seed!=42:files.add(f'experiments/2026-10-01_autoloop/current_runtime_results/scaled_size_mixture/seed{seed}/mix25/train_seed{seed}.npz')
    sources={path:sha(ROOT/path) for path in sorted(files)}
    plan=dict(status='registered_before_Y_pool_selection',registered_utc=NOW(),design_basis_path=rel(design_path),
        design_sha256=sources[rel(design_path)],preparer_sha256=sources[rel(Path(__file__))],
        candidate_path=design['candidate_pool'],January_path=rel(AUTO/'rejector_data/january_rejector_train.npz'),
        input_exclusions=specs,id_exclusions=id_specs,quotas=design['selection']['quotas'],seed=20261004,
        rng='numpy.random.Generator(numpy.random.PCG64(seed)); one stream shared across sorted numeric APP codes',
        selection_order='For each APP: eligible historical IDs ascending then one permutation; scan until historical quota, skipping any raw500 OR clipped fingerprint already selected historically across APPs. Then canonical January eligible IDs ascending, one permutation, first January quota. Zero-history APP consumes no history RNG. Output APP ascending, historical accepted permutation order first then January permutation order.',
        internal_uniqueness='Selected historical only, globally across APPs; raw500 OR official clipped exact-equality excludes later draw. January baseline duplicates are retained and never cause retroactive January exclusion. All January negatives are already an external exclusion source for new historical rows.',
        exclusion_rules='Historical excludes union of registered same-namespace forbidden IDs, prior matched-ID list, raw500 byte-equality and official-clipped float32 byte-equality against every registered observed/current input. Cross-dataset numeric IDs are never compared; fingerprints may compare across datasets.',
        crop='canonical r.cropped(raw,500), first1000ms raw crop then cumulative rawIPT<=500 and nonzeroDIR; before official clipping; native already_raw500 inputs never recropped',
        retained_January='Fixed within-APP RNG selection only, no predictions; all original APP counts preserved after historical substitution',
        shortage='Persist admission with counts and shortage; no inputs, no quota relaxation, no refill from heldout roles',
        output_contract=dict(shape=[10000,3,30],dtype='int32',X='raw500, not normalized',
            historical_rows=4291,January_rows=5709,source_kind=['historical','January'],same_input_for_seeds=[42,43,44]),
        limitations=['Historical rows already used in representation TRAIN; no globally unseen claim.',
            'Exact-input scope is enumerated, not exhaustive near-duplicates or every past synthetic stress variant.',
            'Current U known SIZE25% variants for all3seeds are explicitly reconstructed and checked, extending the older exclusion list.',
            'Reserved February is checked only by IDs and existing hash; reserved input values/outcomes are never loaded.'],
        sources_sha256=sources,model_calls=0,feature_calls=0,selection_materialized=False)
    write(target,plan);print(json.dumps(dict(status=plan['status'],admission_plan_sha256=sha(target),checked_files=len(sources))),flush=True)


def load_exclusion(spec):
    p=ROOT/spec['path'];kind=spec['transform'];meta={}
    if kind=='prefix_receipt_raw500':
        record=READ(p);v=record['prefix_evidence'];t=np.asarray(v['times_us'],np.int64);keep=t-t[0]<=500000
        assert len(t)<=30 and np.all(np.diff(t)>=0)
        x=np.zeros((1,3,30),np.int32);n=int(keep.sum());x[0,0,:n]=np.concatenate([[0],np.diff(t[keep])//1000])
        x[0,1,:n]=np.asarray(v['directions'])[keep];x[0,2,:n]=np.asarray(v['sizes'])[keep]
        assert arrsha(x[0],'<i4')==record['tensor_bytes_sha256']
        return x,None,dict(reconstructed_prefix_receipt_hash_exact=True)
    if kind=='already_raw500_npy':
        x=np.load(p,allow_pickle=False)[None];assert x.shape==(1,3,30) and x.dtype==np.int32
        return x,None,{}
    with np.load(p,allow_pickle=False) as z:
        raw={k:z[k] for k in z.files} if kind=='U_mixture500' else {spec['key']:z[spec['key']]}
        ids=z[spec['id_key']].astype(np.uint64) if spec['id_key'] and spec['namespace']=='CESNET-QUICEXT-25' else None
        if kind=='January_OE500':
            mask=z['y']<0;raw[spec['key']]=raw[spec['key']][mask];ids=ids[mask]
        if kind=='U_mixture500':
            mixed,_=base.mixture(raw,budget=5000)
            if spec['seed']!=42:
                saved=AUTO/f"current_runtime_results/scaled_size_mixture/seed{spec['seed']}/mix25/train_seed{spec['seed']}.npz"
                with np.load(saved,allow_pickle=False) as expected:assert all(np.array_equal(mixed[k],expected[k]) for k in mixed)
            x=base.r.cropped(mixed['X'],500)
            receipt=READ(ROOT/f"experiments/2026-10-04_full_source_head/runs/seed{spec['seed']}/feature_receipt.json")['input_receipt']
            assert arrsha(x,'<i4')==receipt['source_raw500_sha256']
            assert arrsha(base.r.runner.clip(x),'<f4')==receipt['normalized_full_known_input_sha256']
            meta['current_U_actual_SIZE25_input_exact']=True
        elif kind=='already_raw500':x=raw[spec['key']]
        else:x=base.r.cropped(raw[spec['key']],500)
    assert x.dtype==np.int32 and x.shape[1:]==(3,30)
    return x,ids,meta


def execute():
    plan_path=HERE/'admission_plan.json';plan=READ(plan_path);assert plan['status']=='registered_before_Y_pool_selection'
    assert not (HERE/'admission.json').exists() and not (HERE/'admitted_data').exists()
    for p,h in plan['sources_sha256'].items():assert sha(ROOT/p)==h,p
    assert sha(Path(__file__))==plan['preparer_sha256']
    names=READ(AUTO/'rejector_data/data_manifest.json')['app_names'];known=READ(AUTO/'data_manifest.json')['codes']
    with np.load(ROOT/plan['candidate_path'],allow_pickle=False) as z:
        historical={k:z[k] for k in ['X','app','id','date']}
    mask=~np.isin(historical['app'],known);source_rows=np.flatnonzero(mask)
    h={k:v[mask] for k,v in historical.items()};assert len(h['id'])==54900 and len(np.unique(h['id']))==54900
    assert np.isin(np.array([str(d)[:6] for d in h['date']]),[f'2024{m:02}' for m in range(6,13)]).all()
    hx=base.r.cropped(h['X'],500);hn=base.r.runner.clip(hx)
    rawhash=rowhash(hx,'<i4');normhash=rowhash(hn,'<f4');rawset=set(rawhash);normset=set(normhash)
    excluded=np.zeros(len(hx),bool);checks=[]
    for spec in plan['id_exclusions']:
        if spec['key']=='matched_ids':ids=np.asarray(READ(ROOT/spec['path'])['matched_ids'],np.uint64)
        else:
            with np.load(ROOT/spec['path'],allow_pickle=False) as z:ids=z[spec['key']].astype(np.uint64)
        collision=np.isin(h['id'],ids);excluded|=collision
        checks.append(dict(**spec,check='ID_only',source_rows=len(ids),matched_historical=int(collision.sum())))
    for spec in plan['input_exclusions']:
        x,ids,extra=load_exclusion(spec)
        hit_raw=rawset.intersection(rowhash(x,'<i4'));hit_norm=normset.intersection(rowhash(base.r.runner.clip(x),'<f4'))
        rm=np.array([v in hit_raw for v in rawhash]);nm=np.array([v in hit_norm for v in normhash])
        im=np.isin(h['id'],ids) if ids is not None and spec['namespace']=='CESNET-QUICEXT-25' else np.zeros(len(hx),bool)
        excluded|=rm|nm|im
        check=dict(**spec,source_rows=len(x),matched_historical_raw500=int(rm.sum()),matched_historical_clipped=int(nm.sum()),
            matched_historical_ID=int(im.sum()),**extra);checks.append(check)
        print(json.dumps(dict(checked=spec['path'],source_rows=len(x),excluded_union_so_far=int(excluded.sum()))),flush=True)
        del x
    with np.load(ROOT/plan['January_path'],allow_pickle=False) as z:
        jf=np.flatnonzero(z['y']<0);j={k:z[k][jf] for k in ['X','app','id','date']}
    assert len(jf)==10000 and not np.isin(j['app'],known).any() and np.char.startswith(j['date'],'202501').all()
    jx=base.r.cropped(j['X'],500);jn=base.r.runner.clip(jx)
    rng=np.random.Generator(np.random.PCG64(plan['seed']));seenraw=set();seennorm=set();selected=[];quota_receipts={};shortages=[]
    for code,quota in sorted(plan['quotas'].items(),key=lambda kv:int(kv[0])):
        app=int(code);eligible=np.flatnonzero((h['app']==app)&~excluded);eligible=eligible[np.argsort(h['id'][eligible],kind='stable')]
        original=np.flatnonzero(j['app']==app);original=original[np.argsort(j['id'][original],kind='stable')]
        assert len(original)==quota['total_rows']
        chosen=[];skips=0
        if quota['historical_rows']:
            for i in rng.permutation(eligible):
                if rawhash[i] in seenraw or normhash[i] in seennorm:skips+=1;continue
                chosen.append(int(i));seenraw.add(rawhash[i]);seennorm.add(normhash[i])
                if len(chosen)==quota['historical_rows']:break
        january=rng.permutation(original)[:quota['January_rows']]
        quota_receipts[code]=dict(APP_name=names[code],**quota,historical_after_external_exclusions=len(eligible),
            historical_selected=len(chosen),historical_internal_duplicate_skips=skips,January_selected=len(january))
        if len(chosen)!=quota['historical_rows']:shortages.append(dict(app=app,required=quota['historical_rows'],admitted=len(chosen),available_after_external=len(eligible)))
        selected.extend(('historical',i) for i in chosen);selected.extend(('January',int(i)) for i in january)
    admission=dict(status='quota_shortage' if shortages else 'admitted',completed_utc=NOW(),training_eligible=not shortages,
        design_basis_path=plan['design_basis_path'],design_sha256=plan['design_sha256'],admission_plan_sha256=sha(plan_path),
        preparer_sha256=sha(Path(__file__)),quota_complete=not shortages,historical_novelty_passed=not shortages,
        candidate_outside_rows=54900,excluded_historical_union=int(excluded.sum()),eligible_historical_before_internal=54900-int(excluded.sum()),
        excluded_historical_ids=[int(v) for v in h['id'][excluded]],exclusion_checks=checks,quotas=quota_receipts,shortages=shortages,
        sources_sha256=plan['sources_sha256'],new_model_forwards=0,new_feature_forwards=0,new_fits=0,new_calibrations=0,
        model_outputs_read_for_selection=False,final_test_opened=False,globally_unseen_claim=False,
        January_baseline_duplicates_not_retroactively_excluded=True,limitations=plan['limitations'])
    if shortages:
        write(HERE/'admission.json',admission);print(json.dumps(dict(status=admission['status'],shortages=shortages)),flush=True);return
    assert len(selected)==10000 and sum(kind=='historical' for kind,_ in selected)==4291
    arrays=[];rows=[]
    for kind,i in selected:
        source=h if kind=='historical' else j;raw=hx[i] if kind=='historical' else jx[i];normalized=hn[i] if kind=='historical' else jn[i]
        path=plan['candidate_path'] if kind=='historical' else plan['January_path'];ident=int(source['id'][i]);app=int(source['app'][i])
        rows.append(dict(id=f'CESNET-QUICEXT-25:{ident}',source_id=ident,namespace='CESNET-QUICEXT-25',source_kind=kind,
            source_path=path,source_file_sha256=plan['sources_sha256'][path],source_file_row=int(source_rows[i] if kind=='historical' else jf[i]),
            january_source_index=None if kind=='historical' else i,app=app,app_name=names[str(app)],date=str(source['date'][i]),
            y=-1,known=False,split='train',raw500_sha256=arrsha(raw,'<i4'),normalized_input_sha256=arrsha(normalized,'<f4')));arrays.append(raw)
    X=np.stack(arrays);norm=base.r.runner.clip(X);assert X.shape==(10000,3,30) and X.dtype==np.int32
    assert len({r['id'] for r in rows})==10000
    selected_h=[row for row in rows if row['source_kind']=='historical']
    assert len({row['raw500_sha256'] for row in selected_h})==len({row['normalized_input_sha256'] for row in selected_h})==4291
    output=HERE/'admitted_data';output.mkdir()
    np.savez_compressed(output/'inputs.npz',X=X,y=np.full(10000,-1,np.int64),app=np.array([row['app'] for row in rows],np.int16),
        id=np.array([row['id'] for row in rows]),source_id=np.array([row['source_id'] for row in rows],np.uint32),
        date=np.array([row['date'] for row in rows]),source_kind=np.array([row['source_kind'] for row in rows]),
        source_file_row=np.array([row['source_file_row'] for row in rows],np.int64),
        january_source_index=np.array([-1 if row['january_source_index'] is None else row['january_source_index'] for row in rows],np.int64))
    manifest=dict(status='admitted',training_eligible=True,rows=rows,count=10000,historical_rows=4291,January_rows=5709,
        APP_counts={k:int(v) for k,v in sorted(Counter(str(row['app']) for row in rows).items(),key=lambda kv:int(kv[0]))},
        historical_month_counts=dict(Counter(row['date'][:6] for row in selected_h)),
        raw500_array_sha256=arrsha(X,'<i4'),normalized_array_sha256=arrsha(norm,'<f4'),inputs_sha256=sha(output/'inputs.npz'),
        admission_plan_sha256=sha(plan_path),design_basis_path=plan['design_basis_path'],design_sha256=plan['design_sha256'],
        quota_complete=True,historical_novelty_passed=True,same_input_for_seeds=[42,43,44],sources_sha256=plan['sources_sha256'])
    write(output/'input_manifest.json',manifest)
    admission.update(inputs_path=rel(output/'inputs.npz'),inputs_sha256=manifest['inputs_sha256'],
        input_manifest_path=rel(output/'input_manifest.json'),input_manifest_sha256=sha(output/'input_manifest.json'),
        raw500_array_sha256=manifest['raw500_array_sha256'],normalized_array_sha256=manifest['normalized_array_sha256'],
        historical_rows=4291,January_rows=5709,total_rows=10000)
    for p,digest in plan['sources_sha256'].items():assert sha(ROOT/p)==digest,p
    write(HERE/'admission.json',admission);print(json.dumps({k:admission[k] for k in ['status','total_rows','historical_rows','January_rows','inputs_sha256','input_manifest_sha256']}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);action=parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--register',action='store_true');action.add_argument('--execute',action='store_true');args=parser.parse_args()
    register() if args.register else execute()

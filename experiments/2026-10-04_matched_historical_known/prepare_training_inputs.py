"""Z TRAIN-only admission: common historical known IDs with fixed original SIZE slots."""
from pathlib import Path
import argparse,importlib.util,json,sys
from collections import Counter
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
YP=ROOT/'experiments/2026-10-04_matched_historical_oe/prepare_training_inputs.py'
spec=importlib.util.spec_from_file_location('immutable_Y_admission',YP)
Y=importlib.util.module_from_spec(spec);spec.loader.exec_module(Y)
READ,NOW,sha,rel,write,arrsha,rowhash=Y.READ,Y.NOW,Y.sha,Y.rel,Y.write,Y.arrsha,Y.rowhash
base=Y.base;AUTO=Y.AUTO
from run_size_augmentation import scale_flows,AUGMENTATION_SEED
SEEDS=[42,43,44]


def register():
    target=HERE/'admission_plan.json';assert not target.exists(),'Admission plan already frozen'
    design_path=HERE/'design.draft.json';design=READ(design_path)
    assert sha(design_path)=='4c5e9ebe8bcf4fc1daf45f80207c5e5f31882581c36bf73a3fac48ee2f7e5b65'
    prior_path=YP.parent/'admission_plan.json';prior=READ(prior_path)
    for p,h in prior['sources_sha256'].items():assert sha(ROOT/p)==h,p
    assert design['candidate_pool_sha256']==sha(ROOT/design['candidate_pool'])
    assert design['selection']['planned_historical_rows']==4000
    specs=prior['input_exclusions']+[dict(path='experiments/2026-10-04_matched_historical_oe/admitted_data/inputs.npz',
        role='fixed_Y_source_outside_TRAIN',key='X',id_key='source_id',namespace='CESNET-QUICEXT-25',transform='already_raw500',seed=None)]
    sources=dict(prior['sources_sha256'])
    for path in [Path(__file__),YP,design_path,prior_path,YP.parent/'admission.json',
        YP.parent/'admitted_data/inputs.npz',YP.parent/'admitted_data/input_manifest.json']:
        sources[rel(path)]=sha(path)
    plan=dict(status='registered_before_Z_pool_selection',registered_utc=NOW(),design_basis_path=rel(design_path),
        design_sha256=sha(design_path),preparer_sha256=sha(Path(__file__)),candidate_path=design['candidate_pool'],
        inherited_Y_admission_plan_path=rel(prior_path),inherited_Y_admission_plan_sha256=sha(prior_path),
        selection=design['selection'],input_exclusions=specs,id_exclusions=prior['id_exclusions'],
        known_class_mapping_path=rel(AUTO/'data_manifest.json'),APP_names_path=rel(AUTO/'rejector_data/data_manifest.json'),
        seeds=SEEDS,historical_per_class=200,historical_total=4000,
        candidate_rng_seed=20261005,slot_rng_seed_base=2026100500,
        selection_order='Numeric APP ascending. Canonical January input indices sorted within class: independently permute masked then unmasked indices using per-seed PCG64(2026100500+seed), take50 and150, concatenate and sort200 slots. Historical eligible same-APP IDs sorted then permuted using one PCG64(20261005) stream. Candidate accepted rank j maps to sorted slot j in each seed. Any base or any-seed variant collision rejects that candidate for all3seeds without advancing slot rank or updating seen sets.',
        transformed_check='Apply original FP32 SIZE factor at the actual full100000 slot only if its original mixture mask is true, then canonical r.cropped(raw,500) and official runner.clip; verify final whole-pool mixture produces exactly these variants.',
        collision_rule='Historical base raw500 and clipped inputs, plus each of3 actual assigned variants, must be disjoint from every registered current/observed raw500 and clipped input. Same-namespace forbidden IDs include heldout and current inputs. Selected historical bases internally unique by raw500 OR clipped; actual variants internally unique perseed by raw500 OR clipped. No retroactive deletion of January baseline duplicates; no base-to-variant uniqueness rule across different seeds.',
        output_contract=dict(per_seed='admitted_data/seed{seed}/inputs.npz and input_manifest.json',
            X='Only4000 replacements, int32 raw500 after actual per-position SIZE transform; do not recrop',
            order='canonical January full-known input_index ascending',
            keys=['X','y','app','source_id','id','date','input_index','size_augmented','size_factor'],
            unchanged='Reconstruct full100000 mixture; assert original96000 augmented/raw500/clipped inputs, labels, mask and full per-position factor vector exact.'),
        shortage='Write admission.json with quotas/rejections and stop without materializing inputs. Never relax quota or use validation.',
        sources_sha256=sources,new_model_forwards=0,new_feature_forwards=0,new_fits=0,
        limitations=prior['limitations']+['Existing representation TRAIN exposure retained; current known labels use APP mapping, never historical y_domain or y.'])
    write(target,plan)
    print(json.dumps(dict(status=plan['status'],plan_sha256=sha(target),preparer_sha256=sha(Path(__file__)),pinned_sources=len(sources))),flush=True)


def baseline(seed,codes):
    path=AUTO/f'data/train_seed{seed}.npz'
    with np.load(path,allow_pickle=False) as z:raw={k:z[k] for k in z.files}
    assert raw['X'].shape==(100000,3,30) and raw['X'].dtype==np.int32
    assert np.array_equal(np.bincount(raw['y'],minlength=20),[5000]*20)
    assert np.array_equal(np.asarray(codes)[raw['y']],raw['app'])
    mixed,mask=base.mixture(raw,budget=5000)
    factors=np.random.default_rng(AUGMENTATION_SEED).uniform(.95,1.05,len(raw['X'])).astype(np.float32)
    crop=base.r.cropped(mixed['X'],500)
    receipt=READ(ROOT/f'experiments/2026-10-04_full_source_head/runs/seed{seed}/feature_receipt.json')['input_receipt']
    assert arrsha(crop,'<i4')==receipt['source_raw500_sha256']
    assert arrsha(base.r.runner.clip(crop),'<f4')==receipt['normalized_full_known_input_sha256']
    assert int(mask.sum())==25000
    return dict(path=rel(path),raw=raw,mixed=mixed,mask=mask,factors=factors,crop=crop,receipt=receipt)


def execute():
    plan_path=HERE/'admission_plan.json';plan=READ(plan_path)
    assert plan['status']=='registered_before_Z_pool_selection'
    assert not (HERE/'admission.json').exists() and not (HERE/'admitted_data').exists()
    for p,h in plan['sources_sha256'].items():assert sha(ROOT/p)==h,p
    assert sha(Path(__file__))==plan['preparer_sha256']
    mapping=READ(ROOT/plan['known_class_mapping_path']);codes=mapping['codes'];classes=mapping['classes']
    names=READ(ROOT/plan['APP_names_path'])['app_names'];labels={int(code):i for i,code in enumerate(codes)}
    assert len(codes)==len(set(codes))==20 and all(names[str(code)]==classes[i] for i,code in enumerate(codes))
    with np.load(ROOT/plan['candidate_path'],allow_pickle=False) as z:
        keep=np.isin(z['app'],codes);source_rows=np.flatnonzero(keep)
        h={k:z[k][keep] for k in ['X','app','id','date']}
    assert len(np.unique(h['id']))==len(h['id'])
    assert dict(Counter(str(v) for v in h['app']))==READ(ROOT/plan['design_basis_path'])['before_exclusion_known_APP_counts']
    assert np.isin(np.asarray([str(v)[:6] for v in h['date']]),[f'2024{m:02}' for m in range(6,13)]).all()
    hx=base.r.cropped(h['X'],500);hn=base.r.runner.clip(hx)
    rh=rowhash(hx,'<i4');nh=rowhash(hn,'<f4')
    excluded=np.zeros(len(hx),bool);forbidden_ids=set();external_raw=set();external_norm=set();checks=[]
    for spec in plan['id_exclusions']:
        if spec['key']=='matched_ids':ids=np.asarray(READ(ROOT/spec['path'])['matched_ids'],np.uint64)
        else:
            with np.load(ROOT/spec['path'],allow_pickle=False) as z:ids=z[spec['key']].astype(np.uint64)
        forbidden_ids.update(int(v) for v in ids)
        collision=np.isin(h['id'],ids);excluded|=collision
        checks.append(dict(**spec,check='ID_only',source_rows=len(ids),matched_historical=int(collision.sum())))
    for spec in plan['input_exclusions']:
        x,ids,extra=Y.load_exclusion(spec)
        rawset=set(rowhash(x,'<i4'));normset=set(rowhash(base.r.runner.clip(x),'<f4'))
        rm=np.asarray([v in rawset for v in rh]);nm=np.asarray([v in normset for v in nh])
        im=np.zeros(len(hx),bool)
        if ids is not None and spec['namespace']=='CESNET-QUICEXT-25':
            forbidden_ids.update(int(v) for v in ids);im=np.isin(h['id'],ids)
        excluded|=rm|nm|im;external_raw.update(rawset);external_norm.update(normset)
        checks.append(dict(**spec,source_rows=len(x),matched_historical_raw500=int(rm.sum()),
            matched_historical_clipped=int(nm.sum()),matched_historical_ID=int(im.sum()),**extra))
        print(json.dumps(dict(checked=spec['path'],source_rows=len(x),base_excluded_union=int(excluded.sum()))),flush=True)
        del x,rawset,normset
    baselines={seed:baseline(seed,codes) for seed in SEEDS}
    slots={seed:{} for seed in SEEDS}
    for seed,b in baselines.items():
        rng=np.random.Generator(np.random.PCG64(plan['slot_rng_seed_base']+seed))
        for code in sorted(codes):
            rows=np.flatnonzero(b['raw']['app']==code)
            masked=rows[b['mask'][rows]];clean=rows[~b['mask'][rows]]
            assert len(masked)==1250 and len(clean)==3750
            chosen=np.sort(np.concatenate([rng.permutation(masked)[:50],rng.permutation(clean)[:150]]))
            assert len(chosen)==200 and int(b['mask'][chosen].sum())==50
            slots[seed][code]=chosen
    rng=np.random.Generator(np.random.PCG64(plan['candidate_rng_seed']))
    seen_base_raw=set();seen_base_norm=set();seen_raw={s:set() for s in SEEDS};seen_norm={s:set() for s in SEEDS}
    selected=[];quotas={};rejections=[];shortages=[]
    for code in sorted(codes):
        candidates=np.flatnonzero((h['app']==code)&~excluded)
        candidates=candidates[np.argsort(h['id'][candidates],kind='stable')]
        chosen=[]
        for value in rng.permutation(candidates):
            i=int(value);j=len(chosen);reasons=[];variants={}
            if rh[i] in seen_base_raw:reasons.append('base_internal_raw500')
            if nh[i] in seen_base_norm:reasons.append('base_internal_clipped')
            assert int(h['id'][i]) not in forbidden_ids
            for seed,b in baselines.items():
                slot=int(slots[seed][code][j]);candidate=h['X'][i:i+1]
                if b['mask'][slot]:candidate=scale_flows(candidate,b['factors'][slot:slot+1])
                raw=base.r.cropped(candidate,500)[0];norm=base.r.runner.clip(raw[None])[0]
                vr,vn=arrsha(raw,'<i4'),arrsha(norm,'<f4')
                if vr in external_raw:reasons.append(f'seed{seed}_external_raw500')
                if vn in external_norm:reasons.append(f'seed{seed}_external_clipped')
                if vr in seen_raw[seed]:reasons.append(f'seed{seed}_internal_raw500')
                if vn in seen_norm[seed]:reasons.append(f'seed{seed}_internal_clipped')
                variants[seed]=dict(input_index=slot,raw=raw,rawhash=vr,normhash=vn)
            if reasons:
                rejections.append(dict(source_id=int(h['id'][i]),app=int(code),proposed_class_rank=j,reasons=reasons));continue
            chosen.append(i);selected.append(dict(index=i,app=int(code),class_rank=j,variants=variants))
            seen_base_raw.add(rh[i]);seen_base_norm.add(nh[i])
            for seed,v in variants.items():seen_raw[seed].add(v['rawhash']);seen_norm[seed].add(v['normhash'])
            if len(chosen)==plan['historical_per_class']:break
        quotas[str(code)]=dict(app_name=names[str(code)],y=labels[code],candidate_rows=int((h['app']==code).sum()),
            base_excluded=int(((h['app']==code)&excluded).sum()),after_base_exclusions=len(candidates),
            required=200,selected=len(chosen),candidate_rejections=sum(v['app']==code for v in rejections),
            masked_slots_per_seed=50,unmasked_slots_per_seed=150)
        if len(chosen)!=200:shortages.append(dict(app=int(code),app_name=names[str(code)],required=200,selected=len(chosen)))
        print(json.dumps(dict(app=int(code),name=names[str(code)],admitted=len(chosen),eligible=len(candidates))),flush=True)
    admission=dict(status='quota_shortage' if shortages else 'admitted',completed_utc=NOW(),training_eligible=not shortages,
        design_basis_path=plan['design_basis_path'],design_sha256=plan['design_sha256'],admission_plan_sha256=sha(plan_path),
        preparer_sha256=sha(Path(__file__)),quota_complete=not shortages,historical_novelty_passed=not shortages,
        candidate_known_rows=len(hx),excluded_historical_base_union=int(excluded.sum()),eligible_historical_base=len(hx)-int(excluded.sum()),
        excluded_historical_base_ids=[int(v) for v in h['id'][excluded]],exclusion_checks=checks,
        quotas=quotas,shortages=shortages,selection_rejections=rejections,
        common_selected_source_ids=[int(h['id'][v['index']]) for v in selected],
        candidate_selection_order='APP ascending then accepted permutation order; perseed stored replacements sorted canonical input_index',
        sources_sha256=plan['sources_sha256'],new_model_forwards=0,new_feature_forwards=0,new_fits=0,new_calibrations=0,
        model_outputs_read_for_selection=False,final_test_opened=False,globally_unseen_claim=False,
        January_baseline_duplicates_not_retroactively_excluded=True,limitations=plan['limitations'])
    if shortages:
        write(HERE/'admission.json',admission);print(json.dumps(dict(status=admission['status'],shortages=shortages)),flush=True);return
    assert len(selected)==4000 and len(seen_base_raw)==len(seen_base_norm)==4000
    assert all(len(seen_raw[s])==len(seen_norm[s])==4000 for s in SEEDS)
    per_seed={}
    for seed,b in baselines.items():
        ordered=sorted(selected,key=lambda v:v['variants'][seed]['input_index'])
        indices=np.asarray([v['variants'][seed]['input_index'] for v in ordered],np.int64)
        keep=np.ones(100000,bool);keep[indices]=False
        modified=dict(b['raw'],X=b['raw']['X'].copy())
        modified['X'][indices]=np.stack([h['X'][v['index']] for v in ordered])
        actual,actual_mask=base.mixture(modified,budget=5000)
        actual500=base.r.cropped(actual['X'],500);actualclip=base.r.runner.clip(actual500)
        assert np.array_equal(actual_mask,b['mask']) and all(np.array_equal(actual[k],b['raw'][k]) for k in b['raw'] if k!='X')
        assert np.array_equal(actual['X'][keep],b['mixed']['X'][keep])
        assert np.array_equal(actual500[keep],b['crop'][keep])
        originalclip=base.r.runner.clip(b['crop'])
        assert np.array_equal(actualclip[keep],originalclip[keep])
        X=np.stack([v['variants'][seed]['raw'] for v in ordered])
        assert np.array_equal(X,actual500[indices]) and X.dtype==np.int32
        assert rowhash(actualclip[indices],'<f4')==[v['variants'][seed]['normhash'] for v in ordered]
        assert np.array_equal(np.bincount(b['raw']['y'][indices],minlength=20),[200]*20)
        assert int(b['mask'][indices].sum())==1000
        proof=dict(original_current_U_raw500_sha256=arrsha(b['crop'],'<i4'),
            original_current_U_normalized_sha256=arrsha(originalclip,'<f4'),
            final_full_raw500_sha256=arrsha(actual500,'<i4'),final_full_normalized_sha256=arrsha(actualclip,'<f4'),
            unchanged_rows=96000,unchanged_augmented_raw_exact=True,unchanged_raw500_exact=True,unchanged_normalized_exact=True,
            unchanged_raw500_sha256=arrsha(actual500[keep],'<i4'),unchanged_normalized_sha256=arrsha(actualclip[keep],'<f4'),
            unchanged_indices_sha256=arrsha(np.flatnonzero(keep),'<i8'),selected_indices_sha256=arrsha(indices,'<i8'),
            full_mask_exact=True,full_mask_sha256=arrsha(actual_mask,'?'),full_mask_count=int(actual_mask.sum()),
            full_factors_exact=True,full_factors_sha256=arrsha(b['factors'],'<f4'),
            full_labels_exact=True,full_labels_sha256=arrsha(actual['y'],'<i8'),class_counts=[5000]*20,
            replaced_per_class=[200]*20,replaced_masked_per_class=[50]*20,replaced_unmasked_per_class=[150]*20,
            full_mixture_reconstruction_matches_selected=True,base_and_actual_internal_unique=True)
        rows=[]
        for record in ordered:
            i=record['index'];v=record['variants'][seed];slot=v['input_index'];code=int(h['app'][i]);ident=int(h['id'][i])
            rows.append(dict(input_index=slot,id=f'CESNET-QUICEXT-25:{ident}',source_id=ident,namespace='CESNET-QUICEXT-25',
                source_kind='historical',source_path=plan['candidate_path'],source_file_sha256=plan['sources_sha256'][plan['candidate_path']],
                source_file_row=int(source_rows[i]),app=code,app_name=names[str(code)],date=str(h['date'][i]),
                y=labels[code],known=True,split='train',class_selection_rank=record['class_rank'],
                original_source_path=b['path'],original_source_id=int(b['raw']['id'][slot]),
                size_augmented=bool(b['mask'][slot]),size_factor=float(b['factors'][slot]),
                base_raw500_sha256=rh[i],base_normalized_input_sha256=nh[i],raw500_sha256=v['rawhash'],normalized_input_sha256=v['normhash']))
        output=HERE/f'admitted_data/seed{seed}';output.mkdir(parents=True)
        np.savez_compressed(output/'inputs.npz',X=X,y=np.asarray([r['y'] for r in rows],np.int64),
            app=np.asarray([r['app'] for r in rows],np.int16),source_id=np.asarray([r['source_id'] for r in rows],np.uint32),
            id=np.asarray([r['id'] for r in rows]),date=np.asarray([r['date'] for r in rows]),input_index=indices,
            size_augmented=b['mask'][indices],size_factor=b['factors'][indices])
        manifest=dict(status='admitted',training_eligible=True,seed=seed,count=4000,rows=rows,
            quota_complete=True,historical_novelty_passed=True,common_historical_ID_set_across_seeds=True,
            design_basis_path=plan['design_basis_path'],design_sha256=plan['design_sha256'],admission_plan_sha256=sha(plan_path),
            inputs_sha256=sha(output/'inputs.npz'),raw500_array_sha256=arrsha(X,'<i4'),
            normalized_array_sha256=arrsha(actualclip[indices],'<f4'),sources_sha256=plan['sources_sha256'],input_preservation=proof)
        write(output/'input_manifest.json',manifest)
        per_seed[str(seed)]=dict(inputs_path=rel(output/'inputs.npz'),inputs_sha256=sha(output/'inputs.npz'),
            input_manifest_path=rel(output/'input_manifest.json'),input_manifest_sha256=sha(output/'input_manifest.json'),
            raw500_array_sha256=manifest['raw500_array_sha256'],normalized_array_sha256=manifest['normalized_array_sha256'],
            input_preservation=proof)
        print(json.dumps(dict(seed=seed,replacements=len(rows),unchanged_rows=proof['unchanged_rows'],mask_count=proof['full_mask_count'])),flush=True)
    admission.update(per_seed=per_seed,historical_rows_per_seed=4000,common_historical_IDs=4000,
        total_known_rows_per_seed=100000,January_rows_per_seed=96000,
        historical_month_counts=dict(Counter(str(h['date'][v['index']])[:6] for v in selected)),
        same_selected_IDs_all_seeds=True,input_preservation_passed=True)
    for p,digest in plan['sources_sha256'].items():assert sha(ROOT/p)==digest,p
    write(HERE/'admission.json',admission)
    print(json.dumps(dict(status=admission['status'],common_historical_IDs=4000,seed_replacements=12000,
        excluded_base_union=int(excluded.sum()),variant_rejections=len(rejections),admission_sha256=sha(HERE/'admission.json'))),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);action=parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--register',action='store_true');action.add_argument('--execute',action='store_true');args=parser.parse_args()
    register() if args.register else execute()

"""AE extends the frozen AC registry with actual AC/AE inputs; no model execution."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
AC=HERE.parent/'2026-10-04_client_profile_shift'
AD=HERE.parent/'2026-10-04_domain_selector'
AB=HERE.parent/'2026-10-04_fresh_session_replication'
REPLAY=ROOT/'experiments/2026-10-03_input_contract/replay.py'
read=lambda p:json.loads(Path(p).read_text())
rel=lambda p:str(Path(p).resolve().relative_to(ROOT))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
arrsha=lambda x,t:hashlib.sha256(np.ascontiguousarray(x,dtype=t).tobytes()).hexdigest()
KEYS=['raw500','normalized','identities','capture_ids','pcap_sha256']
AC_PINS={'novelty_registry.json':'a07a66ab6681489f98510aad80a227b516487aa64e482b6b3f438baab292c21d',
 'novelty_registry.npz':'b04e95a26d355211ab060e38eec2b8c506927a4f4a93759c5b1fe5d514e41266',
 'admission.json':'b6e11276fa2b6ad6e40189c58e08b9ee61dafebec0eef5840c2f19d63713f076'}


def included(values, queries):
    queries=np.asarray(queries,dtype=values.dtype)
    positions=np.searchsorted(values,queries)
    return bool(np.all(positions<len(values)) and np.all(values[positions]==queries))


def freeze(split, design_path):
    scope=HERE/split;scope.mkdir(exist_ok=True)
    target,data_path=scope/'novelty_registry.json',scope/'novelty_registry.npz'
    assert not target.exists() and not data_path.exists()
    design=read(design_path);sources={rel(design_path):sha(design_path),rel(Path(__file__)):sha(__file__)}
    def pin(path,expected):
        assert sha(path)==expected,path
        sources[rel(path)]=expected
    if split=='training':
        for name,digest in AC_PINS.items():pin(AC/name,digest)
        inherited_path=AC/'novelty_registry.json';addition_path=AC/'admission.json'
        inherited=read(inherited_path)
        assert inherited['inherited_registry_sha256']==sha(AB/'novelty_registry.json')
        sources[rel(AB/'novelty_registry.json')]=sha(AB/'novelty_registry.json')
    else:
        inherited_path=HERE/'training/novelty_registry.json';addition_path=HERE/'training/admission.json'
        inherited=read(inherited_path)
        assert read(addition_path)['training_eligible'] is True
        sources.update({rel(inherited_path):sha(inherited_path),rel(addition_path):sha(addition_path)})
    assert not inherited['reserved_inputs_opened'] and not inherited['reserved_labels_opened']
    inherited_data=ROOT/inherited['registry_data_path'];pin(inherited_data,inherited['registry_data_sha256'])
    with np.load(inherited_data,allow_pickle=False) as z:registry={k:z[k] for k in KEYS}
    admission=read(addition_path);sources[rel(addition_path)]=sha(addition_path)
    pin(ROOT/admission['inputs_path'],admission['inputs_sha256'])
    capture_path=ROOT/admission['capture_manifest_path'];pin(capture_path,admission['capture_manifest_sha256'])
    captures=read(capture_path)['sessions']
    assert len(captures)==admission['registered_sessions']==24
    replay_sha='8bf9b302a539c55118976124d61cd99c0e644a3d29acd791590f0c187bba2e19'
    pin(REPLAY,replay_sha)
    clip=ROOT/'experiments/2026-10-01_autoloop/runner.py'
    pin(clip,'1628dce4089efd67b3f6fa9bf6b749e90dc04183d8388b7ede8549a39448f9b6')
    spec=importlib.util.spec_from_file_location('AE_registry_frozen_clip',REPLAY)
    replay=importlib.util.module_from_spec(spec);spec.loader.exec_module(replay)
    with np.load(ROOT/admission['inputs_path'],allow_pickle=False) as z:raw,labels=z['X'],z['y']
    assert raw.dtype==np.int32 and raw.shape==(len(admission['rows']),3,30)
    assert np.array_equal(labels,[r['y'] for r in admission['rows']])
    normalized=replay.runner.clip(raw)
    assert arrsha(raw,'<i4')==admission['raw500_array_sha256']
    assert arrsha(normalized,'<f4')==admission['normalized_array_sha256']
    rawhash=[arrsha(x,'<i4') for x in raw];normhash=[arrsha(x,'<f4') for x in normalized]
    assert rawhash==[r['raw500_tensor_sha256'] for r in admission['rows']]
    assert normhash==[r['normalized_input_sha256'] for r in admission['rows']]
    capture_ids=[r['id'] for r in captures]
    pcaps=[r['hashes']['capture.pcap'] for r in captures if r.get('hashes',{}).get('capture.pcap')]
    additions=dict(raw500=np.asarray(rawhash,dtype='S64'),normalized=np.asarray(normhash,dtype='S64'),
        identities=np.asarray(['native_capture|'+x for x in capture_ids]+['native_capture|'+r['id'] for r in admission['rows']]),
        capture_ids=np.asarray(capture_ids),pcap_sha256=np.asarray(pcaps,dtype='S64'))
    before={k:len(v) for k,v in registry.items()}
    for k,v in additions.items():registry[k]=np.unique(np.concatenate([registry[k],v]))
    # AD opened only the same U TRAIN bank and nine observed cohorts. Verify its actual identities.
    readiness_path=AD/'readiness.json'
    pin(readiness_path,'ce6c44371b71cffb04bfffee677a7f52e09c67bff0b03fd3e15d1e84690d25ea')
    readiness=read(readiness_path)
    dev_coverage={}
    for name,entry in readiness['development_inputs_by_cohort'].items():
        assert included(registry['raw500'],entry['raw500_row_sha256'])
        assert included(registry['normalized'],entry['normalized_row_sha256'])
        identity_queries=entry['namespace_identities']
        if name in ['202505','QUIC22_Week47']:
            namespace='CESNET-QUIC22' if name=='QUIC22_Week47' else 'CESNET-QUICEXT-25'
            # AB's AA-cohort scope stores the complete saved row ID, including its cohort prefix.
            identity_queries=[namespace+'|'+value for value in entry['ids']]
        assert included(registry['identities'],identity_queries)
        assert included(registry['capture_ids'],entry['capture_session_ids'])
        dev_coverage[name]={'rows':entry['n'],'all_identity_raw500_normalized_present':True}
    original_scope=read(AB/'novelty_registry.json')['observed_input_scope']
    train_coverage={}
    for seed,entry in readiness['training_by_seed'].items():
        path=ROOT/entry['cache_paths']['manifest'];pin(path,readiness['sources_sha256'][rel(path)])
        rows=read(path)['rows']
        identities=['CESNET-QUICEXT-25|'+str(r['source_id']) if r['group'] in [0,2] else 'native_capture|'+r['native_id'] for r in rows]
        assert included(registry['identities'],identities)
        source_scope=next(x for x in original_scope if x.get('role')=='current_U_source_known' and x.get('seed')==int(seed))
        receipt_path=ROOT/f'experiments/2026-10-04_full_source_head/runs/seed{seed}/feature_receipt.json'
        pin(receipt_path,readiness['sources_sha256'][rel(receipt_path)])
        receipt=read(receipt_path)['input_receipt']
        assert source_scope['rows']==100000 and source_scope['raw500_array_sha256']==receipt['source_raw500_sha256']
        assert source_scope['normalized_array_sha256']==receipt['normalized_full_known_input_sha256']
        oe_scope=next(x for x in original_scope if x.get('role')=='current_January_source_OE')
        assert oe_scope['rows']==10000 and oe_scope['transform']=='January_OE500'
        assert all(r['source_path']==oe_scope['path'] for r in rows if r['group']==2)
        for input_path in {r['input_path'] for r in entry['native_rows']}:
            pin(ROOT/input_path,readiness['sources_sha256'][input_path])
            with np.load(ROOT/input_path,allow_pickle=False) as z:native=z['X']
            chosen=[r['input_index'] for r in entry['native_rows'] if r['input_path']==input_path]
            assert included(registry['raw500'],[arrsha(x,'<i4') for x in native[chosen]])
            assert included(registry['normalized'],[arrsha(x,'<f4') for x in replay.runner.clip(native[chosen])])
        train_coverage[seed]={'rows':len(rows),'native_rows':70,'native_sessions':68,
            'all_selected_ids_present':True,'known_full_mixture_scope_exact':True,
            'OE_subset_of_registered_January10000':True,'all_native_raw500_normalized_present':True,
            'evidence':'AD exact reconstruction receipt plus inherited full-U-known/full-January-OE scope; native hashes checked directly. No source arrays reconstructed again.'}
    np.savez_compressed(data_path,**registry)
    result=dict(status=f'frozen_before_AE_{split}_capture_and_admission',frozen_utc=datetime.now(timezone.utc).isoformat(),
        registry_data_path=rel(data_path),registry_data_sha256=sha(data_path),inherited_registry_path=rel(inherited_path),
        inherited_registry_sha256=sha(inherited_path),fingerprint_contract=inherited['fingerprint_contract'],
        admission_order=['technical_checks','prior_capture_ID_or_PCAP','prior_raw500','prior_normalized','within_batch_capture_ID_or_PCAP','within_batch_raw500','within_batch_normalized'],
        within_batch_rule='Chronological first technically and externally admissible occurrence; excluded attempts never reserve input fingerprints.',
        unique_raw500=len(registry['raw500']),unique_normalized=len(registry['normalized']),unique_namespaced_ids=len(registry['identities']),
        prior_capture_ids=len(registry['capture_ids']),prior_pcap_hashes=len(registry['pcap_sha256']),
        extension_counts={k:dict(before=before[k],added_unique=len(v)-before[k],after=len(v)) for k,v in registry.items()},
        added_admission_path=rel(addition_path),added_admitted_inputs=len(raw),all24_attempt_ids_and_available_pcaps_included=True,
        AD_training_coverage=train_coverage,AD_observed_development_coverage=dev_coverage,
        AD_new_raw_input_sources=0,historical_arrays_reopened=False,reserved_inputs_opened=False,reserved_labels_opened=False,
        sources_sha256=sources,new_model_forwards=0,new_fits=0,new_captures=0,
        limitations=['Inherited AC union retains original observed TRAIN/DEV/N/Q/AB scope; AC21 added for TRAIN, actual AE TRAIN added for DEV.',
                    'Failures contribute available attempted IDs/PCAPs only; no missing raw fingerprint is invented.',
                    'Exact equality does not establish global novelty, near-duplicate absence, or a reserved final-test claim.'])
    target.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:result[k] for k in ['status','added_admitted_inputs','unique_raw500','unique_normalized','prior_capture_ids']}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--freeze',action='store_true',required=True)
    p.add_argument('--split',choices=['training','development'],default='training');p.add_argument('--design',type=Path,default=HERE/'design.draft.json')
    a=p.parse_args();freeze(a.split,a.design.resolve())

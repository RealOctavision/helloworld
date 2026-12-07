"""Freeze AB observed-scope fingerprints; no predictions or reserved X/y access."""
from pathlib import Path
from datetime import datetime,timezone
import argparse
import hashlib
import importlib.util
import json
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
Y_HOME=HERE.parent/'2026-10-04_matched_historical_oe'
Z_HOME=HERE.parent/'2026-10-04_matched_historical_known'
AA_HOME=HERE.parent/'2026-10-04_paired_solver_budget'
read=lambda p:json.loads(Path(p).read_text())
rel=lambda p:str(Path(p).resolve().relative_to(ROOT))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()
def arrsha(x,dtype):return hashlib.sha256(np.ascontiguousarray(x,dtype=dtype).tobytes()).hexdigest()
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def namespace_id(namespace,value):return namespace+'|'+str(value)


def freeze():
    target=HERE/'novelty_registry.json';data_path=HERE/'novelty_registry.npz'
    assert not target.exists() and not data_path.exists(),'Novelty registry already frozen'
    yp=read(Y_HOME/'admission_plan.json');zp=read(Z_HOME/'admission_plan.json')
    helper=Y_HOME/'prepare_training_inputs.py';assert sha(helper)==yp['preparer_sha256']
    spec=importlib.util.spec_from_file_location('AB_frozen_Y_input_hashes',helper)
    y=importlib.util.module_from_spec(spec);spec.loader.exec_module(y)
    sources={rel(Path(__file__)):sha(Path(__file__)),rel(Y_HOME/'admission_plan.json'):sha(Y_HOME/'admission_plan.json'),
        rel(Z_HOME/'admission_plan.json'):sha(Z_HOME/'admission_plan.json'),rel(helper):sha(helper)}
    rawhash=set();normhash=set();identities=set();capture_ids=set();pcaps=set();scope=[]
    def pin(path,expected=None):
        path=Path(path);digest=sha(path);assert expected is None or digest==expected,path
        sources[rel(path)]=digest;return digest
    def add_arrays(x,description,ids=None,namespace=None,extra=None):
        assert x.dtype==np.int32 and x.shape[1:]==(3,30)
        raw=[arrsha(row,'<i4') for row in x];normalized=y.base.r.runner.clip(x)
        normal=[arrsha(row,'<f4') for row in normalized]
        rawhash.update(raw);normhash.update(normal)
        if ids is not None:
            assert len(ids)==len(x)
            identities.update(namespace_id(namespace,v) for v in ids)
        scope.append(dict(**description,rows=len(x),raw500_array_sha256=arrsha(x,'<i4'),
            normalized_array_sha256=arrsha(normalized,'<f4'),raw500_unique=len(set(raw)),normalized_unique=len(set(normal)),
            **(extra or {})))
    # Reuse the explicit, previously admitted observed-input list, not a recursive scan.
    for item in yp['input_exclusions']:
        assert 'reserved' not in item['path'] and 'reserved' not in item['role'].lower()
        pin(ROOT/item['path'],yp['sources_sha256'][item['path']])
        x,ids,extra=y.load_exclusion(item)
        add_arrays(x,dict(**item,scope_type='observed_input'),ids,item['namespace'],extra)
        del x
    # Y actual outside and Z actual per-seed replacements already carry exact row hashes.
    for name,path,expected_rows in ([('Y_actual_OE',Y_HOME/'admitted_data/input_manifest.json',10000)]+
            [(f'Z_actual_known_seed{seed}',Z_HOME/f'admitted_data/seed{seed}/input_manifest.json',4000) for seed in [42,43,44]]):
        m=read(path);pin(path);assert len(m['rows'])==expected_rows and m['training_eligible']
        rawhash.update(row['raw500_sha256'] for row in m['rows']);normhash.update(row['normalized_input_sha256'] for row in m['rows'])
        identities.update(namespace_id(row['namespace'],row['source_id']) for row in m['rows'])
        scope.append(dict(scope_type='admitted_TRAIN_metadata',name=name,path=rel(path),rows=expected_rows,
            raw500_and_normalized_hashes_from_frozen_manifest=True,raw_inputs_opened=False))
    # AA source subsets are explicitly frozen; all native scopes remain already-raw500.
    aa=read(AA_HOME/'evaluation_plan.json');pin(AA_HOME/'evaluation_plan.json')
    for name,entry in aa['cohorts'].items():
        pin(ROOT/entry['input_path'],entry['input_sha256'])
        with np.load(ROOT/entry['input_path'],allow_pickle=False) as z:
            x=y.base.r.cropped(z['X'],500) if name in ['202505','QUIC22_Week47'] else z['X'][entry['indices']]
        assert arrsha(x,'<i4')==entry['raw500_array_sha256']
        ns='CESNET-QUIC22' if name=='QUIC22_Week47' else ('CESNET-QUICEXT-25' if name=='202505' else 'native_capture')
        add_arrays(x,dict(scope_type='AA_exact_development',path=entry['input_path'],cohort=name),entry['ids'],ns)
    # Historical reserved membership is checked only by its existing ID member and saved hash.
    id_scope=[]
    for item in yp['id_exclusions']:
        path=ROOT/item['path'];is_reserved='reserved' in item['role'].lower() or 'reserved' in item['path']
        if item['key']=='matched_ids':values=read(path)['matched_ids']
        else:
            with np.load(path,allow_pickle=False) as z:values=z[item['key']].tolist()
        if is_reserved:
            assert item['key']=='id';sources[item['path']]=yp['sources_sha256'][item['path']]
        else:pin(path,yp['sources_sha256'][item['path']])
        identities.update(namespace_id(item['namespace'],v) for v in values)
        id_scope.append(dict(**item,rows=len(values),members_accessed=[item['key']],reserved_metadata_only=is_reserved,
            input_or_label_member_opened=False,source_sha256=yp['sources_sha256'][item['path']]))
    # Native IDs and original PCAP identities also cover rejected/preflight attempts.
    metadata=[
        '2026-10-03_domain_adaptation/admitted_data/input_manifest.json',
        '2026-10-03_native_outside/development/input_manifest.json',
        '2026-10-04_native_diversity/train/input_manifest.json',
        '2026-10-04_native_diversity/admitted_development/input_manifest.json',
        '2026-10-04_native_diversity/development/input_manifest.json',
        '2026-10-04_native_diversity/development_replacement/input_manifest.json',
        '2026-10-04_independent_environment_probe/readout.json',
        '2026-10-04_known_endpoint_readiness/browser_readout.json',
        '2026-10-04_independent_environment_development/admission.json',
        '2026-10-04_known_retention_development/admission.json',
        '2026-10-04_native_known_coverage/admission.json',
        '2026-10-04_matched_instagram_support/admission.json']
    native_receipts=[]
    for name in metadata:
        path=ROOT/'experiments'/name;m=read(path);pin(path)
        for row in m.get('rows',[]):
            for field in ['id','capture_id','capture_session_id']:
                if row.get(field) is not None:identities.add(namespace_id('native_capture',row[field]))
            if row.get('capture_id'):capture_ids.add(row['capture_id'])
        for row in m.get('sessions',[]):
            if row.get('capture_id'):capture_ids.add(row['capture_id'])
        for field in ['source_sha256','sources_sha256']:
            for name,digest in m.get(field,{}).items():
                if Path(name).name=='capture.pcap':pcaps.add(digest)
        manifest_name=m.get('capture_manifest_path')
        if manifest_name:
            manifest_path=ROOT/manifest_name;pin(manifest_path,m.get('capture_manifest_sha256'))
            for run in read(manifest_path)['sessions']:
                capture_ids.add(run['id'])
                if run.get('hashes',{}).get('capture.pcap'):pcaps.add(run['hashes']['capture.pcap'])
        native_receipts.append(dict(path=rel(path),rows=len(m.get('rows',[])),capture_manifest=manifest_name))
    identities.update(namespace_id('native_capture',v) for v in capture_ids)
    np.savez_compressed(data_path,raw500=np.asarray(sorted(rawhash),dtype='S64'),normalized=np.asarray(sorted(normhash),dtype='S64'),
        identities=np.asarray(sorted(identities)),capture_ids=np.asarray(sorted(capture_ids)),pcap_sha256=np.asarray(sorted(pcaps),dtype='S64'))
    result=dict(status='frozen_before_AB_admission_and_model_readout',frozen_utc=datetime.now(timezone.utc).isoformat(),
        registry_data_path=rel(data_path),registry_data_sha256=sha(data_path),observed_input_scope=scope,id_only_scope=id_scope,
        prior_native_metadata=native_receipts,unique_raw500=len(rawhash),unique_normalized=len(normhash),
        unique_namespaced_ids=len(identities),prior_capture_ids=len(capture_ids),prior_pcap_hashes=len(pcaps),
        fingerprint_contract=dict(raw500='little-endian int32 contiguous bytes of one (3,30) input',
            normalized='official frozen runner.clip on raw500; little-endian float32 contiguous bytes',
            identity='namespace|literal ID; never compare numeric IDs across dataset namespaces'),
        admission_order=['technical_checks','prior_capture_ID_or_PCAP','prior_raw500','prior_normalized','within_batch_capture_ID_or_PCAP','within_batch_raw500','within_batch_normalized'],
        within_batch_rule='Retain the first technically and externally admissible occurrence in registered chronological order; excluded attempts never reserve a fingerprint.',
        sources_sha256=sources,reserved_inputs_opened=False,reserved_labels_opened=False,new_model_forwards=0,
        limitations=['Exact equality is a conservative AB exclusion, not proof of capture reuse or global novelty.',
            'The explicit observed scope includes earlier validation/reference rows; reserved February contributes only existing ID membership and file hash.',
            'Y source-known/native inputs equal their pinned U predecessors; Z unchanged96000 rows are covered by that pool and only4000 replacements perseed add new fingerprints.',
            'No near-duplicate search or globally unseen pretraining guarantee; no change to previous admission decisions.'])
    write(target,result)
    print(json.dumps({k:result[k] for k in ['status','unique_raw500','unique_normalized','unique_namespaced_ids','prior_capture_ids','prior_pcap_hashes']}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--freeze',action='store_true',required=True);parser.parse_args();freeze()

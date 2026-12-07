"""Extend frozen AB novelty fingerprints with AB observed receipts only; no inference."""
from datetime import datetime,timezone
from pathlib import Path
import argparse,hashlib,importlib.util,json
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
AB=HERE.parent/'2026-10-04_fresh_session_replication'
read=lambda p:json.loads(Path(p).read_text())
rel=lambda p:str(Path(p).resolve().relative_to(ROOT))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
arrsha=lambda x,dtype:hashlib.sha256(np.ascontiguousarray(x,dtype=dtype).tobytes()).hexdigest()
PINNED={
    'novelty_registry.json':'55eba95f548508fb959a86d000b33f57ae60b102083d9e675533dca7a83f3c59',
    'novelty_registry.npz':'3c241cfd86deabb0444a05c5cbcdbf916368ae95ef5fa0a48fcbf458b8386020',
    'admission.json':'a0bd83e74a871abca1c64a968a7b33dda1d81e7678265bb30a27bfa2cda714cc',
    'admitted_data/input_manifest.json':'a0bd83e74a871abca1c64a968a7b33dda1d81e7678265bb30a27bfa2cda714cc',
    'admitted_data/inputs.npz':'33826bb44f230ae6865c165b98b96860a5b4ac84d5dd3d2fefedd5a171882b3c',
    'cloud_receipts/AB_development/development_capture/capture_manifest.json':'e6a7fe47169e1c53fa04638deb66eb59f52c4bbe8b06d5a3e75fe3e0ee5997e5',
}
REPLAY=ROOT/'experiments/2026-10-03_input_contract/replay.py'
REPLAY_SHA='8bf9b302a539c55118976124d61cd99c0e644a3d29acd791590f0c187bba2e19'
CLIP=ROOT/'experiments/2026-10-01_autoloop/runner.py'
CLIP_SHA='1628dce4089efd67b3f6fa9bf6b749e90dc04183d8388b7ede8549a39448f9b6'


def freeze():
    target=HERE/'novelty_registry.json';data_path=HERE/'novelty_registry.npz'
    assert not target.exists() and not data_path.exists(),'Refusing to replace a frozen registry'
    assert not (HERE/'admission.json').exists() and not (HERE/'readout.json').exists()
    for path,digest in PINNED.items():assert sha(AB/path)==digest,path
    assert sha(REPLAY)==REPLAY_SHA and sha(CLIP)==CLIP_SHA
    old=read(AB/'novelty_registry.json');admission=read(AB/'admission.json')
    assert old['status']=='frozen_before_AB_admission_and_model_readout'
    assert not old['reserved_inputs_opened'] and not old['reserved_labels_opened']
    assert old['registry_data_path']==rel(AB/'novelty_registry.npz')
    assert old['registry_data_sha256']==PINNED['novelty_registry.npz']
    assert read(AB/'admitted_data/input_manifest.json')==admission
    assert admission['status']=='cloud_development_admission_frozen' and admission['registered_sessions']==48
    assert admission['admitted_sessions']==45 and admission['admission_frozen_before_model_scores']
    assert admission['inputs_path']==rel(AB/'admitted_data/inputs.npz')
    assert admission['inputs_sha256']==PINNED['admitted_data/inputs.npz']
    assert admission['capture_manifest_path']==rel(AB/'cloud_receipts/AB_development/development_capture/capture_manifest.json')
    assert admission['capture_manifest_sha256']==PINNED['cloud_receipts/AB_development/development_capture/capture_manifest.json']
    captures=read(ROOT/admission['capture_manifest_path'])
    assert len(captures['sessions'])==48 and len({row['id'] for row in captures['sessions']})==48
    with np.load(AB/'novelty_registry.npz',allow_pickle=False) as z:
        registry={key:z[key] for key in ['raw500','normalized','identities','capture_ids','pcap_sha256']}
    # Only already-observed AB development X is opened; historical and reserved inputs stay closed.
    spec=importlib.util.spec_from_file_location('AC_pinned_replay_clip',REPLAY)
    replay=importlib.util.module_from_spec(spec);spec.loader.exec_module(replay)
    with np.load(AB/'admitted_data/inputs.npz',allow_pickle=False) as z:raw=z['X']
    assert raw.dtype==np.int32 and raw.shape==(45,3,30)
    clipped=replay.runner.clip(raw)
    assert arrsha(raw,'<i4')==admission['raw500_array_sha256']
    assert arrsha(clipped,'<f4')==admission['normalized_array_sha256']
    raw_hashes=[arrsha(row,'<i4') for row in raw]
    clipped_hashes=[arrsha(row,'<f4') for row in clipped]
    assert raw_hashes==[row['raw500_tensor_sha256'] for row in admission['rows']]
    assert clipped_hashes==[row['normalized_input_sha256'] for row in admission['rows']]
    # Include all attempted IDs/PCAPs, including three technical failures.
    capture_ids=[row['id'] for row in captures['sessions']]
    pcaps=[row['hashes']['capture.pcap'] for row in captures['sessions'] if row.get('hashes',{}).get('capture.pcap')]
    identities=['native_capture|'+value for value in capture_ids]
    identities.extend('native_capture|'+row['id'] for row in admission['rows'])
    additions=dict(raw500=np.asarray(raw_hashes,dtype='S64'),normalized=np.asarray(clipped_hashes,dtype='S64'),
        identities=np.asarray(identities),capture_ids=np.asarray(capture_ids),pcap_sha256=np.asarray(pcaps,dtype='S64'))
    counts_before={key:len(value) for key,value in registry.items()}
    for key,value in additions.items():registry[key]=np.unique(np.concatenate([registry[key],value]))
    np.savez_compressed(data_path,**registry)
    sources={rel(AB/path):digest for path,digest in PINNED.items()}
    sources.update({rel(Path(__file__)):sha(Path(__file__)),rel(REPLAY):REPLAY_SHA,rel(CLIP):CLIP_SHA})
    result=dict(status='frozen_before_AC_admission_and_model_readout',frozen_utc=datetime.now(timezone.utc).isoformat(),
        registry_data_path=rel(data_path),registry_data_sha256=sha(data_path),
        unique_raw500=len(registry['raw500']),unique_normalized=len(registry['normalized']),
        unique_namespaced_ids=len(registry['identities']),prior_capture_ids=len(registry['capture_ids']),
        prior_pcap_hashes=len(registry['pcap_sha256']),fingerprint_contract=old['fingerprint_contract'],
        admission_order=old['admission_order'],within_batch_rule=old['within_batch_rule'],
        inherited_registry_path=rel(AB/'novelty_registry.json'),inherited_registry_sha256=PINNED['novelty_registry.json'],
        observed_input_scope=[dict(scope='AB frozen novelty registry',historical_inputs_reopened=False),
            dict(scope='AB observed development',registered_attempts=48,admitted_inputs=45,
                all_attempt_ids_and_available_pcaps=True,raw_and_official_clipped_hashes_verified=True)],
        id_only_scope=old['id_only_scope'],prior_native_metadata=[dict(path=rel(AB/'admission.json'),rows=45)],
        extension_counts={key:dict(before=counts_before[key],added_unique=len(value)-counts_before[key],after=len(value)) for key,value in registry.items()},
        sources_sha256=sources,reserved_inputs_opened=False,reserved_labels_opened=False,new_model_forwards=0,
        limitations=['Inherited AB frozen scope plus its actually observed 48 attempts and 45 admitted development inputs only.',
            'Exact equality excludes reuse conservatively; it does not establish global novelty or unseen pretraining.',
            'No historical broad audit, near-duplicate search, reserved input/label access, or prior admission change.'])
    target.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(json.dumps({key:result[key] for key in ['status','unique_raw500','unique_normalized','prior_capture_ids','prior_pcap_hashes']}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--freeze',action='store_true',required=True)
    parser.parse_args();freeze()

"""Build AE's capture-registration draft; no collection or model loading."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
from urllib.parse import urlsplit

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
rel=lambda p:str(Path(p).resolve().relative_to(ROOT))


def gate_freeze():
    summary_path=HERE/'runs/summary.json';summary=read(summary_path)
    training_plan=HERE/'training_plan.json'
    assert summary['status']=='all_three_TRAIN_gates_terminal'
    assert set(summary['seeds'])=={'42','43','44'}
    result=dict(summary_path=rel(summary_path),summary_sha256=sha(summary_path),
        training_plan_path=rel(training_plan),training_plan_sha256=sha(training_plan),seeds={})
    for seed in [42,43,44]:
        path=HERE/f'runs/seed{seed}/result.json';gate=path.parent/'gate.pt';row=read(path)
        assert row['status']=='terminal_gate_recorded' and row['seed']==seed
        assert summary['seeds'][str(seed)]['result_sha256']==sha(path)
        assert row['gate_sha256']==sha(gate)
        assert row['identity']['plan_sha256']==sha(training_plan)
        datetime.fromisoformat(row['completed_utc'])
        result['seeds'][str(seed)]=dict(result_path=rel(path),result_sha256=sha(path),
            gate_path=rel(gate),gate_sha256=sha(gate),completed_utc=row['completed_utc'])
    return result


def build(design_path,split):
    design=read(design_path);scope=HERE/split
    registry=scope/'novelty_registry.json';reg=read(registry);data=ROOT/reg['registry_data_path']
    assert reg['status']==f'frozen_before_AE_{split}_capture_and_admission'
    assert sha(data)==reg['registry_data_sha256']
    q=HERE.parent/'2026-10-04_known_endpoint_readiness/label_contract.py'
    spec=importlib.util.spec_from_file_location('AE_labels',q);labels=importlib.util.module_from_spec(spec);spec.loader.exec_module(labels)
    protocol=ROOT/'experiments/2026-10-03_input_contract/frozen_protocol.json'
    classes=read(protocol)['class_order'];rows=[]
    for original in design['allocation'][split]['sessions']:
        row=dict(original);row['host']=urlsplit(row['url']).hostname
        row['label_evidence']=labels.resolve(row['host'])
        row['expected_class_index']=classes.index(row['service']) if row['known'] else -1
        if row['known']:
            assert row['label_evidence']['status']=='unique_explicit_service'
            assert row['label_evidence']['resolved_tag']==row['service']
        else:assert not any(x in classes for x in row['label_evidence']['raw_candidates'])
        rows.append(row)
    assert len(rows)==24 and sum(x['known'] for x in rows)==12
    source_paths=[HERE/name for name in ['prepare_capture_plan.py','prepare_novelty_registry.py','run_cloud_sessions.py','build_colab_transfer.py']]
    source_paths += [q,protocol,ROOT/'research/2026-09-22_plan_support/data/servicemap.csv',
        HERE.parent/'2026-10-04_independent_environment_development/run_cloud_development.py',
        HERE.parent/'2026-10-04_independent_environment_development/controller_deadline.cjs',
        HERE.parent/'2026-10-04_independent_environment_probe/prepare_cloud_preflight.py']
    result=dict(status=f'draft_before_AE_{split}_capture',created_utc=datetime.now(timezone.utc).isoformat(),
        stage=design['stage'],split=split,design_path=rel(design_path),design_sha256=sha(design_path),
        cohort_role='TRAIN_gate_coverage' if split=='training' else 'prospective_development_after_all_three_gates_frozen',
        label_contract_version=labels.VERSION,sessions=rows,
        novelty_registry_sources_sha256={rel(p):sha(p) for p in [registry,data]},
        sources_sha256={rel(p):sha(p) for p in source_paths},
        gate_freeze=gate_freeze() if split=='development' else None,
        model_inference_permitted=False,new_model_forwards=0,collection_attempts=0,
        collection=dict(design['collection']),registered_sessions=24,
        registration_note='Parent must bind final registered design, set registered status/UTC, and save capture_plan.json before transfer/execution.')
    target=scope/'capture_plan.draft.json'
    with target.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(dict(path=rel(target),sha256=sha(target),sessions=24,known=12,outside=12,split=split)))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--design',type=Path,default=HERE/'design.json')
    p.add_argument('--split',choices=['training','development'],required=True);a=p.parse_args();build(a.design.resolve(),a.split)

"""Join 47 admitted sessions and one score-blind registered protocol replacement."""
from pathlib import Path
from datetime import datetime, timezone
from collections import Counter
import json
import hashlib
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
read = lambda p: json.loads(Path(p).read_text())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    planpath = HERE/'development_replacement/cohort_plan.json'
    plan = read(planpath)
    assert plan['model_outputs_opened'] is False and plan['decision_guards_unchanged']
    assert plan['registered_capture_sessions'] == 49 and plan['expected_admitted_sessions'] == 48
    assert not (HERE/'readout.json').exists() and not (HERE/'evaluation').exists()
    failed, = plan['excluded_capture_ids']
    sources = {str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__), planpath]}
    xs, ys, rows, sessions, excluded, receipts = [], [], [], [], [], []
    for name, expected in [('development',47), ('development_replacement',1)]:
        folder = HERE/name
        path = folder/'input_manifest.json'
        d = read(path)
        assert d['status'] == 'complete' and d['capture_status'] == 'capture_complete'
        assert d['all_registered_sessions_captured'] and d['input_count'] == expected
        assert not d['inference_performed'] and d['new_fits'] == 0
        assert sha(folder/'inputs.npz') == d['inputs_sha256']
        for rel, digest in d['source_sha256'].items():
            assert sha(ROOT/rel) == digest, rel
            assert rel not in sources or sources[rel] == digest
            sources[rel] = digest
        sources[str(path.relative_to(ROOT))] = sha(path)
        sources[str((folder/'inputs.npz').relative_to(ROOT))] = d['inputs_sha256']
        with np.load(folder/'inputs.npz',allow_pickle=False) as z:
            xs.append(z['X']);ys.append(z['y'])
        if name == 'development':
            assert sha(path) == plan['original_manifest_sha256']
            assert len(d['excluded']) == 1 and d['excluded'][0]['capture_id'] == failed
        else:
            assert d['rows'][0]['capture_id'] == failed+'_protocol_replacement' and not d['excluded']
            assert d['class_order'] == classes
        classes = d['class_order']
        rows.extend(d['rows']);sessions.extend(d['sessions']);excluded.extend(d['excluded'])
        receipts.append({'plan':str((folder/'plan.json').relative_to(ROOT)), 'capture_manifest':str((folder/'captures/manifest.json').relative_to(ROOT))})
    X,y = np.concatenate(xs),np.concatenate(ys)
    assert X.dtype == np.int32 and X.shape == (48,3,30)
    assert np.array_equal(y,[row['y'] for row in rows]) and sum(y>=0)==sum(y<0)==24
    assert len({row['id']for row in rows})==len({row['capture_id']for row in rows})==48
    cases = {c['id']:c for c in plan['sessions']}
    assert set(cases)-{failed} == {r['capture_id'] for r in rows}
    assert all(r['split']=='development' and r['role']=='main_document' for r in rows)
    assert set(Counter((r['service'],cases[r['capture_id']]['mode'])for r in rows).values())=={3}
    out=HERE/'admitted_development';out.mkdir(exist_ok=False)
    np.savez_compressed(out/'inputs.npz',X=X,y=y)
    result=dict(status='complete',completed_utc=datetime.now(timezone.utc).isoformat(),class_order=classes,
        inputs_sha256=sha(out/'inputs.npz'),input_count=48,capture_sessions=49,registered_sessions=49,
        admitted_capture_sessions=48,all_registered_sessions_captured=True,capture_status='capture_complete',
        plan_sha256=sha(planpath),rows=rows,sessions=sessions,excluded=excluded,source_sha256=sources,
        capture_receipts=receipts,new_fits=0,inference_performed=False,
        counts_by_split={'development':48},counts_by_endpoint=dict(Counter(r['service']for r in rows)),
        replacement=plan,limitations=['One score-blind same-condition replacement after protocol exclusion; original failure retained.',
            'Cohort excludes migration/ambiguous-tuple sessions and does not validate migration handling.',
            'Same physical host/network and close collection window; fresh development, not final test.'])
    (out/'input_manifest.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'status':'complete','attempted_sessions':49,'admitted':48,'excluded':1,'new_fits':0,'inference_performed':False}))


if __name__=='__main__':main()

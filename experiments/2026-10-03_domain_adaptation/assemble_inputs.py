"""Join the original admitted sessions with the one registered quality replacement."""
from pathlib import Path
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import numpy as np
from train_pilot import leakage_check, r

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    out = HERE/'admitted_data'
    out.mkdir(exist_ok=False)
    rows, sessions, excluded, arrays, labels = [], [], [], [], []
    sources = {str(Path(__file__).relative_to(ROOT)):sha(Path(__file__))}
    for name in ['development','prefix_replacement']:
        base = HERE/name
        manifest_path = base/'input_manifest.json'
        d = json.loads(manifest_path.read_text())
        assert d['status'] == 'complete' and d['capture_status'] == 'capture_complete'
        assert sha(base/'inputs.npz') == d['inputs_sha256']
        for relative,digest in d['source_sha256'].items():
            assert sha(ROOT/relative) == digest, relative
            assert relative not in sources or sources[relative] == digest
            sources[relative] = digest
        sources[str(manifest_path.relative_to(ROOT))] = sha(manifest_path)
        sources[str((base/'inputs.npz').relative_to(ROOT))] = d['inputs_sha256']
        with np.load(base/'inputs.npz',allow_pickle=False) as a:
            arrays.append(a['X']); labels.append(a['y'])
        if name == 'prefix_replacement':
            assert len(d['rows']) == 1 and d['rows'][0]['capture_id'] == 'train_snapchat_2_prefix_replacement'
        rows.extend(d['rows']); sessions.extend(d['sessions']); excluded.extend(d['excluded'])
    X,y = np.concatenate(arrays),np.concatenate(labels)
    assert X.shape == (33,3,30) and np.array_equal(y,[x['y'] for x in rows])
    assert len({x['id'] for x in rows}) == len(rows)
    classes = d['class_order']
    for service in ['youtube','instagram','spotify','snapchat']:
        assert len({x['capture_id'] for x in rows if x['split']=='train' and x['service']==service}) == 4
        assert len({x['capture_id'] for x in rows if x['split']=='development' and x['service']==service}) == 2
    check = leakage_check(X,r.runner.clip(X),rows)
    np.savez_compressed(out/'inputs.npz',X=X,y=y)
    result = dict(status='complete',completed_utc=datetime.now(timezone.utc).isoformat(),class_order=classes,
        inputs_sha256=sha(out/'inputs.npz'),input_count=len(rows),registered_sessions=31,
        admitted_capture_sessions=len({x['capture_id'] for x in rows}),
        counts_by_split=dict(Counter(x['split'] for x in rows)),counts_by_endpoint=dict(Counter(x['service'] for x in rows)),
        rows=rows,sessions=sessions,excluded=excluded,source_sha256=sources,split_check=check,
        new_fits=0,inference_performed=False,
        replacement='Original train_snapchat_2 first-prefix timestamp disorder excluded; one registered new training session admitted. No model outcomes used.',
        limitations=d['limitations']+['One physical network and collection window; sessions are disjoint but not independent network environments.'])
    (out/'input_manifest.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ['status','input_count','admitted_capture_sessions','counts_by_split','counts_by_endpoint']}))


if __name__=='__main__': main()

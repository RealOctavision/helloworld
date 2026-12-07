from pathlib import Path
import json
import numpy as np
from server import Replay,HERE
r=Replay();source=r.source();events=0;rows=[]
with np.load(HERE/'examples.npz') as z:expected={k:z[k] for k in ['expected_e','expected_f','expected_g']}
for f in source['flows']:
    for j,p in enumerate(f['packets']):
        ans=r.process(dict(id=f['id'],kind='packet',seq=j,packet=p));events+=1
        assert 'truth' not in ans and 'final' not in ans and 'selected' not in ans
    ans=r.process(dict(id=f['id'],kind='end',stats=f['stats']));st=r.states[f['id']]
    assert [st[k] for k in ['early','final','selected']]==[int(expected[k][f['id']]) for k in ['expected_e','expected_f','expected_g']]
    assert ans['selected_correct']==(st['selected']==int(r.y[f['id']]))
    try:r.process(dict(id=f['id'],kind='end',stats=f['stats']));raise AssertionError('duplicate accepted')
    except ValueError:pass
    rows.append(ans)
record=dict(status='passed',flows=len(rows),packet_events=events,exact_validation_prediction_match=True,truth_hidden_until_record_end=True,duplicate_end_rejected=True,rows=rows)
(HERE/'verification.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n');print('REPLAY_VERIFIED',len(rows),events)

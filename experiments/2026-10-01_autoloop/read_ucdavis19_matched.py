"""Join completed matched-cohort controls without choosing or fitting a model."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

root=Path(__file__).parent/'current_runtime_results';rows=[];sources={}
with np.load(root/'ucdavis19_matched_dates/split.npz',allow_pickle=False) as a:reference=dict(a)
val=reference['validation'];assert np.array_equal(np.bincount(reference['y'][val],minlength=5),[128]*5)
for stage in ['ucdavis19_matched_dates','ucdavis19_random_control','ucdavis19_teacher_lineage']:
    folder=root/stage;summary=json.loads((folder/'summary.json').read_text());assert summary['status']=='stage_complete'
    sources[stage]=hashlib.file_digest((folder/'summary.json').open('rb'),'sha256').hexdigest()
    with np.load(folder/'split.npz',allow_pickle=False) as a:
        for key in ['id','y','validation','same_dates','different_dates']:np.testing.assert_array_equal(a[key],reference[key])
    for row in summary['rows']:
        name=row['training_dates'] if stage=='ucdavis19_random_control' else row['representation']+'_'+row['training_dates']
        path=folder/name/'predictions.npz';assert hashlib.file_digest(path.open('rb'),'sha256').hexdigest()==row['artifacts']['predictions.npz']
        with np.load(path,allow_pickle=False) as a:
            np.testing.assert_array_equal(a['id'],reference['id'][val]);np.testing.assert_array_equal(a['y'],reference['y'][val])
            assert len(a['pred'])==640
        rows.append(dict(representation=row['representation'],training_dates=row['training_dates'],macro_f1=row['metrics']['macro_f1'],
            accuracy=row['metrics']['accuracy'],search_recall=row['metrics']['recall'][3],evaluation_rows=640))
readout=dict(rows=rows,source_sha256=sources,driver_sha256=hashlib.file_digest(Path(__file__).open('rb'),'sha256').hexdigest(),
    interpretation='All sixteen rows use identical balanced640-row evaluation IDs and identical two640-row training cohorts. No evaluation input occurs in either training arm. Random CNN is frozen, not trained from scratch. Existing teacher checkpoints were selected at differing epochs under original February validation; lineage differences are diagnostic rather than isolated causal effects.',
    decision='Frozen public features lead the observed different-date five-class diagnostic; finalteacher leads earlier full human1s probe. Do not choose a universal winner across tasks. Next fit a frozen-public head on the original20-class project task before considering new pretraining or representation-preserving fine-tuning.')
out=root/'ucdavis19_teacher_lineage';(out/'readout.json').write_text(json.dumps(readout,indent=2))
with (out/'comparison.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
for row in rows:print(json.dumps(row))

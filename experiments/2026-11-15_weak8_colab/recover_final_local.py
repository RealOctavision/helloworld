"""Restore frozen aliases from already verified phase backups; no fitting."""
from pathlib import Path
import hashlib,json,shutil
H=Path(__file__).resolve().parent
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
frozen=json.loads((H/'frozen.json').read_text());rows=[]
for track,r in frozen['models'].items():
    pairs=[(H/'runs'/f'{r["cnn"]}_{r["arm"]}'/'model.pt',H/'assets'/f'{r["cnn"]}_{r["arm"]}.pt',r['cnn_sha256'])]
    if r['tree_weight']:
        pairs.append((H/'runs'/r['tree_cache']/'model.ubj',H/'runs'/r['run']/'model.ubj',r['model_sha256']))
    for src,dst,expected in pairs:
        assert sha(src)==expected, str(src)
        if dst.exists():assert sha(dst)==expected
        else:
            dst.parent.mkdir(exist_ok=True,parents=True);shutil.copy2(src,dst)
        assert sha(dst)==expected
        rows.append(dict(track=track,source=str(src.relative_to(H)),destination=str(dst.relative_to(H)),sha256=expected))
    assert sha(H/r['bias_file'])==r['bias_sha256']
for name,digest in frozen['source_sha256'].items():assert sha(H/name)==digest,name
out=dict(frozen_sha256=sha(H/'frozen.json'),all_selected_models_and_biases_recovered=True,artifacts=rows,complete_evaluation_cohorts=['confirmation','natural_confirmation'],interrupted_cohort='reference',note='Colab session disappeared after primary and novel-pattern evaluations were recovered. Restore byte-identical aliases from earlier phase archives; no retraining or tuning.')
(H/'recovery_manifest.json').write_text(json.dumps(out,indent=2)+'\n')
print('FROZEN_MODELS_RECOVERED',len(rows),flush=True)

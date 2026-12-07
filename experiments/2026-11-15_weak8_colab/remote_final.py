"""Finish selection and fixed evaluations, with phase-by-phase recovery files."""
from pathlib import Path
import sys,time,subprocess,tarfile,json,hashlib
import numpy as np
H=Path('/content/weak8')
def run(args):
    p=subprocess.Popen([sys.executable,'-u']+args,cwd=H,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
    for line in p.stdout:print(line,end='',flush=True)
    if p.wait():raise RuntimeError(str(args)+' failed')
def archive(name,paths):
    tmp=H/(name+'.partial')
    with tarfile.open(tmp,'w:gz',compresslevel=1) as t:
        for path in paths:
            if (H/path).exists():t.add(H/path,arcname=path)
    if tmp.stat().st_size>60*1024**2:
        parts=[]
        with tmp.open('rb') as f:
            while chunk:=f.read(16*1024**2):
                pn=name+f'.part{len(parts):03d}';(H/pn).write_bytes(chunk);parts.append(dict(name=pn,sha256=hashlib.sha256(chunk).hexdigest()))
        (H/(name+'.parts.json')).write_text(json.dumps(dict(parts=parts,sha256=hashlib.file_digest(tmp.open('rb'),'sha256').hexdigest()),indent=2)+'\n')
    tmp.replace(H/name);print('FINAL_BACKUP',name,hashlib.file_digest((H/name).open('rb'),'sha256').hexdigest(),flush=True)
start=time.monotonic()
while not ((H/'legacy_ready.json').exists() and (H/'selection_ready.json').exists() and all((H/'runs'/f'cat_{kind}_{arm}_d8_r600/complete.json').exists() for arm in ['no_ipt','with_ipt'] for kind in ['numeric','categorical'])):
    if time.monotonic()-start>7200:raise TimeoutError('Predecessor incomplete; inspect logs')
    time.sleep(15)
if not (H/'sample_coverage.json').exists():run(['sample_coverage.py'])
if not (H/'visible_metadata.tar.gz').exists():run(['remote_visible.py'])
if not (H/'context_metadata.tar.gz').exists():run(['remote_context.py'])
if not (H/'events_experiments.tar.gz').exists():run(['remote_events.py'])
with tarfile.open(H/'legacy_selection.tar.gz') as t:t.extractall(H,filter='data')
run(['legacy_eval.py','selection'])
if not (H/'frozen.json').exists():run(['final_evaluate.py','select'])
archive('frozen_outputs.tar.gz',['frozen.json','shortlists','full_candidates','legacy/selection','sample_coverage.json','sample_coverage.py'])
run(['final_evaluate.py','confirmation'])
archive('confirmation_outputs.tar.gz',['frozen.json','evaluation/confirmation'])
run(['legacy_eval.py','confirmation'])
archive('legacy_confirmation_outputs.tar.gz',['legacy/confirmation'])
run(['final_evaluate.py','natural_confirmation'])
run(['legacy_eval.py','natural_confirmation'])
archive('natural_confirmation_outputs.tar.gz',['evaluation/natural_confirmation','legacy/natural_confirmation','natural_confirmation_manifest.json','data/natural_confirmation/manifest.json','data/natural_confirmation/y.npy','data/natural_confirmation/month.npy','data/natural_confirmation/day.npy','data/natural_confirmation/id.npy'])
assert (H/'data/reference/manifest.json').exists()
run(['final_evaluate.py','reference'])
archive('reference_outputs.tar.gz',['evaluation/reference'])
np.savez_compressed(H/'reference_input_sample.npz',**{k:np.load(H/'data/reference'/f'{k}.npy',mmap_mode='r')[:4096] for k in ['X','s','q','id']})
frozen=json.loads((H/'frozen.json').read_text());paths={'frozen.json','features.py','core.py','context_model.py','categorical.py','experiment.py','prepare.py','final_evaluate.py','fit_bias.py','gated_fusion.py','assets/classes_manifest.json','augmentation_manifest.json','natural_confirmation_manifest.json','visible_fields.json','reference_input_sample.npz','data/train_augmented/id.npy','data/train_augmented/y.npy','data/train_augmented/month.npy','data/train_augmented/day.npy'}
for r in frozen['models'].values():
    paths.update([r['bias_file'],f'assets/{r["cnn"]}_{r["arm"]}.pt'])
    if r['tree_weight']:paths.add(f'runs/{r["run"]}/'+('model.cbm' if r['learner']=='catboost' else 'model.ubj'))
archive('final_model_files.tar.gz',sorted(paths))
print('FINAL_EVALUATION_COMPLETE',flush=True)

from pathlib import Path
import hashlib,json,shutil,subprocess,sys,zipfile
root=Path('/content/quic_autoloop_20261001');out=root/'cross_period_quic22'
state=out/'pipeline_queue.json';prior=json.loads(state.read_text())
assert prior['status']=='failed' and not Path('/proc/'+str(prior['pid'])).exists()
archive=Path('/content/quic22_validation_predictions_restore.zip')
assert hashlib.file_digest(archive.open('rb'),'sha256').hexdigest()=='95534d4f4913cd7a562d081eb144b344673c84612bbc01c8b504721d78647460'
refs=json.loads((out/'references.json').read_text());restored=[]
with zipfile.ZipFile(archive) as z:
    expected_members={str(Path(m['run_dir']).relative_to(root)/'validation_predictions.npz'):m['validation_predictions_sha256'] for m in refs['models']}
    assert set(z.namelist())==set(expected_members)
    for rel,sha in expected_members.items():
        data=z.read(rel);assert hashlib.sha256(data).hexdigest()==sha
        path=root/rel
        if path.exists():assert hashlib.file_digest(path.open('rb'),'sha256').hexdigest()==sha
        else:path.write_bytes(data)
        restored.append(dict(path=rel,sha256=sha))
print('VALIDATION_PREDICTIONS_VERIFIED',len(restored),flush=True)
source=Path('/content/validation.npz')
target=root/'scaled_size_mixture/seed42/mix25/validation.npz'
expected='4b271a7d9f62b0439094f1a1fd889bf37d0aef93a735054fd7a24b31f1c2e844'
assert hashlib.file_digest(source.open('rb'),'sha256').hexdigest()==expected
if target.exists():assert hashlib.file_digest(target.open('rb'),'sha256').hexdigest()==expected
else:shutil.copyfile(source,target)
assert hashlib.file_digest(target.open('rb'),'sha256').hexdigest()==expected
receipt=dict(status='restored',path=str(target.relative_to(root)),sha256=expected,
    reason='Original runtime restore bundle omitted teacher raw validation; recovered byte-identical original local validation. No cohort, checkpoint, source, or threshold change.',previous_queue=prior,validation_predictions=restored)
(out/'validation_recovery.json').write_text(json.dumps(receipt,indent=2))
print('TEACHER_VALIDATION_RESTORED',expected,flush=True)
process=subprocess.Popen([sys.executable,'-u',str(root/'code/run_quic22_week47.py'),'--root',str(root)],cwd=root/'code',stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
state.write_text(json.dumps(dict(status='running',stage='run_quic22_week47.py',pid=process.pid)))
print('QUIC22_EVALUATION_RESTARTED',process.pid,flush=True)
with (out/'evaluation_recovery.log').open('a') as log:
    for line in process.stdout:print(line,end='',flush=True);log.write(line);log.flush()
code=process.wait();state.write_text(json.dumps(dict(status='stage_complete' if code==0 else 'failed',stage='run_quic22_week47.py',pid=process.pid,exit_code=code)))
assert code==0,'Evaluation failed'
assert json.loads((out/'summary.json').read_text())['status']=='stage_complete'
print('QUIC22_RECOVERY_COMPLETE',flush=True)

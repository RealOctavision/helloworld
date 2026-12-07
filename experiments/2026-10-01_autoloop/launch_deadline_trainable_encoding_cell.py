import pathlib,json,hashlib,gzip,base64,subprocess,sys
root=pathlib.Path('/content/quic_autoloop_20261001')
sys.path.insert(0,str(root/'code'));import runner
state=root/'deadline_trainable_encoding_queue.json'
if state.exists():
    prior=json.loads(state.read_text())
    if prior['status']=='running':assert not pathlib.Path('/proc/'+str(prior['pid'])).exists(),'Existing worker alive'
script=root/'code/run_deadline_trainable_encoding.py'
process=subprocess.Popen([sys.executable,'-u',str(script),'--root',str(root)],cwd=root/'code',stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
runner.atomic_json(state,dict(status='running',pid=process.pid,driver_sha256=hashlib.sha256(script.read_bytes()).hexdigest()))
print('TRAINABLE_ENCODING_STARTED',process.pid,flush=True)
with (root/'deadline_trainable_encoding.log').open('a') as stream:
    for line in process.stdout:print(line,end='',flush=True);stream.write(line);stream.flush()
exit_code=process.wait();runner.atomic_json(state,dict(status='stage_complete' if exit_code==0 else 'failed',pid=process.pid,exit_code=exit_code))
assert exit_code==0,'Trainable lookup experiment failed; inspect log'
report=root/'deadline_trainable_encoding';assert json.loads((report/'summary.json').read_text())['status']=='stage_complete'
records={str(p.relative_to(root)):p.read_text() for pattern in ['*.json','*.csv'] for p in report.rglob(pattern)}
for name in ['student_trainable_encoding.py','run_deadline_trainable_encoding.py']:records['code/'+name]=(root/'code'/name).read_text()
records['trainable_runtime_environment.json']=(root/'trainable_runtime_environment.json').read_text()
metadata=gzip.compress(json.dumps(records,ensure_ascii=False).encode())
print('TRAINABLE_ENCODING_METADATA_BEGIN')
print(json.dumps(dict(files=len(records),bytes=len(metadata),sha256=hashlib.sha256(metadata).hexdigest())))
print(base64.b64encode(metadata).decode())
print('TRAINABLE_ENCODING_METADATA_END')

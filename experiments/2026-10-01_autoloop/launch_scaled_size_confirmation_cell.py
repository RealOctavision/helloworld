import pathlib,hashlib,json,subprocess,sys,time,base64,gzip,datetime
root=pathlib.Path('/content/quic_autoloop_20261001')
script=root/'code/run_scaled_size_mixture.py'
expected_sha='0df636050b876b3da7c419560a53b626dc4d616945ba925499f123b45bb488e8'
assert hashlib.sha256(script.read_bytes()).hexdigest()==expected_sha
assert json.loads((root/'scaled_size_mixture/seed42/summary.json').read_text())['status']=='stage_complete'
assert json.loads((root/'student_monthly_confirmation/summary.json').read_text())['status']=='stage_complete'
sys.path.insert(0,str(root/'code'))
import runner,torch
assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
state=root/'scaled_size_confirmation_queue.json'
if state.exists():
    prior=json.loads(state.read_text())
    if prior['status']=='running':
        assert not pathlib.Path('/proc/'+str(prior['pid'])).exists(),'Existing confirmation worker is alive'
print('SCALED_SIZE_CONFIRMATION_RUNTIME',torch.cuda.get_device_name(0),flush=True)
for seed in [43,44]:
    log=root/f'scaled_size_seed{seed}.log'
    offset=log.stat().st_size if log.exists() else 0
    with log.open('a') as stream:
        confirm_process=subprocess.Popen([sys.executable,'-u',str(script),'--root',str(root),'--seed',str(seed)],
            cwd=root/'code',stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
    runner.atomic_json(state,dict(status='running',seed=seed,pid=confirm_process.pid,driver_sha256=expected_sha))
    print('SCALED_SIZE_CONFIRMATION_STARTED',seed,confirm_process.pid,flush=True)
    while confirm_process.poll() is None:
        time.sleep(20)
        with log.open() as stream:
            stream.seek(offset)
            fresh=stream.read()
            offset=stream.tell()
        if fresh:
            print(fresh,end='',flush=True)
    exit_code=confirm_process.wait()
    assert exit_code==0,log.read_text()[-5000:]
    summary=json.loads((root/f'scaled_size_mixture/seed{seed}/summary.json').read_text())
    assert summary['status']=='stage_complete'
    print('SCALED_SIZE_SEED_COMPLETE',seed,json.dumps(summary['gain_pp']),flush=True)
runner.atomic_json(state,dict(status='stage_complete',seeds=[43,44],exit_code=0,driver_sha256=expected_sha))
records={str(p.relative_to(root)):p.read_text() for p in sorted((root/'scaled_size_mixture').rglob('*'))
         if p.is_file() and p.suffix in ['.json','.csv']}
records['scaled_size_confirmation_queue.json']=state.read_text()
blob=gzip.compress(json.dumps(records,ensure_ascii=False).encode())
print('SCALED_SIZE_CONFIRMATION_METADATA_BEGIN')
print(json.dumps(dict(files=len(records),bytes=len(blob),sha256=hashlib.sha256(blob).hexdigest())))
print(base64.b64encode(blob).decode())
print('SCALED_SIZE_CONFIRMATION_METADATA_END')
print('SCALED_SIZE_CONFIRMATION_QUEUE_COMPLETE',flush=True)

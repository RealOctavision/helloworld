import pathlib, hashlib, json, subprocess, sys, base64, gzip
root = pathlib.Path('/content/quic_autoloop_20261001')
script = root/'code/run_robust_teacher_distillation.py'
expected_sha = '1d8098d77b3a9a377651d159e65648e10eb7848f395c952b09a67f67dfb72497'
assert hashlib.sha256(script.read_bytes()).hexdigest() == expected_sha
assert json.loads((root/'robust_teacher_distillation/seed42/summary.json').read_text())['status'] == 'stage_complete'
assert json.loads((root/'february_holdout/evaluation_status.json').read_text())['status'] == 'observed'
sys.path.insert(0, str(root/'code'))
import runner
state = root/'robust_student_confirmation_queue.json'
if state.exists():
    prior = json.loads(state.read_text())
    if prior['status'] == 'running':
        assert not pathlib.Path('/proc/'+str(prior['pid'])).exists(), 'Existing worker is alive'
print('ROBUST_STUDENT_CONFIRMATION_SCOPE: unchanged recipe on seeds43/44; no new reserve evaluation', flush=True)
for seed in [43, 44]:
    process = subprocess.Popen([sys.executable, '-u', str(script), '--root', str(root), '--seed', str(seed)],
        cwd=root/'code', stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    runner.atomic_json(state, dict(status='running', seed=seed, pid=process.pid, driver_sha256=expected_sha))
    print('ROBUST_STUDENT_CONFIRMATION_STARTED', seed, process.pid, flush=True)
    with (root/f'robust_student_seed{seed}.log').open('a') as stream:
        for line in process.stdout:
            stream.write(line)
            print(line, end='', flush=True)
    exit_code = process.wait()
    assert exit_code == 0, f'Seed{seed} failed; inspect log'
    assert json.loads((root/f'robust_teacher_distillation/seed{seed}/summary.json').read_text())['status'] == 'stage_complete'
runner.atomic_json(state, dict(status='stage_complete', seeds=[43, 44], exit_code=0, driver_sha256=expected_sha))
records = {str(p.relative_to(root)): p.read_text() for p in (root/'robust_teacher_distillation').rglob('*.json')}
for seed in [43, 44]:
    summary = json.loads((root/f'robust_teacher_distillation/seed{seed}/summary.json').read_text())
    for row in summary['rows']:
        for p in pathlib.Path(row['run_dir']).rglob('*'):
            if p.is_file() and p.suffix in ['.json', '.csv']:
                records[str(p.relative_to(root))] = p.read_text()
records['robust_student_confirmation_queue.json'] = state.read_text()
blob = gzip.compress(json.dumps(records, ensure_ascii=False).encode())
print('ROBUST_STUDENT_CONFIRMATION_METADATA_BEGIN')
print(json.dumps(dict(files=len(records), bytes=len(blob), sha256=hashlib.sha256(blob).hexdigest())))
print(base64.b64encode(blob).decode())
print('ROBUST_STUDENT_CONFIRMATION_METADATA_END')

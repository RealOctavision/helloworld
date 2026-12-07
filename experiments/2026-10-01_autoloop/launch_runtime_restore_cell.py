import sys, subprocess, pathlib, json, hashlib, zipfile, time, datetime
import torch
loop_root = pathlib.Path('/content/quic_autoloop_20261001')
assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
if globals().get('runtime_resume_process') is not None:
    assert runtime_resume_process.poll() is not None, 'Recovery already running'
queue_path = loop_root / 'runtime_resume_queue.json'
if queue_path.exists():
    previous = json.loads(queue_path.read_text())
    owner = pathlib.Path('/proc') / str(previous.get('owner_pid', -1))
    assert not owner.exists() or owner.joinpath('stat').read_text().split()[2] == 'Z', 'Recovery owner is still alive'
bundle = pathlib.Path('/content/runtime_restore_active.zip')
for attempt in range(60):
    uploaded = bundle.stat().st_size if bundle.exists() else 0
    if uploaded == 173115013:
        break
    print('RESTORE_UPLOAD_BYTES', uploaded, '/', 173115013, flush=True)
    assert uploaded < 173115013, 'Unexpected upload size'
    time.sleep(10)
assert bundle.stat().st_size == 173115013, 'Upload is incomplete'
assert hashlib.file_digest(bundle.open('rb'), 'sha256').hexdigest() == '70de3072471a7ba67d94442fd2935f37710b219047853ffbce2f47ba580c66ec'
if not (loop_root / 'expanded/data_manifest.json').exists():
    with zipfile.ZipFile(bundle) as archive:
        assert len(archive.namelist()) == len(set(archive.namelist()))
        assert all(not pathlib.PurePosixPath(n).is_absolute() and '..' not in pathlib.PurePosixPath(n).parts for n in archive.namelist())
        archive.extractall(loop_root)
    print('VERIFIED_AND_RESTORED', bundle.name, flush=True)
code = loop_root / 'code'
environment = dict(torch=torch.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                   gpu=torch.cuda.get_device_name(0), python=sys.version)
(loop_root / 'runtime_resume_environment.json').write_text(json.dumps(environment, indent=2))
print('RUNTIME_ENVIRONMENT', json.dumps(environment), flush=True)
# Keep the Colab execution active while its child processes compute. VM loss can still occur.
for script, queue_name, log_name in [('resume_runtime.py', 'runtime_resume_queue.json', 'runtime_resume.log'),
                                    ('run_size_augmentation.py', 'size_augmentation_queue.json', 'size_augmentation.log')]:
    state_path, log_path = loop_root / queue_name, loop_root / log_name
    with log_path.open('a') as stream:
        research_stage_process = subprocess.Popen([sys.executable, '-u', str(code / script), '--root', str(loop_root)],
            stdout=stream, stderr=subprocess.STDOUT, start_new_session=True, cwd=code)
    if script == 'resume_runtime.py':
        runtime_resume_process = research_stage_process
    else:
        state_path.write_text(json.dumps(dict(status='running', pid=research_stage_process.pid, script=script)))
    print('RESEARCH_STAGE_STARTED', script, research_stage_process.pid, flush=True)
    last_tail = None
    while research_stage_process.poll() is None:
        time.sleep(20)
        state = json.loads(state_path.read_text()) if state_path.exists() else dict(status='starting')
        current_log = pathlib.Path(state.get('log', log_path))
        tail = current_log.read_text()[-1400:] if current_log.exists() else ''
        print('RESEARCH_ACTIVE_KST', datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=9))).isoformat(),
              script, 'PID', research_stage_process.pid, 'STATUS', json.dumps(state), flush=True)
        if tail != last_tail:
            print('NEW_LOG_TAIL', tail, flush=True)
            last_tail = tail
    exit_code = research_stage_process.wait()
    if script == 'run_size_augmentation.py':
        state_path.write_text(json.dumps(dict(status='stage_complete' if exit_code == 0 else 'failed',
                                             pid=research_stage_process.pid, script=script, exit_code=exit_code)))
    print('RESEARCH_STAGE_EXIT', script, exit_code, flush=True)
    if exit_code:
        print('FAILURE_LOG', log_path.read_text()[-3000:], flush=True)
        raise RuntimeError(f'{script} failed: {exit_code}')
    assert json.loads(state_path.read_text())['status'] == 'stage_complete'
print('RECOVERY_AND_SIZE_PROBE_COMPLETE', flush=True)

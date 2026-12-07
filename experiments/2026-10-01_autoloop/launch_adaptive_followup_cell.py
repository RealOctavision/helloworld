assert not globals().get('adaptive_thread') or not adaptive_thread.is_alive(), 'Adaptive worker already queued'
for name, sha, destination in [
    ('adaptive_followup_code.zip', '9b919226b38ac7c22d0569ca83ed4cf3e6372d398a8603203ba02d89dab37108', loop_root),
    ('temporal_sampling.zip', 'b3723ddcf4614fe2cd2d260fa1fcf9e80ef8da56a5fe160ac081ac8f3e521857', loop_root / 'temporal_sampling'),
]:
    archive_path = pathlib.Path('/content') / name
    assert hashlib.file_digest(archive_path.open('rb'), 'sha256').hexdigest() == sha, name
    with zipfile.ZipFile(archive_path) as archive:
        assert all(not pathlib.PurePosixPath(n).is_absolute() and '..' not in pathlib.PurePosixPath(n).parts for n in archive.namelist())
        archive.extractall(destination)
    print('VERIFIED_AND_EXTRACTED', name, flush=True)
adaptive_state = loop_root / 'adaptive_followup_queue.json'
adaptive_state.write_text(json.dumps(dict(status='waiting_for_scale_confirmation')))
adaptive_process = None

def adaptive_after_scale():
    global adaptive_process
    recovery_thread.join()
    previous = json.loads(scale_state.read_text())
    if previous['status'] != 'scale_confirmation_complete':
        adaptive_state.write_text(json.dumps(dict(status='upstream_incomplete', upstream=previous)))
        return
    for label, script in [('temporal_sampling', 'run_temporal_sampling.py'), ('longer_pretraining', 'run_pretrain_followup.py')]:
        with (loop_root / (label + '.log')).open('a') as stream:
            adaptive_process = subprocess.Popen([sys.executable, '-u', str(code / script), '--root', str(loop_root)],
                stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        adaptive_state.write_text(json.dumps(dict(status='running', stage=label, pid=adaptive_process.pid, script=script)))
        exit_code = adaptive_process.wait()
        adaptive_state.write_text(json.dumps(dict(status=label + '_complete' if exit_code == 0 else 'failed',
            stage=label, pid=adaptive_process.pid, script=script, exit_code=exit_code)))
        if exit_code:
            return
adaptive_thread = threading.Thread(target=adaptive_after_scale, name='research-temporal-and-longer-pretraining', daemon=True)
adaptive_thread.start()
print('TEMPORAL_DATA_AND_LONGER_PRETRAINING_QUEUED', adaptive_state.read_text())

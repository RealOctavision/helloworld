assert not globals().get('remaining_thread') or not remaining_thread.is_alive(), 'Follow-up is already queued'
for name, sha, destination in [
    ('remaining_code.zip', 'ea573bd0fb4a5352c0ad300f2753e2919f4423208e82efc860187e0495445222', loop_root),
    ('reference_data.zip', '101533015b000214164674362b74b1225d0c3511567d06cf0248d7de33f07ce3', loop_root),
    ('open_set_202503.zip', 'c92f6b0a2174085f771c13573949f848574197ae53e7f2a2a04fc1c5072f63c8', loop_root / 'evaluation'),
]:
    path = pathlib.Path('/content') / name
    assert hashlib.file_digest(path.open('rb'), 'sha256').hexdigest() == sha, name
    with zipfile.ZipFile(path) as archive:
        assert all(not pathlib.PurePosixPath(n).is_absolute() and '..' not in pathlib.PurePosixPath(n).parts for n in archive.namelist())
        archive.extractall(destination)
    print('VERIFIED_AND_EXTRACTED', name, flush=True)

remaining_state = loop_root / 'remaining_queue.json'
remaining_state.write_text(json.dumps(dict(status='waiting_for_transfer')))
remaining_process = None

def continue_after_transfer():
    global remaining_process
    continuation_thread.join()
    previous = json.loads(queue_state.read_text())
    if previous['status'] != 'transfer_complete':
        remaining_state.write_text(json.dumps(dict(status='upstream_failed', upstream=previous)))
        return
    with (loop_root / 'remaining.log').open('a') as stream:
        remaining_process = subprocess.Popen([sys.executable, '-u', str(code / 'run_remaining.py'),
            '--root', str(loop_root)], stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
    remaining_state.write_text(json.dumps(dict(status='running', pid=remaining_process.pid)))
    exit_code = remaining_process.wait()
    remaining_state.write_text(json.dumps(dict(status='generalization_complete' if exit_code == 0 else 'failed',
                                              pid=remaining_process.pid, exit_code=exit_code)))

remaining_thread = threading.Thread(target=continue_after_transfer, name='research-students-and-evaluation', daemon=True)
remaining_thread.start()
print('STUDENTS_AND_GENERALIZATION_QUEUED', remaining_state.read_text())
print('TEACHER_PROCESS_EXIT', teacher_process.poll())
print('TRANSFER_QUEUE', queue_state.read_text())
teacher_summary_path = loop_root / 'teacher/teacher_summary.json'
if teacher_summary_path.exists():
    saved = json.loads(teacher_summary_path.read_text())
    for result in saved['confirmed']:
        print('TEACHER_THREE_SEED_RESULT', result['config']['name'],
              'February macro-F1:', round(100 * result['mean'], 2),
              'SD:', round(100 * result['sd'], 2), flush=True)
print((loop_root / 'teacher.log').read_text()[-1200:])

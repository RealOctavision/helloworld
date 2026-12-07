import threading
continuation_archive = pathlib.Path('/content/continuation_code.zip')
assert hashlib.file_digest(continuation_archive.open('rb'), 'sha256').hexdigest() == '090632b65493063c9ac4d73bdab942e6adc59b3394af85099b5912a97838b139'
with zipfile.ZipFile(continuation_archive) as archive:
    archive.extractall(loop_root)
queue_state = loop_root / 'continuation_queue.json'
queue_state.write_text(json.dumps(dict(status='waiting_for_teacher', teacher_pid=teacher_process.pid)))

def continue_after_teacher():
    exit_code = teacher_process.wait()
    if exit_code:
        queue_state.write_text(json.dumps(dict(status='teacher_failed', exit_code=exit_code)))
        return
    with (loop_root / 'continuation.log').open('a') as stream:
        process = subprocess.Popen([sys.executable, '-u', str(code / 'continue_research.py'),
                                    '--root', str(loop_root)], stdout=stream,
                                   stderr=subprocess.STDOUT, start_new_session=True)
    queue_state.write_text(json.dumps(dict(status='running', pid=process.pid)))
    exit_code = process.wait()
    queue_state.write_text(json.dumps(dict(status='transfer_complete' if exit_code == 0 else 'failed',
                                          pid=process.pid, exit_code=exit_code)))

continuation_thread = threading.Thread(target=continue_after_teacher, name='research-continuation', daemon=True)
continuation_thread.start()
print('FOLLOWUP_QUEUED', queue_state.read_text())
print('TEACHER_PROCESS_EXIT', teacher_process.poll())
print((loop_root / 'teacher.log').read_text()[-2500:])

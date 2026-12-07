assert not globals().get('student_followup_thread') or not student_followup_thread.is_alive(), 'Student follow-up already queued'
archive_path = pathlib.Path('/content/student_followup_code.zip')
assert hashlib.file_digest(archive_path.open('rb'), 'sha256').hexdigest() == 'f8951b6bda9d3f4c5d7d9c1ff0f656d8f3a40e991797861632322847ef1fe1c9'
with zipfile.ZipFile(archive_path) as archive:
    assert all(not pathlib.PurePosixPath(n).is_absolute() and '..' not in pathlib.PurePosixPath(n).parts for n in archive.namelist())
    archive.extractall(loop_root)
student_followup_state = loop_root / 'student_followup_queue.json'
student_followup_state.write_text(json.dumps(dict(status='waiting_for_adaptive_followup')))
student_followup_process = None

def students_after_adaptive():
    global student_followup_process
    adaptive_thread.join()
    previous = json.loads(adaptive_state.read_text())
    if previous['status'] != 'longer_pretraining_complete':
        student_followup_state.write_text(json.dumps(dict(status='upstream_incomplete', upstream=previous)))
        return
    with (loop_root / 'student_followup.log').open('a') as stream:
        student_followup_process = subprocess.Popen([sys.executable, '-u', str(code / 'run_student_followup.py'), '--root', str(loop_root)],
            stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
    student_followup_state.write_text(json.dumps(dict(status='running', pid=student_followup_process.pid, script='run_student_followup.py')))
    exit_code = student_followup_process.wait()
    student_followup_state.write_text(json.dumps(dict(status='student_followup_complete' if exit_code == 0 else 'failed',
        pid=student_followup_process.pid, script='run_student_followup.py', exit_code=exit_code)))
student_followup_thread = threading.Thread(target=students_after_adaptive, name='research-student-teacher-and-label-followup', daemon=True)
student_followup_thread.start()
print('STUDENT_BATCH_TEACHER_AND_LABEL_FOLLOWUP_QUEUED', student_followup_state.read_text())

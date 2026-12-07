assert not continuation_thread.is_alive() and not remaining_thread.is_alive(), 'Earlier worker still active'
assert not globals().get('recovery_thread') or not recovery_thread.is_alive(), 'Recovery already queued'
recovery_archive = pathlib.Path('/content/adaptive_recovery_code.zip')
assert hashlib.file_digest(recovery_archive.open('rb'), 'sha256').hexdigest() == '76171316ef071309e3dc55d2514026458c0ec893f7db976bd5ed3063509c1895'
with zipfile.ZipFile(recovery_archive) as archive:
    assert all(not pathlib.PurePosixPath(n).is_absolute() and '..' not in pathlib.PurePosixPath(n).parts for n in archive.namelist())
    archive.extractall(loop_root)
scale_state = loop_root / 'scale_confirmation_queue.json'
scale_state.write_text(json.dumps(dict(status='waiting_for_generalization')))
remaining_state.write_text(json.dumps(dict(status='waiting_for_recovered_transfer')))
recovery_process = None
scale_process = None

def recover_and_continue():
    global recovery_process, remaining_process, scale_process
    stages = [
        ('transfer_recovery', 'resume_transfer.py', queue_state, 'transfer_complete'),
        ('students_and_generalization', 'run_remaining.py', remaining_state, 'generalization_complete'),
        ('scale_confirmation', 'run_scale_confirmation.py', scale_state, 'scale_confirmation_complete'),
    ]
    for label, script, state_file, complete_status in stages:
        with (loop_root / (label + '.log')).open('a') as stream:
            process = subprocess.Popen([sys.executable, '-u', str(code / script), '--root', str(loop_root)],
                stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        if label == 'transfer_recovery':
            recovery_process = process
        elif label == 'students_and_generalization':
            remaining_process = process
        else:
            scale_process = process
        state_file.write_text(json.dumps(dict(status='running', pid=process.pid, script=script)))
        exit_code = process.wait()
        state_file.write_text(json.dumps(dict(status=complete_status if exit_code == 0 else 'failed',
            pid=process.pid, script=script, exit_code=exit_code)))
        if exit_code:
            return
recovery_thread = threading.Thread(target=recover_and_continue, name='research-recovery-and-next-stages', daemon=True)
recovery_thread.start()
print('RECOVERY_AND_NEXT_STAGES_QUEUED', queue_state.read_text())
print('STUDENT_GENERALIZATION_QUEUE', remaining_state.read_text())
print('SCALE_CONFIRMATION_QUEUE', scale_state.read_text())

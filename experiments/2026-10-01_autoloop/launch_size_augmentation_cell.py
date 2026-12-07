import threading, shutil, time
assert not globals().get('size_augmentation_thread') or not size_augmentation_thread.is_alive(), 'SIZE probe is already queued'
assert globals().get('runtime_resume_process') is not None, 'Verified runtime recovery process required'
source = pathlib.Path('/content/run_size_augmentation.py')
assert hashlib.file_digest(source.open('rb'), 'sha256').hexdigest() == 'c51dacfb909b7e2dbf9caa69f2ab1cf9aaf8f7e6842d9cfb18cf0dd25836b934'
shutil.copyfile(source, loop_root / 'code/run_size_augmentation.py')
size_queue = loop_root / 'size_augmentation_queue.json'
size_queue.write_text(json.dumps(dict(status='waiting_for_runtime_resume', upstream_pid=runtime_resume_process.pid,
                                    script='run_size_augmentation.py', new_runs=3, queued_unix=time.time())))
size_augmentation_process = None
def size_after_resume():
    global size_augmentation_process
    try:
        exit_code = runtime_resume_process.wait()
        previous = json.loads((loop_root / 'runtime_resume_queue.json').read_text())
        if exit_code or previous['status'] != 'stage_complete':
            size_queue.write_text(json.dumps(dict(status='upstream_failed', exit_code=exit_code, upstream=previous)))
            return
        with (loop_root / 'size_augmentation.log').open('a') as stream:
            size_augmentation_process = subprocess.Popen([sys.executable, '-u', str(loop_root / 'code/run_size_augmentation.py'),
                '--root', str(loop_root)], stdout=stream, stderr=subprocess.STDOUT, start_new_session=True, cwd=loop_root / 'code')
        size_queue.write_text(json.dumps(dict(status='running', pid=size_augmentation_process.pid, script='run_size_augmentation.py')))
        exit_code = size_augmentation_process.wait()
        size_queue.write_text(json.dumps(dict(status='stage_complete' if exit_code == 0 else 'failed',
                                             pid=size_augmentation_process.pid, script='run_size_augmentation.py', exit_code=exit_code)))
    except Exception as error:
        size_queue.write_text(json.dumps(dict(status='failed', error_type=type(error).__name__, error=str(error))))
        raise
size_augmentation_thread = threading.Thread(target=size_after_resume, name='size-augmentation-after-recovery', daemon=True)
size_augmentation_thread.start()
print('SIZE_AUGMENTATION_QUEUED', size_queue.read_text())

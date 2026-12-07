import json, os, pathlib, subprocess, sys, time, datetime

root = pathlib.Path('/content/quic_autoloop_20261001')
read = lambda p: json.loads(p.read_text())
failure = read(root / 'expanded/pretrain_followup_summary.json')
assert failure['status'] == 'failed' and failure['error'] == 'Nonfinite training gradient'
assert read(root / 'runtime_resume_queue.json')['status'] == 'failed'
assert read(root / 'expanded/scale_confirmation_summary.json')['status'] == 'stage_complete'
import torch
assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
code = root / 'code'
sys.path.insert(0, str(code))
import runner

failed_dir = root / 'expanded/pretraining/Longer_P_domain_public'
saved_encoder = torch.load(failed_dir / 'encoder.pt', weights_only=True, map_location='cpu')
history = read(failed_dir / 'history.json')
numerical_evidence = dict(completed_epochs=len(history), saved_best_epoch=min(history, key=lambda r: r['validation']['objective'])['epoch'],
    saved_encoder_finite=all(bool(torch.isfinite(v).all()) for v in saved_encoder.values()),
    saved_gem_exponents={k: v.tolist() for k,v in saved_encoder.items() if k.endswith('cnn_ppi_global_pool.0.p')},
    limitation='Saved best checkpoint only; the terminal failing parameters, inputs and gradients were not saved.')
runner.atomic_json(root / 'longer_pretrain_failure_evidence.json', numerical_evidence)
print('LONGER_PRETRAIN_FAILURE_EVIDENCE', json.dumps(numerical_evidence), flush=True)

state_path = root / 'independent_research_queue.json'
if state_path.exists() and read(state_path)['status'] == 'running':
    previous_pid = read(state_path)['active_pid']
    assert not pathlib.Path(f'/proc/{previous_pid}').exists(), 'Existing independent worker is alive'
assert read(root / 'expanded/student_followup_summary.json')['status'] == 'stage_complete'
stages = [('run_size_augmentation.py', 'size_augmentation/summary.json')]
print('INDEPENDENT_RESEARCH_STARTED', datetime.datetime.now(datetime.timezone.utc).isoformat(), flush=True)
for script, summary_name in stages:
    log_path = root / (script.removesuffix('.py') + '_independent.log')
    with log_path.open('a') as stream:
        independent_process = subprocess.Popen([sys.executable, '-u', str(code / script), '--root', str(root)],
            stdout=stream, stderr=subprocess.STDOUT, cwd=code, start_new_session=True)
    runner.atomic_json(state_path, dict(status='running', active_pid=independent_process.pid,
        script=script, log=str(log_path), summary=summary_name, original_pretraining_status='failed'))
    previous_tail = None
    while independent_process.poll() is None:
        time.sleep(20)
        print('INDEPENDENT_ACTIVE', datetime.datetime.now(datetime.timezone.utc).isoformat(), script,
              'PID', independent_process.pid, 'poll', independent_process.poll(), flush=True)
        tail = log_path.read_text()[-1800:]
        if tail != previous_tail:
            print('INDEPENDENT_LOG', tail, flush=True)
            previous_tail = tail
    exit_code = independent_process.wait()
    runner.atomic_json(state_path, dict(status='stage_complete' if exit_code == 0 else 'failed',
        active_pid=None, last_pid=independent_process.pid, script=script, returncode=exit_code, log=str(log_path)))
    print('INDEPENDENT_EXIT', script, exit_code, flush=True)
    if exit_code:
        print(log_path.read_text()[-5000:], flush=True)
        raise RuntimeError(f'{script} failed with exit {exit_code}')
    assert read(root / summary_name)['status'] == 'stage_complete'
print('INDEPENDENT_RESEARCH_COMPLETE', flush=True)

import json, pathlib, datetime, platform, importlib.metadata
import torch, numpy as np
loop_root = pathlib.Path('/content/quic_autoloop_20261001')
print('RESEARCH_LIVE_KST', datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=9))).isoformat())
environment = dict(python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
                   cudnn=torch.backends.cudnn.version(), numpy=np.__version__,
                   cesnet_models=importlib.metadata.version('cesnet-models'), gpu=torch.cuda.get_device_name(0))
(loop_root / 'runtime_resume_environment.json').write_text(json.dumps(environment, indent=2))
print('RUNTIME_ENVIRONMENT', json.dumps(environment))
queue_path = loop_root / 'runtime_resume_queue.json'
if queue_path.exists():
    queue = json.loads(queue_path.read_text())
    print('RUNTIME_RESUME_QUEUE', json.dumps(queue, ensure_ascii=False))
    for role in ['owner_pid', 'active_pid']:
        proc = pathlib.Path('/proc') / str(queue.get(role, -1))
        if proc.exists():
            print('PROCESS', role, queue[role], proc.joinpath('stat').read_text().split()[2], proc.joinpath('cmdline').read_bytes().replace(b'\0', b' ').decode())
        else:
            print('PROCESS_ABSENT', role, queue.get(role))
    log = pathlib.Path(queue.get('log', loop_root / 'runtime_resume.log'))
    if log.exists():
        print('ACTIVE_LOG_TAIL', log.read_text()[-1800:])
else:
    print('RECOVERY_QUEUE_NOT_CREATED')
for relative in ['expanded/progress.json', 'expanded/scale_confirmation_summary.json',
                 'temporal_sampling/temporal_sampling_progress.json', 'expanded/pretrain_followup_progress.json',
                 'expanded/student_followup_progress.json', 'size_augmentation/progress.json']:
    path = loop_root / relative
    if path.exists():
        state = json.loads(path.read_text())
        print('STAGE', relative, json.dumps({k:v for k,v in state.items() if k not in ['rows', 'confirmed']}, ensure_ascii=False))
        if 'rows' in state:
            print('COMPLETED_ROWS', relative, len(state['rows']))
if (loop_root / 'runtime_resume.log').exists():
    print('RECOVERY_LOG_TAIL', (loop_root / 'runtime_resume.log').read_text()[-1200:])
if (loop_root / 'size_augmentation_queue.json').exists():
    size_state = json.loads((loop_root / 'size_augmentation_queue.json').read_text())
    print('SIZE_AUGMENTATION_QUEUE', json.dumps(size_state))
    size_proc = pathlib.Path('/proc') / str(size_state.get('pid', -1))
    if size_proc.exists():
        print('SIZE_PROCESS', size_state['pid'], size_proc.joinpath('stat').read_text().split()[2], size_proc.joinpath('cmdline').read_bytes().replace(b'\0', b' ').decode())
    if (loop_root / 'size_augmentation.log').exists():
        print('SIZE_LOG_TAIL', (loop_root / 'size_augmentation.log').read_text()[-1200:])

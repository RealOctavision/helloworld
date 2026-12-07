"""Run in the existing Colab kernel after uploading the verified bundle.

Uses the current runtime only. Does not allocate, upgrade, or purchase resources.
The caller must authorize the remaining prepaid runtime budget before execution.
"""
import hashlib
import json
import pathlib
import subprocess
import sys
import time
import zipfile

import torch

large_root = pathlib.Path('/content/large_teacher_20261004')
large_zip = pathlib.Path('/content/large_teacher_20261004.zip')
assert large_zip.stat().st_size == 69782689
assert hashlib.file_digest(large_zip.open('rb'), 'sha256').hexdigest() == '8965a9971af6c9e743eac071b288c2acd501a6d389f8c4b8e14882806689a7f0'
assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
assert not large_root.exists(), 'For a resumed run use the same run_experiment.py arguments, not this extraction launcher.'
large_root.mkdir()
with zipfile.ZipFile(large_zip) as archive:
    assert all(not pathlib.PurePosixPath(n).is_absolute() and '..' not in pathlib.PurePosixPath(n).parts for n in archive.namelist())
    archive.extractall(large_root)
large_log = large_root / 'training.log'
large_args = [sys.executable, '-u', str(large_root / 'run_experiment.py'), '--root', str(large_root), '--device', 'cuda', '--public-checkpoint', str(large_root / 'public.pth'), '--pretrain-epochs', '30', '--finetune-epochs', '50', '--student-epochs', '60', '--batch', '512']
with large_log.open('x') as log_file:
    large_process = subprocess.Popen(large_args, cwd=large_root, stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True)
(large_root / 'launch.json').write_text(json.dumps({'pid': large_process.pid, 'args': large_args, 'started_unix': time.time(), 'gpu': torch.cuda.get_device_name(0)}, indent=2))
print('LARGE_TEACHER_STARTED', large_process.pid, flush=True)
print('ROOT', str(large_root), 'LOG', str(large_log), flush=True)

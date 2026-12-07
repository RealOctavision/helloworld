import os, sys, json, pathlib, hashlib, zipfile, subprocess
loop_root = pathlib.Path('/content/quic_autoloop_20261001')
archives = {
 'teacher_start.zip': (10108260, '2f41ec51970ff82cbb11543ffab56cc2f5f59ee68d7f06d30e8ce1a0f65ab2ca', loop_root),
 'autoloop_data.zip': (30729489, '035523aad6f42c87ecf6bbbc4ae49cb7bc5d1028340097028c9b9e58bdfdfd9b', loop_root / 'expanded'),
}
for name, (size, sha, destination) in archives.items():
 path = pathlib.Path('/content') / name
 assert path.exists() and path.stat().st_size == size, f'Upload incomplete: {name}'
 assert hashlib.file_digest(path.open('rb'), 'sha256').hexdigest() == sha, name
 destination.mkdir(parents=True, exist_ok=True)
 with zipfile.ZipFile(path) as archive:
  assert all(not pathlib.PurePosixPath(n).is_absolute() and '..' not in pathlib.PurePosixPath(n).parts for n in archive.namelist())
  archive.extractall(destination)
 print('VERIFIED_AND_EXTRACTED', name, flush=True)
code = loop_root / 'code'
sys.path.insert(0, str(code))
weight_name = '30pktTCNET_256_CESNET_QUIC22_Week46_Domains.pth'
subprocess.check_call([sys.executable, str(code / 'check_teacher_lab.py'), '--checkpoint', str(loop_root / 'teacher' / weight_name)])
log_path = loop_root / 'teacher.log'
with log_path.open('a') as stream:
 teacher_process = subprocess.Popen([sys.executable, '-u', str(code / 'run_loop.py'), '--work', str(loop_root / 'teacher'), '--stage', 'teacher'], stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
print('TEACHER_JOB_STARTED', teacher_process.pid, 'GPU', torch.cuda.get_device_name(0), flush=True)
print('Log:', str(log_path), flush=True)

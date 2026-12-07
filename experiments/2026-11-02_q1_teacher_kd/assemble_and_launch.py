from pathlib import Path
import json,hashlib,zipfile,io,subprocess,sys
ROOT=Path('/content/q1_teacher_kd_20261102')
assert not ROOT.exists(), 'Refuse duplicate extraction'
INDEX={'name': 'input_bundle.zip', 'bytes': 57072984, 'sha256': 'c21d04564e0c127f8c16e1eb2c457f9ba8fbddeb81535d1398a380f3c16ba618', 'chunks': [{'index': 0, 'bytes': 2097152, 'sha256': '74e6bf7894d727e1e5edfcb28ad6eb0cb1196b530149ed7908e327dd50fc9876'}, {'index': 1, 'bytes': 2097152, 'sha256': '2f567d57a5db128dc7eb52fdfe56824c74a7b7b0268964788fb678ebecf7d302'}, {'index': 2, 'bytes': 2097152, 'sha256': 'b88ad9f58ddef204c7cedbd596ca6101c3cda33ad19470a02481e74294964673'}, {'index': 3, 'bytes': 2097152, 'sha256': '4e994a0a1e979469aa928e3716096ef93187f8973e22c8efecb98c30a2ddaec7'}, {'index': 4, 'bytes': 2097152, 'sha256': 'c11c626862b99af1059942999996e370d0b9bbf7c11b6c6617d9384d3919950c'}, {'index': 5, 'bytes': 2097152, 'sha256': '962031287d24b4479951a047b3f2ff88a8f2ac2223120c098c755996c2706dc6'}, {'index': 6, 'bytes': 2097152, 'sha256': '7c6a862a00787fa12aa5af4397efc9f446fe2e4006223c38b947e128b9192a9b'}, {'index': 7, 'bytes': 2097152, 'sha256': '1b8d3a67dba6cb70589a9b58ce6ef27d75f46bfb6e35e20c77df9225d8a67998'}, {'index': 8, 'bytes': 2097152, 'sha256': '72e7a9b57987e96a6efd9179ab1089c0e0d56bcc28c82684b54959d3e795bd47'}, {'index': 9, 'bytes': 2097152, 'sha256': 'c8fab22c408a570b266a19f9ff3e94f58971e4644bc5597f33aa296fba46e404'}, {'index': 10, 'bytes': 2097152, 'sha256': '126b051ad9e36136d8577e3c0bd26e670dd19a020de188832b623fd702d79985'}, {'index': 11, 'bytes': 2097152, 'sha256': 'd0d81c9257338e594bb9427f49260870740f0ed27f86913ffd6412482d4c7548'}, {'index': 12, 'bytes': 2097152, 'sha256': '4743730fd7d5f21f6d8328621f28afdcde650355c7492df8f834d4b01a4cfbc0'}, {'index': 13, 'bytes': 2097152, 'sha256': 'bb4fbc80034ebb5ea0471fbf7fd7c2ad4a856c3886b564e44eac62e9eb4c00a8'}, {'index': 14, 'bytes': 2097152, 'sha256': '4dba0ea3a67ddd93d082d1423078f7c90c9e0256bd458a88efee54d08358ba74'}, {'index': 15, 'bytes': 2097152, 'sha256': '023adec413e8e63fb96af569ed1c804383c3aec80f8a3c9dad7a432364d88a25'}, {'index': 16, 'bytes': 2097152, 'sha256': '25b2dc17aa7bd325edd907e2f7cba649da866f6083db4710e71aec36694e90e3'}, {'index': 17, 'bytes': 2097152, 'sha256': '03ee77ef0e616d7893ec7347811d2c423e229f6574f0b604bcc2a9c49ab67f1b'}, {'index': 18, 'bytes': 2097152, 'sha256': '036026a6198875297cb471345644d6cee5b697c1d43930fe4e526a6f1746a8ce'}, {'index': 19, 'bytes': 2097152, 'sha256': 'b9a7c0beadfdc57a3d891f9c879a518d9c3d46a42dcd5015673def54259daee2'}, {'index': 20, 'bytes': 2097152, 'sha256': 'c6a4410143e0d73c27c912ace261609ab0c9eebb1a0fae69abf6c72ea48664e7'}, {'index': 21, 'bytes': 2097152, 'sha256': '12877f857bf708d5af69e82da83e065417b4dddf315a1f017cebcab4a9f10dac'}, {'index': 22, 'bytes': 2097152, 'sha256': '1fd4a553031d61bce8f82056706ad84c9654e78bf62ace952266e27bd87cb568'}, {'index': 23, 'bytes': 2097152, 'sha256': '3781bf76c82b89116d8935eb4adb0f337200ef236575de66329b75c88e9a2c0e'}, {'index': 24, 'bytes': 2097152, 'sha256': '58d40cc94e7ddc75ae4bb40c6f4621eea7ca4ff11a3ed1797dbbcafa6233128d'}, {'index': 25, 'bytes': 2097152, 'sha256': '5df762c40b82605e70266232aa4ef0a58de8c045d972a1bc6b16f6126c1ce318'}, {'index': 26, 'bytes': 2097152, 'sha256': 'ed512703c5f7a216214734696c91f559542509bd7e17540cb58dbf16323b132c'}, {'index': 27, 'bytes': 449880, 'sha256': 'e96dac4e954909530dc36acc6da5d09ffe069ee8a4eb358d73c8ce24f5749668'}], 'files': 18}
parts=[]
for item in INDEX['chunks']:
 b=Path(f"/content/q1_teacher_kd_input_{item['index']}.bin").read_bytes()
 assert len(b)==item['bytes'] and hashlib.sha256(b).hexdigest()==item['sha256']
 parts.append(b)
b=b''.join(parts)
assert len(b)==INDEX['bytes'] and hashlib.sha256(b).hexdigest()==INDEX['sha256']
with zipfile.ZipFile(io.BytesIO(b)) as z:
 assert z.testzip() is None
 for n in z.namelist():
  assert not Path(n).is_absolute() and '..' not in Path(n).parts
 z.extractall(ROOT)
for n,h in json.loads((ROOT/'bundle_hashes.json').read_text()).items():
 assert hashlib.sha256((ROOT/n).read_bytes()).hexdigest()==h,n
(ROOT/'run_budget.json').write_text('{\n  "gpu_started_utc": "2026-11-02T07:04:10.902464+00:00",\n  "gpu_release_deadline_utc": "2026-11-02T11:04:10.902464+00:00",\n  "train_stop_utc": "2026-11-02T10:29:10.902464+00:00",\n  "max_gpu_seconds": 14400,\n  "max_compute_units": 27,\n  "preallocation_balance_cu": 75.09,\n  "observed_cu_per_hour": 6.73,\n  "clock_note": "Conservative clock starts before connection click; includes setup/recovery/release.",\n  "estimated_cu_at_4h": 26.92,\n  "monitor_stop_balance_cu": 48.09\n}\n')
print('REMOTE_INPUT_VERIFIED',json.dumps(dict(bytes=len(b),sha256=INDEX['sha256'],files=len(json.loads((ROOT/'bundle_hashes.json').read_text())))),flush=True)
subprocess.run([sys.executable,'-m','pip','install','-q','cesnet-models==0.4.1'],check=True)
import torch
print('DEVICE',torch.cuda.get_device_name(), 'TORCH',torch.__version__,flush=True)
assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name()
ret=subprocess.run([sys.executable,'-u',str(ROOT/'launch_q1.py')],cwd=ROOT)
print('SUPERVISOR_PROCESS_EXIT',ret.returncode,flush=True)

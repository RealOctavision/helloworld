import sys, subprocess, pathlib, json, hashlib, zipfile, time
bundle=pathlib.Path('/content/runtime_restore_trainable.zip')
for attempt in range(120):
    received=bundle.stat().st_size if bundle.exists() else 0
    if received==66951239:break
    assert received<66951239, 'Unexpected upload size'
    if attempt%6==0:print('RESTORE_UPLOAD_PROGRESS',received,66951239,flush=True)
    time.sleep(5)
assert bundle.stat().st_size==66951239, 'Upload incomplete'
assert hashlib.file_digest(bundle.open('rb'),'sha256').hexdigest()=='ef7d92168487f5f66b7eec24927668c9729d5db700fc3d3cc52dbd63133d8371'
root=pathlib.Path('/content/quic_autoloop_20261001')
with zipfile.ZipFile(bundle) as archive:
    names=archive.namelist()
    assert len(names)==len(set(names))
    assert all(not pathlib.PurePosixPath(n).is_absolute() and '..' not in pathlib.PurePosixPath(n).parts for n in names)
    for name in names:
        path=root/name
        data=archive.read(name)
        if path.exists():assert path.read_bytes()==data, name
        else:path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)
manifest=json.loads((root/'restore_manifest.json').read_text())
for name,receipt in manifest.items():
    path=root/name
    assert path.stat().st_size==receipt['bytes'] and hashlib.file_digest(path.open('rb'),'sha256').hexdigest()==receipt['sha256'],name
print('RESTORED_VERIFIED',len(manifest),flush=True)
subprocess.check_call([sys.executable,'-m','pip','install','-q','cesnet-models==0.4.1'])
import torch,numpy,sklearn
assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
environment=dict(torch=torch.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),gpu=torch.cuda.get_device_name(0),python=sys.version,numpy=numpy.__version__,sklearn=sklearn.__version__)
(root/'trainable_runtime_environment.json').write_text(json.dumps(environment,indent=2))
print('RESTORE_ENVIRONMENT',json.dumps(environment),flush=True)
subprocess.check_call([sys.executable,str(root/'code/student_trainable_encoding.py')],cwd=root/'code')
print('TRAINABLE_RUNTIME_READY',flush=True)

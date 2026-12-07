import pathlib, json, hashlib, tarfile
from google.colab import files
root=pathlib.Path('/content/quic_autoloop_20261001')
read=lambda p:json.loads(p.read_text())
names=['stable_pretraining','size_mixture','student_scale_confirmation','size_mixture_confirmation']
studies={name:read(root/name/'summary.json') for name in names}
assert all(s['status']=='stage_complete' for s in studies.values())
artifacts={}
for name,study in studies.items():
    for row in study['rows']:
        if name in ['student_scale_confirmation','size_mixture_confirmation'] and row['config']['seed']==42:
            continue
        artifacts[pathlib.Path(row['run_dir'])/'best.pt']=row['checkpoint_sha256']
for row in studies['stable_pretraining']['pretraining']:
    artifacts[pathlib.Path(row['encoder_path'])]=row['encoder_sha256']
recent=read(root/'temporal_sampling/current_runtime_recent/summary.json')
assert recent['status']=='stage_complete'
for row in recent['rows']:
    artifacts[pathlib.Path(row['recent_run_dir'])/'best.pt']=row['recent_checkpoint_sha256']
assert len(artifacts)==31
for path in root.rglob('*.pt'):
    if path not in artifacts:
        artifacts[path]=hashlib.sha256(path.read_bytes()).hexdigest()
manifest=[]
for path,sha in sorted(artifacts.items()):
    assert path.is_relative_to(root) and path.is_file()
    assert hashlib.sha256(path.read_bytes()).hexdigest()==sha
    manifest.append(dict(path=str(path.relative_to(root)),bytes=path.stat().st_size,sha256=sha))
assert len(manifest)>=31
(root/'research_stopped.json').write_text(json.dumps(dict(status='stopped_after_current_work',new_experiments_authorized=False,reason='User requested finish current work and stop')))
(root/'final_checkpoint_manifest.json').write_text(json.dumps(manifest,indent=2))
include=set(artifacts)
include.update(p for p in root.rglob('*') if p.is_file() and p.suffix in ['.json','.csv','.py'])
for directory in ['scaled_reference','student_scale_confirmation','size_mixture_confirmation']:
    include.update((root/directory).rglob('*predictions.npz'))
archive=pathlib.Path('/content/quic_autoloop_final_20261001.tar.gz')
with tarfile.open(archive,'w:gz') as bundle:
    for path in sorted(include):
        assert path.is_relative_to(root) and not path.is_symlink()
        bundle.add(path,arcname=str(path.relative_to(root)),recursive=False)
with tarfile.open(archive,'r:gz') as bundle:
    assert len(bundle.getmembers())==len(include) and all(m.isfile() for m in bundle.getmembers())
info=dict(path=str(archive),bytes=archive.stat().st_size,sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),files=len(include),checkpoints=len(manifest))
print('FINAL_BACKUP_READY',json.dumps(info),flush=True)
files.download(str(archive))

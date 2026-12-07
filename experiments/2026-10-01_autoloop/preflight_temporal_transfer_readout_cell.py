from pathlib import Path
import hashlib,json,base64,gzip,zipfile,torch
root=Path('/content/quic_autoloop_20261001')
data=gzip.decompress(base64.b64decode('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'))
assert hashlib.sha256(data).hexdigest()=='0b0d20a21fada127b7aeb168163ec22bf3da5850e217fd41fc357da09c646c82'
refs=json.loads(data);target=root/'temporal_transfer_readout_references.json'
if target.exists():assert target.read_bytes()==data
else:target.write_bytes(data)
archive=Path('/content/temporal_transfer_restore.zip')
parts=[Path('/content/temporal_transfer_restore.part0'),Path('/content/temporal_transfer_restore.part1')]
content=b''.join(p.read_bytes() for p in parts)
assert hashlib.sha256(content).hexdigest()==refs['restore']['sha256']
archive.write_bytes(content)
print('RESTORE_UPLOAD_BYTES',archive.stat().st_size,'expected',refs['restore']['bytes'],flush=True)
assert hashlib.file_digest(archive.open('rb'),'sha256').hexdigest()==refs['restore']['sha256']
with zipfile.ZipFile(archive) as z:
 assert set(z.namelist())==set(refs['restore']['files'])
 for name,record in refs['restore']['files'].items():
  dest=root/name;assert dest.resolve().is_relative_to(root.resolve())
  content=z.read(name);assert hashlib.sha256(content).hexdigest()==record['sha256']
  dest.parent.mkdir(parents=True,exist_ok=True)
  if dest.exists():assert dest.read_bytes()==content,name
  else:dest.write_bytes(content)
missing=[]
for name,expected in refs['files'].items():
 path=root/name
 if not path.exists():missing.append(name)
 else:assert hashlib.file_digest(path.open('rb'),'sha256').hexdigest()==expected,name
print('TEMPORAL_PREFLIGHT',json.dumps(dict(gpu=torch.cuda.get_device_name(0),files=len(refs['files']),restored_files=len(refs['restore']['files']),missing=missing)),flush=True)

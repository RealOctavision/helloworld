from pathlib import Path
import hashlib,json,zipfile,stat
base=Path('/content/overnight_scaling_retry_20261102')
assert not base.exists(), 'Preserve existing work; do not overwrite'
def sha(data):return hashlib.sha256(data).hexdigest()
def safe(z):
 for i in z.infolist():
  p=Path(i.filename)
  assert not p.is_absolute() and '..' not in p.parts and not stat.S_ISLNK(i.external_attr>>16)
 assert z.testzip() is None
bundles=[('input',43,88398609,'48267855db07e9ecfb8b594c27b4ba907eee3bce49973575e645a900c7361fbf'),('overlay',1,30195,'f6638d772f41ff6e566389c88d08e13bc863d029317b2610ae9a1c29bf604abe')]
for group,n,size,h in bundles:
 b=b''.join(Path(f'/content/scaling_retry_{group}_{i}.bin').read_bytes() for i in range(n))
 assert len(b)==size and sha(b)==h,group+' whole SHA mismatch'
 zpath=Path('/content/scaling_retry_'+group+'.zip');zpath.write_bytes(b)
 with zipfile.ZipFile(zpath) as z:
  safe(z)
  manifest=json.loads(z.read('input_hashes.json' if group=='input' else 'overlay_hashes.json'))
  for name,expected in manifest.items():assert sha(z.read(name))==expected,name
  z.extractall(base)
 print('BUNDLE_VERIFIED',group,size,h,len(manifest),flush=True)
manifest=json.loads((base/'input_hashes.json').read_text())
for name,h in manifest.items():assert sha((base/name).read_bytes())==h,name
print('FINAL_INPUTS_VERIFIED',len(manifest),flush=True)
!python -u /content/overnight_scaling_retry_20261102/launch_retry.py

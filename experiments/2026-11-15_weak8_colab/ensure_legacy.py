"""Assemble already uploaded legacy parts without loading or fitting models."""
from pathlib import Path
import json,hashlib,zipfile
H=Path('/content/weak8')
if not (H/'model_bundle/manifest.json').exists():
    spec=json.loads((H/'legacy_parts.json').read_text());tmp=H/'legacy.zip.partial'
    with tmp.open('wb') as out:
        for name in spec['names']:
            assert Path(name).name==name
            with (H/name).open('rb') as f:
                while b:=f.read(1024**2):out.write(b)
    assert hashlib.file_digest(tmp.open('rb'),'sha256').hexdigest()==spec['sha256'];tmp.replace(H/'legacy.zip')
    with zipfile.ZipFile(H/'legacy.zip') as z:
        assert all(n.startswith('model_bundle/') and '..' not in Path(n).parts for n in z.namelist());z.extractall(H)
assert (H/'model_bundle/manifest.json').exists()
print('LEGACY_BUNDLE_ASSEMBLED_AND_VERIFIED',flush=True)

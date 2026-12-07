import pathlib, json, hashlib, tarfile, base64, io
root=pathlib.Path('/content/quic_autoloop_20261001')
part='frozen_rejector'
summary=json.loads((root/part/'summary.json').read_text())
assert summary['status']=='stage_complete' and len(summary['rows'])==3
files=list((root/part).rglob('*.json'))+list((root/part).rglob('*.npz'))
files += [root/'code/run_frozen_rejector.py',root/'rejector_data/data_manifest.json']
for row in summary['rows']:
    for name,expected in row['artifacts'].items():
        assert hashlib.sha256((root/part/row['candidate']['label']/name).read_bytes()).hexdigest()==expected
files=sorted(set(files))
assert sum(p.suffix=='.npz' for p in files)==9
manifest = {str(p.relative_to(root)): dict(bytes=p.stat().st_size,
    sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files}
buffer = io.BytesIO()
with tarfile.open(fileobj=buffer, mode='w:gz') as archive:
    for p in files:
        archive.add(p, arcname=str(p.relative_to(root)), recursive=False)
blob = buffer.getvalue()
(root/f'resumed_{part}_backup.tar.gz').write_bytes(blob)
print('RESUMED_ARCHIVE_BEGIN')
print(json.dumps(dict(part=part, bytes=len(blob), sha256=hashlib.sha256(blob).hexdigest(), files=manifest)))
print(base64.b64encode(blob).decode())
print('RESUMED_ARCHIVE_END')

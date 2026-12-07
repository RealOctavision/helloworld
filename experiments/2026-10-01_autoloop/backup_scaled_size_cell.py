import pathlib, json, hashlib, tarfile, base64, io
root = pathlib.Path('/content/quic_autoloop_20261001')
study = root/'scaled_size_mixture/seed42'
assert json.loads((study/'summary.json').read_text())['status'] == 'stage_complete'
files = [p for p in sorted(study.rglob('*')) if p.is_file() and
         (p.suffix in ['.pt','.json','.csv'] or p.name.endswith('_predictions.npz'))]
files += [root/'code/run_scaled_size_mixture.py',root/'scaled_size_mixture.log',
          root/'scaled_size_mixture_queue.json',root/'research_resumed.json']
manifest = {str(p.relative_to(root)):dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files}
assert sum(p.suffix == '.pt' for p in files) == 2
buffer = io.BytesIO()
with tarfile.open(fileobj=buffer,mode='w:gz') as archive:
    for p in files:
        archive.add(p,arcname=str(p.relative_to(root)),recursive=False)
blob = buffer.getvalue()
(root/'scaled_size_seed42_backup.tar.gz').write_bytes(blob)
print('SCALED_SIZE_ARCHIVE_BEGIN')
print(json.dumps(dict(bytes=len(blob),sha256=hashlib.sha256(blob).hexdigest(),files=manifest)))
print(base64.b64encode(blob).decode())
print('SCALED_SIZE_ARCHIVE_END')

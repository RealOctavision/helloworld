import pathlib,json,hashlib,tarfile,base64,io
root=pathlib.Path('/content/quic_autoloop_20261001');part='outlier_data_composition'
summary=json.loads((root/part/'summary.json').read_text());assert summary['status']=='stage_complete' and len(summary['rows'])==2
files=list((root/part).rglob('*.json'))+list((root/part).glob('*.npz'))+[root/'code/run_outlier_data_composition.py',root/'rejector_data/data_manifest.json']
for row in summary['rows']:
    folder=pathlib.Path(row['run_dir'])
    assert hashlib.sha256((folder/'best.pt').read_bytes()).hexdigest()==row['record']['checkpoint_sha256']
    pred=folder/'generalization/open_set_202503/baseline_predictions.npz'
    assert hashlib.sha256(pred.read_bytes()).hexdigest()==row['results']['baseline']['predictions_sha256']
    files += [p for p in folder.rglob('*') if p.is_file() and p.suffix in ['.json','.csv','.npz','.pt']]
files=sorted(set(files));assert sum(p.name=='best.pt' for p in files)==2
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

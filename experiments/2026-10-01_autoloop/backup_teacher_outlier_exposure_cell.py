import pathlib,json,hashlib,tarfile,base64,io
root=pathlib.Path('/content/quic_autoloop_20261001');study='teacher_outlier_exposure';part='teacher_oe_weights'
assert part in ['teacher_oe_weights','teacher_oe_predictions_1','teacher_oe_predictions_2']
summary=json.loads((root/study/'summary.json').read_text());assert summary['status']=='stage_complete' and len(summary['rows'])==2
files=list((root/study).glob('*.json'))+[root/'code/run_teacher_outlier_exposure.py',root/'rejector_data/data_manifest.json']
for i,row in enumerate(summary['rows'],1):
    folder=pathlib.Path(row['run_dir'])
    assert hashlib.sha256((folder/'best.pt').read_bytes()).hexdigest()==row['record']['checkpoint_sha256']
    if part=='teacher_oe_weights':
        files += [p for p in folder.rglob('*') if p.is_file() and (p.suffix in ['.json','.csv','.pt'] or p.name=='validation_predictions.npz')]
    elif part==f'teacher_oe_predictions_{i}':
        for month,metrics in row['months'].items():
            path=folder/'generalization'/f'open_set_{month}/baseline_predictions.npz'
            assert hashlib.sha256(path.read_bytes()).hexdigest()==metrics['results']['baseline']['predictions_sha256']
            files += [path]
files=sorted(set(files))
assert sum(p.name=='best.pt' for p in files)==(2 if part=='teacher_oe_weights' else 0)
assert sum(p.name=='baseline_predictions.npz' for p in files)==(0 if part=='teacher_oe_weights' else 3)
manifest={str(p.relative_to(root)):dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files}
buffer=io.BytesIO()
with tarfile.open(fileobj=buffer,mode='w:gz') as archive:
    for p in files:archive.add(p,arcname=str(p.relative_to(root)),recursive=False)
blob=buffer.getvalue();(root/f'resumed_{part}_backup.tar.gz').write_bytes(blob)
print('RESUMED_ARCHIVE_BEGIN')
print(json.dumps(dict(part=part,bytes=len(blob),sha256=hashlib.sha256(blob).hexdigest(),files=manifest)))
print(base64.b64encode(blob).decode())
print('RESUMED_ARCHIVE_END')

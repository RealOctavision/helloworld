import pathlib,json,hashlib,tarfile,base64,io
root=pathlib.Path('/content/quic_autoloop_20261001');part='feature_student_weights'
report=root/'deadline_feature_student';summary=json.loads((report/'summary.json').read_text())
assert summary['status']=='stage_complete' and len(summary['rows'])==2
files=[root/'code/run_deadline_feature_student.py',*report.rglob('*.json'),*report.rglob('*.csv')]
extra={}
if part=='feature_student_weights':
    probe=report/'target_probe.npz';assert hashlib.sha256(probe.read_bytes()).hexdigest()==summary['targets']['probe_sha256'];files.append(probe)
    for row in summary['rows']:
        run=pathlib.Path(row['run_dir']);p=run/'best.pt'
        assert hashlib.sha256(p.read_bytes()).hexdigest()==row['record']['checkpoint_sha256']
        files.extend([p,run/'validation_predictions.npz'])
elif part.startswith('feature_student_predictions_'):
    number=int(part.rsplit('_',1)[1]);assert number in [1,2] and part==f'feature_student_predictions_{number}'
    row=summary['rows'][number-1]
    for month,record in row['months'].items():
        p=pathlib.Path(row['run_dir'])/f'generalization/open_set_{month}_1000ms/baseline_predictions.npz'
        assert hashlib.sha256(p.read_bytes()).hexdigest()==record['results']['baseline']['predictions_sha256'];files.append(p)
else:raise ValueError('Unknown feature backup part')
files=sorted(set(files));manifest={str(p.relative_to(root)):dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files}
manifest.update({name:dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest()) for name,data in extra.items()})
buffer=io.BytesIO()
with tarfile.open(fileobj=buffer,mode='w:gz') as archive:
    for p in files:archive.add(p,arcname=str(p.relative_to(root)),recursive=False)
    for name,data in extra.items():
        item=tarfile.TarInfo(name);item.size=len(data);archive.addfile(item,io.BytesIO(data))
blob=buffer.getvalue();(root/f'resumed_{part}_backup.tar.gz').write_bytes(blob)
print('RESUMED_ARCHIVE_BEGIN')
print(json.dumps(dict(part=part,bytes=len(blob),sha256=hashlib.sha256(blob).hexdigest(),files=manifest)))
print(base64.b64encode(blob).decode())
print('RESUMED_ARCHIVE_END')

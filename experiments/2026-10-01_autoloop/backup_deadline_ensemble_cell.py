import pathlib,json,hashlib,tarfile,base64,io
root=pathlib.Path('/content/quic_autoloop_20261001');part='deadline_ensemble_1'
number=int(part.removeprefix('deadline_ensemble_'));assert part==f'deadline_ensemble_{number}' and number in [1,2,3]
report=root/'deadline_teacher_ensemble';summary=json.loads((report/'summary.json').read_text())
assert summary['status']=='stage_complete' and len(summary['rows'])==4
parts={1:['validation_predictions.npz','202503/ensemble_predictions.npz','202504/ensemble_predictions.npz'],
       2:['202505/ensemble_predictions.npz','202410/ensemble_predictions.npz','202410/member_seed42_predictions.npz'],
       3:['202410/member_seed43_predictions.npz','202410/member_seed44_predictions.npz']}
expected={'validation_predictions.npz':summary['validation_predictions_sha256']}
for row in summary['rows']:
    expected.update({row['month']+'/'+name:sha for name,sha in row['artifacts'].items()})
assert set(expected)=={name for names in parts.values() for name in names}
files=[root/'code/run_deadline_teacher_ensemble.py',root/'code/analyze_matched_coverage.py',*report.rglob('*.json')]
for rel in parts[number]:
    path=report/rel;assert hashlib.sha256(path.read_bytes()).hexdigest()==expected[rel];files.append(path)
files=sorted(set(files));manifest={str(p.relative_to(root)):dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files}
buffer=io.BytesIO()
with tarfile.open(fileobj=buffer,mode='w:gz') as archive:
    for path in files:archive.add(path,arcname=str(path.relative_to(root)),recursive=False)
blob=buffer.getvalue();(root/f'resumed_{part}_backup.tar.gz').write_bytes(blob)
print('RESUMED_ARCHIVE_BEGIN')
print(json.dumps(dict(part=part,bytes=len(blob),sha256=hashlib.sha256(blob).hexdigest(),files=manifest)))
print(base64.b64encode(blob).decode())
print('RESUMED_ARCHIVE_END')

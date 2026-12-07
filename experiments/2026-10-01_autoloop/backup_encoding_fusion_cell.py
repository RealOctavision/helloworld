import pathlib,json,hashlib,tarfile,base64,io,re
root=pathlib.Path('/content/quic_autoloop_20261001');part='encoding_fusion_r0_validation'
report=root/'deadline_encoding_fusion';summary=json.loads((report/'summary.json').read_text())
assert summary['status']=='stage_complete' and len(summary['rows'])==30
match=re.fullmatch(r'encoding_fusion_r([012])_(validation|202503|202504|202505)',part)
assert match,'Unknown backup part'
repeat,section=match.groups();repeat=int(repeat)
files=[root/'code/run_deadline_encoding_fusion.py',root/'code/benchmark_encoding_fusion.py',*report.rglob('*.json')]
if section=='validation':
    p=report/f'order{repeat}/validation_predictions.npz'
    record=next(x for x in summary['calibrations'] if x['repeat']==repeat)
    assert hashlib.sha256(p.read_bytes()).hexdigest()==record['predictions_sha256'];files.append(p)
rows=[r for r in summary['rows'] if r['repeat']==repeat and r['month']==('202410' if section=='validation' else section)]
assert len(rows)==(1 if section=='validation' else 3)
for row in rows:
    p=pathlib.Path(row['predictions_path'])
    assert hashlib.sha256(p.read_bytes()).hexdigest()==row['predictions_sha256'];files.append(p)
files=sorted(set(files));manifest={str(p.relative_to(root)):dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files}
buffer=io.BytesIO()
with tarfile.open(fileobj=buffer,mode='w:gz') as archive:
    for p in files:archive.add(p,arcname=str(p.relative_to(root)),recursive=False)
blob=buffer.getvalue();(root/f'resumed_{part}_backup.tar.gz').write_bytes(blob)
print('RESUMED_ARCHIVE_BEGIN')
print(json.dumps(dict(part=part,bytes=len(blob),sha256=hashlib.sha256(blob).hexdigest(),files=manifest)))
print(base64.b64encode(blob).decode())
print('RESUMED_ARCHIVE_END')

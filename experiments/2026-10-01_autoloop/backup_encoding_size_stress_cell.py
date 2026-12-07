import pathlib,json,hashlib,tarfile,base64,io
root=pathlib.Path('/content/quic_autoloop_20261001');part='encoding_size_202503_size0.95'
report=root/'deadline_encoding_size_stress';summary=json.loads((report/'summary.json').read_text())
assert summary['status']=='stage_complete' and len(summary['rows'])==18
assert part.startswith('encoding_size_')
month,variant=part.removeprefix('encoding_size_').split('_')
assert month in ['202503','202504','202505'] and variant in ['size0.95','size1.05']
rows=[r for r in summary['rows'] if r['month']==month and r['variant']==variant]
assert len(rows)==3 and {r['role'] for r in rows}=={'continuous','learned','ple'}
files=[root/'code/run_deadline_encoding_size_stress.py',root/'code/student_teacher_encoding.py',*report.rglob('*.json')]
for row in rows:
    p=pathlib.Path(row['predictions_path']);assert p.is_relative_to(report)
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

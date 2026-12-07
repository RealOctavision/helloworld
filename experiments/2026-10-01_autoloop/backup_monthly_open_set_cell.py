import pathlib,json,hashlib,tarfile,base64,io
root=pathlib.Path('/content/quic_autoloop_20261001')
part='monthly_open_set_1'
assert part in [f'monthly_open_set_{n}' for n in range(1,5)]
summary=json.loads((root/'monthly_open_set/summary.json').read_text())
assert summary['status']=='stage_complete' and len(summary['rows'])==16
start=4*(int(part.rsplit('_',1)[1])-1)
files=[root/'monthly_open_set'/name for name in ['summary.json','plan.json','progress.json']]
files += [root/'code/run_monthly_open_set.py']
for row in summary['rows'][start:start+4]:
    directory=root/'monthly_open_set'/row['month']/row['label']
    path=directory/'predictions.npz'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==row['predictions_sha256']
    files += [path,directory/'metrics.json',root/'evaluation'/f"open_set_{row['month']}.json"]
if start in [0,8]:
    files += [root/'monthly_open_set'/f"input_matches_{summary['rows'][start]['month']}.npz"]
files=sorted(set(files))
manifest={str(p.relative_to(root)):dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files}
buffer=io.BytesIO()
with tarfile.open(fileobj=buffer,mode='w:gz') as archive:
    for p in files:archive.add(p,arcname=str(p.relative_to(root)),recursive=False)
blob=buffer.getvalue();(root/f'resumed_{part}_backup.tar.gz').write_bytes(blob)
print('RESUMED_ARCHIVE_BEGIN')
print(json.dumps(dict(part=part,bytes=len(blob),sha256=hashlib.sha256(blob).hexdigest(),files=manifest)))
print(base64.b64encode(blob).decode())
print('RESUMED_ARCHIVE_END')

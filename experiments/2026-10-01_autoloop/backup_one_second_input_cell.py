import pathlib,json,hashlib,tarfile,base64,io
root=pathlib.Path('/content/quic_autoloop_20261001');part='one_second_1'
number=int(part.rsplit('_',1)[1]);assert 1<=number<=8
summary=json.loads((root/'one_second_input/summary.json').read_text());assert summary['status']=='stage_complete' and len(summary['rows'])==30
files=list((root/'one_second_input').glob('*.json'))+[root/'code/run_one_second_input.py']
for row in summary['rows'][(number-1)*4:number*4]:
    directory=root/'one_second_input'/row['month']/row['label'];p=directory/'predictions.npz'
    assert hashlib.sha256(p.read_bytes()).hexdigest()==row['predictions_sha256']
    files += [p,directory/'metrics.json']
files=sorted(set(files));assert sum(p.suffix=='.npz' for p in files)==(4 if number<8 else 2)
manifest={str(p.relative_to(root)):dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files}
buffer=io.BytesIO()
with tarfile.open(fileobj=buffer,mode='w:gz') as archive:
    for p in files:archive.add(p,arcname=str(p.relative_to(root)),recursive=False)
blob=buffer.getvalue();(root/f'resumed_{part}_backup.tar.gz').write_bytes(blob)
print('RESUMED_ARCHIVE_BEGIN')
print(json.dumps(dict(part=part,bytes=len(blob),sha256=hashlib.sha256(blob).hexdigest(),files=manifest)))
print(base64.b64encode(blob).decode())
print('RESUMED_ARCHIVE_END')

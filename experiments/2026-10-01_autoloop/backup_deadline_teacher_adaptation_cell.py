import pathlib,json,hashlib,tarfile,base64,io
root=pathlib.Path('/content/quic_autoloop_20261001');part='deadline_weights'
summary=json.loads((root/'deadline_teacher_adaptation/summary.json').read_text());assert summary['status']=='stage_complete' and len(summary['rows'])==12 and len(summary['training'])==2
files=list((root/'deadline_teacher_adaptation').glob('*.json'))+[root/'code/run_deadline_teacher_adaptation.py']
if part=='deadline_weights':
    for row in summary['training']:
        directory=pathlib.Path(row['run_dir']);assert hashlib.sha256((directory/'best.pt').read_bytes()).hexdigest()==row['record']['checkpoint_sha256']
        files += [p for p in directory.iterdir() if p.suffix in ['.json','.csv'] or p.name in ['best.pt','validation_predictions.npz']]
else:
    number=int(part.rsplit('_',1)[1]);assert part=='deadline_predictions_'+str(number) and 1<=number<=3
    for row in summary['rows'][(number-1)*4:number*4]:
        directory=root/'deadline_teacher_adaptation'/row['label']/row['input_mode']/row['month'];p=directory/'predictions.npz'
        assert hashlib.sha256(p.read_bytes()).hexdigest()==row['predictions_sha256']
        files += [p,directory/'metrics.json']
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

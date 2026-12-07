import pathlib,json,hashlib,tarfile,base64,io
root=pathlib.Path('/content/quic_autoloop_20261001');part='deadline_seed43_weights_1'
tokens=part.split('_');assert len(tokens)==4 and tokens[0]=='deadline' and tokens[1] in ['seed43','seed44']
seed=tokens[1];kind=tokens[2];number=int(tokens[3]);assert kind in ['weights','predictions'] and number in [1,2]
report=root/'deadline_teacher_seed_confirmation';folder=report/seed
summary=json.loads((folder/'summary.json').read_text());assert summary['status']=='stage_complete' and len(summary['rows'])==6
files=[root/'code/run_deadline_teacher_seed_confirmation.py',report/'plan.json',folder/'summary.json',folder/'preparation.json']
if kind=='weights':
    prep=json.loads((folder/'preparation.json').read_text())
    selected=[prep,summary['training'][0]] if number==1 else [summary['training'][1]]
    for row in selected:
        directory=pathlib.Path(row['run_dir']);assert hashlib.sha256((directory/'best.pt').read_bytes()).hexdigest()==row['record']['checkpoint_sha256']
        files += [p for p in directory.iterdir() if p.suffix in ['.json','.csv'] or p.name in ['best.pt','validation_predictions.npz']]
else:
    for row in summary['rows'][(number-1)*3:number*3]:
        directory=folder/row['label']/row['month'];p=directory/'predictions.npz'
        assert hashlib.sha256(p.read_bytes()).hexdigest()==row['predictions_sha256'];files += [p,directory/'metrics.json']
files=sorted(set(files));manifest={str(p.relative_to(root)):dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files}
buffer=io.BytesIO()
with tarfile.open(fileobj=buffer,mode='w:gz') as archive:
    for p in files:archive.add(p,arcname=str(p.relative_to(root)),recursive=False)
blob=buffer.getvalue();(root/f'resumed_{part}_backup.tar.gz').write_bytes(blob)
print('RESUMED_ARCHIVE_BEGIN')
print(json.dumps(dict(part=part,bytes=len(blob),sha256=hashlib.sha256(blob).hexdigest(),files=manifest)))
print(base64.b64encode(blob).decode())
print('RESUMED_ARCHIVE_END')

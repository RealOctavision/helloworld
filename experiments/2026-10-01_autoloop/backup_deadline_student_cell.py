import pathlib,json,hashlib,tarfile,base64,io
root=pathlib.Path('/content/quic_autoloop_20261001');part='deadline_student_weights'
report=root/'deadline_student_distillation';work=report/'work'
summary=json.loads((report/'summary.json').read_text());assert summary['status']=='stage_complete' and len(summary['rows'])==3
files=list(report.glob('*.json'))+[root/'code/run_deadline_student_distillation.py',work/'data_manifest.json']
if part=='deadline_student_weights':
    files += [work/'validation.npz',work/'january_rejector_train.npz']
    for row in summary['rows']:
        directory=pathlib.Path(row['run_dir']);assert hashlib.sha256((directory/'best.pt').read_bytes()).hexdigest()==row['record']['checkpoint_sha256']
        files += [p for p in directory.iterdir() if p.suffix in ['.json','.csv'] or p.name in ['best.pt','validation_predictions.npz']]
elif part=='deadline_student_inputs':
    p=work/'train_seed42.npz';assert hashlib.sha256(p.read_bytes()).hexdigest()==summary['plan']['inputs'][p.name]['cropped_sha256'];files.append(p)
else:
    number=int(part.rsplit('_',1)[1]);assert part=='deadline_student_predictions_'+str(number) and 1<=number<=3
    row=summary['rows'][number-1];directory=pathlib.Path(row['run_dir'])/'generalization'
    for month,r in row['months'].items():
        p=directory/f'open_set_{month}_1000ms/baseline_predictions.npz';assert hashlib.sha256(p.read_bytes()).hexdigest()==r['results']['baseline']['predictions_sha256']
    files += [p for p in directory.rglob('*') if p.is_file() and p.suffix in ['.json','.npz']]
files=sorted(set(files));manifest={str(p.relative_to(root)):dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files}
buffer=io.BytesIO()
with tarfile.open(fileobj=buffer,mode='w:gz') as archive:
    for p in files:archive.add(p,arcname=str(p.relative_to(root)),recursive=False)
blob=buffer.getvalue();(root/f'resumed_{part}_backup.tar.gz').write_bytes(blob)
print('RESUMED_ARCHIVE_BEGIN')
print(json.dumps(dict(part=part,bytes=len(blob),sha256=hashlib.sha256(blob).hexdigest(),files=manifest)))
print(base64.b64encode(blob).decode())
print('RESUMED_ARCHIVE_END')

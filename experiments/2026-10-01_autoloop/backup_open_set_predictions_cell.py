import pathlib, json, hashlib, tarfile, base64, io
root = pathlib.Path('/content/quic_autoloop_20261001')
part = 'open_set_predictions_1'
assert part in ['open_set_predictions_1', 'open_set_predictions_2']
summary = json.loads((root/'scaled_open_set/summary.json').read_text())
assert summary['status'] == 'stage_complete' and len(summary['rows']) == 8
start = 4 * (int(part.rsplit('_', 1)[1]) - 1)
files = [root/'scaled_open_set'/name for name in ['summary.json', 'plan.json', 'progress.json']]
files += [root/'code/run_scaled_open_set.py', root/'evaluation/open_set_manifest.json']
for row in summary['rows'][start:start+4]:
    directory = pathlib.Path(row['candidate']['run_dir'])/'generalization/open_set_202503'
    prediction = directory/'baseline_predictions.npz'
    assert hashlib.sha256(prediction.read_bytes()).hexdigest() == row['results']['baseline']['predictions_sha256']
    files += [prediction, *directory.glob('*.json')]
files = sorted(set(files))
assert sum(p.suffix == '.npz' for p in files) == 4
manifest = {str(p.relative_to(root)): dict(bytes=p.stat().st_size,
    sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files}
buffer = io.BytesIO()
with tarfile.open(fileobj=buffer, mode='w:gz') as archive:
    for p in files:
        archive.add(p, arcname=str(p.relative_to(root)), recursive=False)
blob = buffer.getvalue()
(root/f'resumed_{part}_backup.tar.gz').write_bytes(blob)
print('RESUMED_ARCHIVE_BEGIN')
print(json.dumps(dict(part=part, bytes=len(blob), sha256=hashlib.sha256(blob).hexdigest(), files=manifest)))
print(base64.b64encode(blob).decode())
print('RESUMED_ARCHIVE_END')

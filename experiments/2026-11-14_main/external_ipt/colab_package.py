import pathlib,json,hashlib,tarfile
root=pathlib.Path('/content/external_ipt');out=root/'training'
assert json.loads((out/'status.json').read_text())['state']=='complete'
results=json.loads((out/'results.json').read_text());assert len(results)==4
for r in results:
    f=out/f"{r['arm']}_s{r['seed']}"/'best.pt'
    with f.open('rb') as b:assert hashlib.file_digest(b,'sha256').hexdigest()==r['best_sha256']
archive=pathlib.Path('/content/external_ipt_results.tar.gz')
with tarfile.open(archive,'w:gz') as t:
    t.add(out,arcname='training');t.add(root/'job.log',arcname='job.log')
with archive.open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
print(json.dumps(dict(archive=str(archive),bytes=archive.stat().st_size,sha256=h)))

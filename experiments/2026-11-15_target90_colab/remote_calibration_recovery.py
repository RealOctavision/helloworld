from pathlib import Path
import tarfile,hashlib,subprocess,sys,json
r=Path('/content/target90');assert not r.exists()
v=json.loads(Path('/content/calibration_recovery_manifest.json').read_text())
a=Path('/content/calibration_recovery.tar.gz')
if not a.exists():
    parts=sorted(Path('/content').glob('cal90_part_*'));assert len(parts)==v['parts']
    with a.open('wb') as f:
        for p in parts:f.write(p.read_bytes())
assert a.stat().st_size==v['bytes'] and hashlib.file_digest(a.open('rb'),'sha256').hexdigest()==v['sha256']
r.mkdir()
with tarfile.open(a) as t:t.extractall(r,filter='data')
log=(r/'recovery3.log').open('w')
for args in [['restore_final_caches.py'],['fit_expert_gates.py','--arm','no_ipt'],['fit_expert_gates.py','--arm','with_ipt']]:
    p=subprocess.Popen([sys.executable,'-u',str(r/args[0]),*args[1:]],cwd=r,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
    for line in p.stdout:log.write(line);log.flush();print(line,end='',flush=True)
    assert p.wait()==0,args
    if args[0]=='fit_expert_gates.py':
        arm=args[-1];archive=Path(f'/content/gates_{arm}.tar.gz')
        paths=[r/'gates'/f'{arm}.json',r/'cache_recovery3_parity.json']
        for folder in ['runs','full_calibration','full_selection']:
            for d in (r/folder).glob(f'gate_{arm}_*'):
                paths.extend(p for p in d.rglob('*') if p.is_file() and p.name!='logits.npy')
        with tarfile.open(archive,'w:gz',compresslevel=2) as t:
            for p in paths:t.add(p,arcname=str(p.relative_to(r)))
        receipt=dict(path=str(archive),bytes=archive.stat().st_size,sha256=hashlib.file_digest(archive.open('rb'),'sha256').hexdigest())
        (r/f'gates_{arm}_receipt.json').write_text(json.dumps(receipt));print('GATES_BACKED',json.dumps(receipt),flush=True)
(r/'gates_complete.json').write_text(json.dumps(dict(complete=True,recovered_incarnation=3,test_accessed=False)))
print('CALIBRATION_RECOVERY_COMPLETE',flush=True)

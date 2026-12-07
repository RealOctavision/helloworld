from pathlib import Path
import tarfile,hashlib,subprocess,sys,json
r=Path('/content/target90');assert not (r/'final.pid').exists()
for name in ['fresh_complete.json','flow_complete.json','blend_complete.json','fresh_blend_complete.json','tree_complete.json','stats_tree_complete.json']:
 assert (r/name).exists(),name
f=r/'frozen_final.json';expected_freeze=(r/'frozen_final.sha256').read_text().strip();assert hashlib.file_digest(f.open('rb'),'sha256').hexdigest()==expected_freeze
frozen=json.loads(f.read_text());transport=json.loads((r/'test_transport_manifest.json').read_text());assert frozen['cohorts']==transport['cohorts']
parts=sorted(Path('/content').glob('test90_part_*'));assert len(parts)==46
archive=Path('/content/target90_test.tar.gz')
with archive.open('wb') as out:
 for p in parts:out.write(p.read_bytes())
assert archive.stat().st_size==transport['bytes']
assert hashlib.file_digest(archive.open('rb'),'sha256').hexdigest()==transport['sha256']
with tarfile.open(archive) as t:t.extractall(r,filter='data')
code="""from pathlib import Path
import subprocess,sys,json
r=Path('/content/target90')
for cohort in ['confirmation','xs_reference']:
 subprocess.run([sys.executable,'-u',str(r/'final_eval.py'),'--cohort',cohort],cwd=r,check=True)
(r/'final_complete.json').write_text(json.dumps({'complete':True,'models_frozen_before_test':True}))
subprocess.run([sys.executable,'-u',str(r/'build_model_bundle.py')],cwd=r,check=True)
subprocess.run([sys.executable,'-u',str(r/'verify_bundle.py')],cwd=r,check=True)
"""
(r/'run_final.py').write_text(code);log=(r/'final.log').open('w')
p=subprocess.Popen([sys.executable,'-u',str(r/'run_final.py')],cwd=r,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
(r/'final.pid').write_text(str(p.pid));print(json.dumps({'pid':p.pid,'frozen_sha256':expected_freeze,'test_bundle_verified':True}),flush=True)
for line in p.stdout:log.write(line);log.flush();print(line,end='',flush=True)
code=p.wait();log.close();assert code==0,code

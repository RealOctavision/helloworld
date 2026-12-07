TRANSPORT={'cohort': 'xs_reference', 'archive_name': 'xs_reference_test.tar.xz', 'bytes': 69234096, 'sha256': '344eebd77d4a4865973c223dd558ced207e048410b320a7cff2f29e525c000ba', 'compression_seconds': 123.1091527499957}
"""COHORT is supplied by the local launcher; same frozen evaluator for both."""
from pathlib import Path
import json,hashlib,tarfile,subprocess,sys
r=Path('/content/target90');f=r/'frozen_final.json'
assert hashlib.file_digest(f.open('rb'),'sha256').hexdigest()==(r/'frozen_final.sha256').read_text().strip()
cohort=TRANSPORT['cohort'];a=Path('/content')/TRANSPORT.get('archive_name',f'{cohort}_test.tar.gz')
assert a.stat().st_size==TRANSPORT['bytes'] and hashlib.file_digest(a.open('rb'),'sha256').hexdigest()==TRANSPORT['sha256']
with tarfile.open(a) as t:t.extractall(r,filter='data')
log=(r/'final.log').open('a')
def run(args):
    p=subprocess.Popen([sys.executable,'-u',str(r/args[0]),*args[1:]],cwd=r,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
    for line in p.stdout:log.write(line);log.flush();print(line,end='',flush=True)
    assert p.wait()==0,args
run(['final_eval.py','--cohort',cohort])
print('COHORT_EVALUATION_COMPLETE',cohort,flush=True)
if len(list((r/'final_test').rglob('evaluation.json')))==16:
    (r/'final_complete.json').write_text(json.dumps(dict(complete=True,models_frozen_before_test=True)))
    run(['build_model_bundle.py']);run(['verify_bundle.py'])

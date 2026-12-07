"""Evaluate frozen models only; no training, tuning, or candidate reselection."""
from pathlib import Path
import subprocess,sys,json
r=Path(__file__).resolve().parent
f=json.loads((r/'frozen_final.json').read_text())
if len(sys.argv)>1:
    group=sys.argv[1]
    for cohort in ['confirmation','xs_reference']:
        for rec in f['candidates']:
            if rec['scope']!=group:continue
            subprocess.run([sys.executable,'-u',str(r/'final_eval.py'),'--cohort',cohort,'--tag',rec['tag'],'--device','mps'],cwd=r,check=True)
    (r/f'local_{group}_complete.json').write_text(json.dumps(dict(complete=True,group=group,training=False)))
else:
    workers=[]
    for group in ['first30','whole_flow']:
        log=(r/f'local_final_{group}.log').open('w')
        p=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),group],cwd=r,stdout=log,stderr=subprocess.STDOUT)
        workers.append((group,p,log));print('LOCAL_EVAL_STARTED',group,p.pid,flush=True)
    for group,p,log in workers:
        rc=p.wait();log.close();assert rc==0,(group,rc)
    assert len(list((r/'final_test').rglob('evaluation.json')))==16
    (r/'final_complete.json').write_text(json.dumps(dict(complete=True,models_frozen_before_test=True,training_device='Colab L4',inference='Apple MPS CNN and CPU XGBoost')))
    subprocess.run([sys.executable,str(r/'build_model_bundle.py')],cwd=r,check=True)
    subprocess.run([sys.executable,'-u',str(r/'verify_local_bundle.py')],cwd=r,check=True)
    print('FINAL_EVALUATION_AND_BUNDLE_COMPLETE',flush=True)

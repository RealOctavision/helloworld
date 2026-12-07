"""Rebuild only artifacts not recovered locally; snapshot after every stage."""
from pathlib import Path
import subprocess,sys,json,time,os
r=Path(__file__).resolve().parent;seq=max([0]+[int(p.stem.rsplit('_',1)[1]) for p in r.glob('recovery_receipt_*.json')])

def run(args):
 print('RECOVERY_LAUNCH',args,flush=True)
 subprocess.run([sys.executable,'-u',str(r/args[0]),*args[1:]],cwd=r,check=True)
def dump(p,d):
 tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(d,indent=2)+'\n');tmp.replace(p)
def snapshot(stage):
 global seq
 seq+=1
 q=subprocess.run([sys.executable,str(r/'remote_backup.py')],cwd=r,capture_output=True,text=True,check=True);v=json.loads(q.stdout.strip().splitlines()[-1]);src=Path(v['path']);dest=Path(f'/content/recovery_backup_{seq:03d}.tar.gz');src.replace(dest)
 v.update(path=str(dest),sequence=seq,stage=stage,incarnation=2,created_utc=time.time())
 dump(r/f'recovery_receipt_{seq:03d}.json',v);dump(r/'recovery_latest.json',v);print('RECOVERY_SNAPSHOT',json.dumps(v),flush=True)

run(['restore_caches.py'])
for arm in ['no_ipt','with_ipt']:run(['blend_stats.py',str(r/'runs'/f'continue_mlp_30000_{arm}_s1815'),'--weights','.25'])
snapshot('cached validation evidence restored')
run(['run_fresh_campaign.py']);snapshot('missing fresh position model recovered')
for arm,scope in [('no_ipt','first30'),('with_ipt','whole_flow'),('with_ipt','first30')]:
 name=f'tree_residual_{scope}_30000_{arm}_s3815'
 if not (r/'full_selection'/name/'length_selection.json').exists():run(['train_residual_tree.py','--arm',arm,'--scope',scope])
 snapshot(f'residual tree recovered {scope} {arm}')
dump(r/'tree_complete.json',{'complete':True,'recovered_incarnation':2,'test_accessed':False})
for arm in ['no_ipt','with_ipt']:
 run(['train_stats_tree.py','--arm',arm]);snapshot(f'statistics tree and4blends recovered {arm}')
dump(r/'stats_tree_complete.json',{'complete':True,'recovered_incarnation':2,'test_accessed':False})
for arm in ['no_ipt','with_ipt']:
 run(['fit_expert_gates.py','--arm',arm]);snapshot(f'classwise calibration weights recovered {arm}')
dump(r/'gates_complete.json',{'complete':True,'recovered_incarnation':2,'test_accessed':False})
dump(r/'recovery_complete.json',{'complete':True,'incarnation':2,'test_accessed':False})
snapshot('complete');print('RECOVERY_COMPLETE',flush=True)

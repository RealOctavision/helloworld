"""Foreground Colab supervisor. Never releases/deletes an uncollected runtime."""
from pathlib import Path
from datetime import datetime, timezone
import argparse, fcntl, hashlib, json, os, signal, subprocess, sys, time, traceback
HERE=Path(__file__).resolve().parent

def utc():return datetime.now(timezone.utc).isoformat()
def dump(path,data):
 p=Path(path);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n');t.replace(p)
def read(path):return json.loads(path.read_text())
def timestamp(value):return datetime.fromisoformat(value.replace('Z','+00:00')).timestamp()
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--resume',action='store_true');a=ap.parse_args()
 lock=(HERE/'.supervisor.lock').open('a+')
 try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 except BlockingIOError:raise RuntimeError('Another foreground supervisor is already running; no duplicate launch')
 protocol=read(HERE/'protocol.json');budget=read(HERE/'run_budget.json');deadline=timestamp(budget['train_stop_utc']);end=timestamp(budget['gpu_release_deadline_utc'])
 if time.time()>=deadline:raise TimeoutError('Training deadline has expired; no start or resume permitted')
 assert deadline<end
 if (HERE/'results').exists() and not a.resume:raise FileExistsError('Existing results require explicit --resume, never implicit restart')
 if a.resume and not (HERE/'results/campaign_state.json').exists():raise FileNotFoundError('No campaign state to resume')
 for name,expected in read(HERE/'input_hashes.json').items():
  p=(HERE/name).resolve()
  assert p.is_relative_to(HERE.resolve()) and sha(p)==expected, 'Input SHA/path mismatch: '+name
 info={'state':'running','pid':os.getpid(),'started_utc':utc(),'train_stop_utc':budget['train_stop_utc'],'gpu_release_deadline_utc':budget['gpu_release_deadline_utc'],'gpu_started_utc':budget['gpu_started_utc'],'max_compute_units':27,'budget_sha256':sha(HERE/'run_budget.json'),'resume':a.resume,'protocol_sha256':sha(HERE/'protocol.json')}
 dump(HERE/'supervisor_status.json',info)
 def run_stage(stage,args):
  if time.time()>=deadline:raise TimeoutError('No new stage after training deadline')
  with (HERE/'campaign.log').open('a',buffering=1) as log:
   log.write('\nSUPERVISOR_START '+json.dumps({'stage':stage,'utc':utc()})+'\n')
   child=subprocess.Popen([sys.executable,'-u',str(HERE/'campaign.py'),'--train-stop-utc',budget['train_stop_utc']]+args,cwd=HERE,stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'))
   info.update(stage=stage,child_pid=child.pid);dump(HERE/'supervisor_status.json',info)
   print('SUPERVISOR_START',json.dumps(info),flush=True)
   stop_sent=None;last_print=0
   while child.poll() is None:
    now=time.time()
    if now>=deadline and stop_sent is None:
     child.send_signal(signal.SIGTERM);stop_sent=now
     info.update(watchdog='SIGTERM cooperative checkpoint requested',stop_requested_utc=utc());dump(HERE/'supervisor_status.json',info)
    if stop_sent is not None and now-stop_sent>=60:
     child.kill();info.update(watchdog='Killed only campaign child after60s checkpoint grace; preserve prior checkpoints');dump(HERE/'supervisor_status.json',info)
     child.wait(timeout=15);break
    if now-last_print>=15:
     current={'stage':stage,'child_pid':child.pid,'utc':utc()}
     p=HERE/'results/status.json'
     if p.exists():
      try:current['training']=read(p)
      except json.JSONDecodeError:pass
     print('SUPERVISOR_PROGRESS',json.dumps(current),flush=True);last_print=now
    time.sleep(1)
   return child.wait()
 state='failed';reason=None;code=None
 try:
  code=run_stage('cuda_smoke',['--smoke'])
  if code!=0:raise RuntimeError(f'Isolated CUDA smoke failed, exit{code}; formal training not started')
  code=run_stage('formal_training',['--resume'] if a.resume else [])
  status=read(HERE/'results/status.json') if (HERE/'results/status.json').exists() else {}
  state=status.get('state','failed')
  if state=='running':state='budget_stopped' if time.time()>=deadline else 'failed'
  if code not in [0,2]:reason=f'Child exited unexpectedly with{code}; preserve current checkpoints'
 except Exception:reason=traceback.format_exc();state='budget_stopped' if time.time()>=deadline else 'failed'
 finally:
  info.update(state=state,finished_utc=utc(),child_exit_code=code,reason=reason);dump(HERE/'supervisor_status.json',info)
  # Archive terminal evidence even if failure happened before campaign created output.
  import campaign
  campaign.OUT.mkdir(exist_ok=True)
  p=campaign.OUT/'status.json'
  if not p.exists() or read(p).get('state')=='running':
   dump(p,{'state':state,'reason':reason,'completed_fits':len(list(campaign.OUT.glob('*/metrics.json'))),'planned_fits':len(protocol['jobs']),'finished_utc':utc(),'incomplete_or_unstarted_jobs':[j['id'] for j in protocol['jobs'] if not (campaign.OUT/j['id']/'metrics.json').exists()]})
  for d in campaign.OUT.iterdir():
   if d.is_dir() and (not (HERE/'archives'/(d.name+'.zip')).exists() or not (d/'metrics.json').exists()):campaign.archive_job(d.name)
  campaign.operations_archive()
  print('SUPERVISOR_TERMINAL',json.dumps(info),flush=True)
 return 0 if state in ['completed','budget_limited_queue'] else 2

if __name__=='__main__':raise SystemExit(main())

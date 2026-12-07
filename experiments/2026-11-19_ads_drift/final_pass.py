"""Open the reserved cohort after the registered lock and evaluate the selected models."""
from shared import *
from concurrent.futures import ThreadPoolExecutor
from selection import CUTOFF,choose
from slim import package_for
import datetime,subprocess,time,hashlib,sys,os
def call(script,*args):subprocess.run([sys.executable,'-B',str(P/script),*args],check=True)
def evaluate_task(part,names):
    ev=local_evaluation();root=P/'cache'/part
    for name in dict.fromkeys(names):
        result=P/'scores'/part/(name+'.json');pred=root/(name+'_pred.npy')
        if result.exists() and pred.exists():continue
        pending=P/'cache'/'inflight_final_scores.json'
        if pending.is_file():
            worker=json.loads(pending.read_text()).get(part+'/'+name)
            if worker:
                while not result.is_file():
                    try:os.kill(worker,0)
                    except ProcessLookupError:break
                    except PermissionError:break
                    time.sleep(3)
                if result.is_file() and pred.is_file():continue
        if part=='test' and ('tls' in name or 'header' in name) and not (root/'tls_ready.json').exists():
            raise RuntimeError('Official source fields not fully joined')
        flag=root/('unscored_'+name[5:]+'.json')
        if part=='blind' and name.startswith('slim_') and flag.exists():
            status=json.loads(flag.read_text())
            assert status['sha256']==hashlib.sha256(package_for(name[5:]).read_bytes()).hexdigest()
            p=read(root,'unscored_'+name[5:]);np.save(pred,p)
            ev.inspect(part,name,p)
        else:ev.run(part,[name])
def run():
    while datetime.datetime.now(datetime.timezone.utc)<CUTOFF:time.sleep(min(15,max(.05,(CUTOFF-datetime.datetime.now(datetime.timezone.utc)).total_seconds())))
    choose(True);c=json.loads((P/'final_lock.json').read_text())
    teachers=list(dict.fromkeys([c['canonical'],c['extended'],c['header_only']]))
    compact=list(dict.fromkeys([c['student'],c['compact']]))
    # Isolate heavy NumPy/PyTorch runtimes in children; reserve resources for
    # the primary blind result and the actual independent package evaluation.
    def job(part,names):call('final_pass.py','score',part,*names)
    def per_teacher():
        job('blind',teachers+['base','fold_basic','fold_aligned'])
        call('locked_audit.py','blind',c['canonical'])
    def per_student():
        job('blind',compact)
        for name in c['controls']:
            if name.startswith('slim_'):job('blind',[name])
    def main_set():
        job('test',teachers+compact)
        call('locked_audit.py','test',c['canonical'])
        call('family_report.py','test',c['canonical'])
    def years():
        for year in ('week45','week47'):job(year,[c['canonical'],*compact,'slim_old'])
    errors=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        tasks=[pool.submit(f) for f in (per_teacher,per_student,main_set,years)]
        for k,f in enumerate(tasks):
            try:f.result()
            except Exception as exc:errors.append((k,str(exc)))
    if errors:raise ValueError(errors)
if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):
        if len(sys.argv)>1 and sys.argv[1]=='score':evaluate_task(sys.argv[2],sys.argv[3:])
        else:run()

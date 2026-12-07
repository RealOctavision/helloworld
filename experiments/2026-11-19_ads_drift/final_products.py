"""Build raw-flow classifiers and paired outcome summaries as their locked evaluations finish."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import sys,time,json,subprocess
P=Path(__file__).resolve().parent
def wait(*files):
    while not all((P/f).is_file() for f in files):time.sleep(4)
def call(script,*args):
    subprocess.run([sys.executable,'-B',str(P/script),*args],check=True)
def main():
    wait('final_lock.json');c=json.loads((P/'final_lock.json').read_text());t=c['canonical']
    def models():call('teacher_package.py')
    def portable():
        wait(*(f'scores/blind/{c[k]}.json' for k in ('canonical','student','compact')))
        call('deployment.py')
    def residual(part):
        wait(f'scores/{part}/{t}.json')
        call('remaining_errors.py',part,t)
        if part=='test':call('figures.py')
        for k in ('student','compact'):wait(f'scores/{part}/{c[k]}.json')
        call('comparisons.py',part,t)
    def headers():
        target=c['header_only'];wait(f'scores/blind/{target}.json')
        call('runtime_check.py','blind',target)
    def report():
        wait('teacher_package.json','deploy_package.json','deploy_benchmark.json',
             'audit/test_'+t+'.json','audit/blind_'+t+'.json','itc_service/'+t+'.json',
             'scores/test/'+t+'_remaining.json','scores/blind/'+t+'_remaining.json',
             'scores/week45/'+t+'.json','scores/week47/'+t+'.json')
        call('report.py')
    errors=[]
    with ThreadPoolExecutor(max_workers=6) as ex:
        futures={ex.submit(fn,*args):name for name,fn,args in [('teacher',models,()),('portable',portable,()),
             ('test',residual,('test',)),('blind',residual,('blind',)),('header',headers,()),('report',report,())]}
        for f in as_completed(futures):
            try:f.result();print('final delivery completed',futures[f],flush=True)
            except Exception as err:errors.append((futures[f],str(err)));print('final delivery failure',errors[-1],flush=True)
    if errors:raise ValueError(errors)
if __name__=='__main__':main()

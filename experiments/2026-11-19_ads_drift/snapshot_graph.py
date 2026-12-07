"""Lock a predefined top-edge update while the remaining large specialists are trained."""
from crossfit import *
import os,time
def make(kind,count):
    name=f'{kind}_first{count}';src=P/'runs'/('fold_'+kind+'_large');fallback=P/'runs'/('fold_'+kind+'_mid')
    dst=P/'runs'/('fold_'+name);dst.mkdir(exist_ok=True)
    if (dst/'lock.json').exists():return
    while not (src/'progress.json').exists() or not (fallback/'lock.json').exists():time.sleep(30)
    while True:
        doc=json.loads((src/'progress.json').read_text());found=doc['models']
        if len(found)>=count:break
        time.sleep(30)
    past=json.loads((fallback/'lock.json').read_text())['models']
    assert [r['key'] for r in past[:count]]==[r['key'] for r in found[:count]]
    models=found[:count]+past[count:]
    for j,rec in enumerate(models):
        k=rec['key'];dest=dst/f'{k}.txt';origin=(src if j<count else fallback)/f'{k}.txt'
        if not dest.exists():os.link(origin,dest)
    pieces=edge_scores('valid',name,models,kind);b=read(P/'cache/valid','score').argmax(1);y=read(P/'cache/valid','y');opts=[]
    for rule in ['closest','attenuate','all']:
        for reg in [.15,1.,4.]:
            delta=solve(pieces,rule,reg)
            for w in [.5,.85,1.2,1.6]:
                m=measure(y,apply_delta(b,pieces,delta,w));opts.append(dict(rule=rule,reg=reg,w=w,acc=m['accuracy'],f1=m['macro_f1']))
    best=max(opts,key=lambda v:v['acc']);fair=max(opts,key=lambda v:v['f1'])
    dump(dst/'lock.json',dict(choice=best,balanced=fair,options=opts,models=models,feature_kind=kind,large_edges=count,fallback=fallback.name))
    print('snapshot',name,best,fair,flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=2):make(sys.argv[1],int(sys.argv[2]))

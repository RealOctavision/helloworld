"""Evaluate complete exported packages on the fixed full development population."""
from shared import *
from slim import D,package_for,score
import hashlib

def assess(name):
    path=package_for(name);target=D/(name+'.package_dev.json')
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    if target.exists() and json.loads(target.read_text())['sha256']==digest:return
    done=D/(name+'.done.json');meta=json.loads(done.read_text()) if done.exists() else {}
    if 'full_dev_accuracy' in meta and meta['bytes']==path.stat().st_size:
        acc=meta['full_dev_accuracy'];f1=meta['full_dev_macro_f1']
    else:
        result=measure(read(P/'cache/valid','y'),score('valid',name))
        acc=result['accuracy'];f1=result['macro_f1']
    dump(target,dict(model='slim_'+name,rows=len(read(P/'cache/valid','y')),sha256=digest,bytes=path.stat().st_size,acc=acc,f1=f1))
    print(name,acc,f1,flush=True)
if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):
        for name in sys.argv[1:]:assess(name)

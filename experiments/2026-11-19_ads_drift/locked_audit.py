"""Apply the prior 500-reviews policy, unchanged, to a frozen prediction file."""
from shared import *
from sequence import source
import hashlib
import importlib.util

OLD=P.parent/'2026-11-18_audit_transfer'
sys.path.insert(0,str(OLD))
spec=importlib.util.spec_from_file_location('audit_transfer_fixed',OLD/'evaluate.py')
policy=importlib.util.module_from_spec(spec);spec.loader.exec_module(policy)

def run(part,name):
    root=P/'cache'/part
    ix,x,s,e=source(part);y=read(root,'y');pred=read(root,name+'_pred')
    day=read(folder('test'),'day') if part=='test' else read(root,'day')
    byte_source=folder('test') if part=='test' else root
    exact=read(byte_source,'bytes') if (byte_source/'bytes.npy').exists() else None
    month=day.astype('datetime64[D]').astype('datetime64[M]');out=[]
    for mo in np.unique(month):
        at=np.flatnonzero(month==mo)
        if len(at)<500:continue
        b=exact[at] if exact is not None else s[ix[at],:2].astype('f8').sum(1)
        result=policy.month_eval(b,pred[at],y[at],int(str(mo).replace('-','')),LABELS)
        out.append(result)
    d=P/'audit';d.mkdir(exist_ok=True);entry=dict(part=part,model=name,rows=len(y),monthly=out,exact_byte_counters=exact is not None,
        definition='Service byte-share total variation in percentage points after checking exactly 500 flows',
        source_sha256=hashlib.sha256((OLD/'evaluate.py').read_bytes()).hexdigest())
    dump(d/(part+'_'+name+'.json'),entry)
    print(part,name,'wins',sum(v['methods']['fixed']['gain']>0 for v in out),'/',len(out),flush=True)

if __name__=='__main__':run(*sys.argv[1:])

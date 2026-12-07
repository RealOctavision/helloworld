"""Replay the unmodified monthly byte-audit policy on the new research and lightweight cohorts."""
from collections import defaultdict
from history_rows import D,M
from shared import *
from locked_audit import policy
import tables,hashlib
def build():
    jobs={}
    for part in ['fresh2','fresh4']:
        ids=read(D,part+'_id');order=np.argsort(ids);jobs[part]=(ids[order],order,np.zeros(len(ids),'u8'),np.zeros(len(ids),bool))
    with tables.open_file(M) as h:
        for n in h.root.flows._f_iter_nodes():
            ids=n.col('ID');b=n.col('BYTES').astype('u8')+n.col('BYTES_REV').astype('u8')
            for sid,order,out,seen in jobs.values():
                at=np.searchsorted(sid,ids).clip(0,len(sid)-1);ok=sid[at]==ids;r=order[at[ok]];assert not seen[r].any();seen[r]=True;out[r]=b[ok]
    for part,(_,__,out,seen) in jobs.items():
        assert seen.all();np.save(D/(part+'_true_bytes.npy'),out)
def run():
    if not (D/'fresh4_true_bytes.npy').exists():build()
    report={}
    for part,name in [('fresh2','teacher_chosen'),('fresh4','packed_under180k')]:
        p=read(D,part+'_'+name+'_pred');y=read(D,part+'_y');b=read(D,part+'_true_bytes');t=read(D,part+'_start').astype('datetime64[s]').astype('datetime64[M]');months=[]
        for m in np.unique(t):
            r=np.flatnonzero(t==m)
            if len(r)>=500:months.append(policy.month_eval(b[r],p[r],y[r],int(str(m).replace('-','')),LABELS))
        report[part]=dict(model=name,rows=len(y),monthly=months,wins=sum(v['methods']['fixed']['gain']>1.e-9 for v in months))
    dump(D/'fixed_review.json',report)
if __name__=='__main__':run()

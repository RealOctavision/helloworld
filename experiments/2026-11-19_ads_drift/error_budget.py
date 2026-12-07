"""Attribute remaining errors to the shortlist, margin gate, and learned edges."""
from shared import *
from collections import Counter

def run(part,name):
    root=P/'cache'/part;z=read(root,'score');y=read(root,'y');pred=read(root,name+'_pred')
    cfg=json.loads((P/'runs'/name.partition('-')[0]/'lock.json').read_text());known={a['key'] for a in cfg['models']}
    count=Counter();cm=np.zeros((53,53),'i8');ranks=Counter();bylength=Counter()
    for lo in range(0,len(y),8192):
        sl=slice(lo,lo+8192);b=z[sl];o=np.argsort(-b,axis=1,kind='stable');yy=y[sl];pp=pred[sl];wrong=pp!=yy
        rank=(o==yy[:,None]).argmax(1);rows=np.arange(len(o));gap=b[rows,o[:,0]]-b[rows,o[:,1]]
        ygap=b[rows,o[:,0]]-b[rows,yy]
        i=np.minimum(yy.astype('i4'),o[:,0]);j=np.maximum(yy.astype('i4'),o[:,0]);supported=np.isin(i*53+j,list(known))
        categories=np.select([rank>=4,gap>=8,ygap>=11,(rank>0)&~supported],['outside_four','first_margin_8','true_margin_11','no_direct_edge'],'exposed')
        for group,n in zip(*np.unique(categories[wrong],return_counts=True)):count[str(group)]+=int(n)
        for k in [1,2,4,8,16,53]:ranks[k]+=int((rank<k).sum())
        cm+=np.bincount(yy[wrong].astype('i4')*53+pp[wrong],minlength=2809).reshape(53,53)
    top=np.argsort(-cm.reshape(-1),kind='stable')[:30];cases=[dict(actual=LABELS[k//53],prediction=LABELS[k%53],errors=int(cm.flat[k])) for k in top]
    dst=P/'scores'/part;dump(dst/(name+'_error_budget.json'),dict(rows=len(y),error_partition=count,oracle_top_k=ranks,remaining_pairs=cases))
    print(part,name,'errors',count,'ceiling',ranks[4]/len(y),flush=True)

if __name__=='__main__':run(*sys.argv[1:])

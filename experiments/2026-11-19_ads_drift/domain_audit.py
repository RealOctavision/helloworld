"""Retrospective error rates by label family, held out from every classifier input."""
from shared import *
from restore_fields import AD_FAMILIES
from breakdown import write_rows as table
from sequence import source

def run(part):
    path=P/'cache'/part;root=P/'scores'/part;root.mkdir(exist_ok=True,parents=True)
    y=read(path,'y');p=read(path,'score').argmax(1);fam=read(path,'audit_family')
    sub=read(path,'audit_subtype');train=read(P/'cache/train','subtype')
    ty=read(P/'cache/train','y');ix,x,s,e=source(part);m=np.repeat(False,len(y));rowsout=[];stats=[]
    for tag,(actual,pred) in enumerate(PAIRS):
        truth=y==actual;wrong=truth&(p==pred);ids=np.flatnonzero(truth)
        # Show only public, predefined advertising domains or frequency bands of
        # anonymized subtypes, never names belonging to the default background.
        group=sub[ids,1];stored=train[ty==actual,1];u,c=np.unique(stored,return_counts=True)
        pos=np.minimum(np.searchsorted(u,group),len(u)-1);frequency=np.where(u[pos]==group,c[pos],0)
        uf,cf=np.unique(group,return_counts=True);indices=np.searchsorted(uf,group)
        misses=np.bincount(indices,weights=wrong[ids],minlength=len(uf));descending=np.argsort(-misses,kind='stable')
        stats.append(dict(from_label=LABELS[actual],to_label=LABELS[pred],flows=len(ids),errors=int(wrong.sum()),
            observed_subtypes=len(uf),top_five_error_share=misses[descending[:5]].sum()/max(1,wrong.sum()),
            top_five_support_share=cf[descending[:5]].sum()/len(ids)))
        groups=[('training_frequency',band,mask) for band,mask in [
            ('absent',frequency==0),('1-9',(frequency>=1)&(frequency<10)),
            ('10-99',(frequency>=10)&(frequency<100)),('100-999',(frequency>=100)&(frequency<1000)),
            ('1000+',frequency>=1000)]]
        if actual==GROUP[0]:
            groups.extend(('registered_domain_group',s.decode() if j else 'other',fam[ids]==j) for j,s in enumerate([b'',*AD_FAMILIES]))
        for kind,label,mask in groups:
            n=mask.sum()
            if not n:continue
            err=wrong[ids[mask]].sum()
            rowsout.append(dict(truth=LABELS[actual],prediction=LABELS[pred],dimension=kind,value=label,
                flows=int(n),errors=int(err),conditional_error_rate=float(err/n)))
    table(root/'domain_directions.csv',rowsout);dump(root/'domain_audit.json',stats)

if __name__=='__main__':
    for part in sys.argv[1:]:run(part)

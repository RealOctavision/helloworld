"""Zero-adaptation transfer of the actual 53-output classifier across five external setups."""
from shared import *
from classifier import FlowClassifier
from slim import package_for,AppClassifier
from itc_sources import D
def met(y,p,labels):
    cm=np.bincount(y.astype('i8')*53+p,minlength=2809).reshape(53,53)
    den=cm.sum(0)+cm.sum(1);f=2*cm.diagonal()/np.maximum(1,den)
    return dict(accuracy=float((y==p).mean()),f1_supported=float(f[labels].mean()),support=len(labels),correct=int((y==p).sum()),
         true_as_pred={LABELS[c]:dict(rows=int(cm[c].sum()),correct=int(cm[c,c])) for c in labels})
def one(y,p,old,cap):
    labs=np.unique(y);a=met(y,p,labs);before=met(y,old,labs);a['control_accuracy']=before['accuracy'];a['control_f1_supported']=before['f1_supported']
    captures,idx=np.unique(cap,return_inverse=True);n=len(captures);a['captures']=n;a['rows']=len(y)
    rng=np.random.default_rng(206182+n);draw=rng.multinomial(n,np.full(n,1/n),size=1500)
    def bootstrap(v):
        key=(idx*53+y.astype('i8'))*53+v;cm=np.bincount(key,minlength=n*2809).reshape(n,53,53)
        t=draw@np.diagonal(cm,axis1=1,axis2=2);den=draw@(cm.sum(1)+cm.sum(2));ns=draw@cm.sum((1,2))
        return np.column_stack([t.sum(1)/ns,(2*t/np.maximum(den,1))[:,labs].mean(1)])
    ci=np.quantile(100*(bootstrap(p)-bootstrap(old)),[.025,.975],axis=0).T
    a.update(paired_capture95_pp=ci,delta_accuracy_pp=100*(a['accuracy']-before['accuracy']),delta_f1_pp=100*(a['f1_supported']-before['f1_supported']))
    return a
def run(names):
    with np.load(D/'cohort.npz') as z:d=dict(z)
    x,s,e,y,cap,site=(d[k] for k in ['X','s','extra','y','capture','site']);root=ApplicationClassifier()
    old=root.predict(x,s,e)
    for name in names:
        if name=='base':pred=old
        elif name.startswith('slim_'):pred=AppClassifier(package_for(name[5:])).predict(x,s)
        else:pred=FlowClassifier(name,root).predict(x,s,e)
        parts={'all':np.ones(len(y),bool),'new_CD':np.isin(site,['C','D']),'exact_only':d['historical']==1}
        parts.update({m:site==m for m in 'ABCDE'})
        out=dict(model=name,trained_external_rows=0,classification_outputs=53,sets={})
        for tag,mask in parts.items():
            if np.any(mask):out['sets'][tag]=one(y[mask],pred[mask],old[mask],cap[mask])
        dump(D/(name+'.json'),out);print('external service test',name,out['sets']['all']['rows'],out['sets']['all']['accuracy'],flush=True)
if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):
        if len(sys.argv)>1:names=sys.argv[1:]
        else:
            c=json.loads((P/'final_lock.json').read_text());names=[c[k] for k in ('canonical','student','compact')]
        run(list(dict.fromkeys(names)))

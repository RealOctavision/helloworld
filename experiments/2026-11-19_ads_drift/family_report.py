"""Count all actual 53-way outcomes within fixed, public measurement-service families."""
from shared import *
from metadata import hcodes
from sequence import source
from sklearn.metrics import roc_auc_score
table=local_evaluation().table

def groups(root):
    domain=read(root,'audit_subtype');y=read(root,'y');out={}
    for name,col,key,parent in [
        ('Ads / app-measurement.com',0,b'app-measurement.com',GROUP[0]),
        ('Ads / doubleclick.net',0,b'doubleclick.net',GROUP[0]),
        ('Google background / region#.analytics.google.com',1,b'region1.analytics.google.com',GROUP[2]),
        ('Default / app-analytics-services.com',0,b'app-analytics-services.com',GROUP[1]),
        ('Default / adtrafficquality.google',0,b'adtrafficquality.google',GROUP[1])]:
        val=hcodes(np.array([key],dtype='S50'))[0,col]
        out[name]=(y==parent)&(domain[:,col]==val)
    for c in GROUP:
        names=np.column_stack(list(out.values())).any(1)
        out[LABELS[c]+' / remaining']=(y==c)&~names
    return out

def scores(root,rows,model,i,j):
    b=read(root,'score');out=[]
    graph=read(root,'graph_'+model[5:].partition('-')[0]+('_balanced' if model.endswith('-balanced') else '_choice')) if model.startswith('fold_') else None
    from scipy.special import logsumexp
    for lo in range(0,len(rows),8192):
        at=rows[lo:lo+8192];q=b[at].copy()
        if graph is not None:
            ids=np.argsort(-q,kind='stable')[:,:4];before=np.take_along_axis(q,ids,1);after=before+graph[at]
            after+=logsumexp(before,axis=1,keepdims=True)-logsumexp(after,axis=1,keepdims=True);np.put_along_axis(q,ids,after,1)
        out.append(q[:,i]-q[:,j])
    return np.concatenate(out)

def run(part,model):
    root=P/'cache'/part;dst=P/'scores'/part;y=read(root,'y');base=read(root,'score').argmax(1)
    p=read(root,model+'_pred');data=groups(root);ix,x,st,e=source(part)
    day=read(folder(part),'day') if part=='test' else read(root,'day')
    result=[];rng=np.random.default_rng(77331);rngdays=np.unique(day)
    draws=rng.multinomial(len(rngdays),np.full(len(rngdays),1/len(rngdays)),size=1000)
    for name,mask in data.items():
        at=np.flatnonzero(mask);actual=int(y[at[0]]) if len(at) else -1
        if not len(at):continue
        tags=[('all',np.ones(len(at),bool)),('under20',((x[ix[at],1]!=0).sum(1)<20)),
              ('20-29',((x[ix[at],1]!=0).sum(1)>=20)&((x[ix[at],1]!=0).sum(1)<30)),
              ('30',((x[ix[at],1]!=0).sum(1)==30))]
        for tag,sel in tags:
            rows=at[sel]
            if not len(rows):continue
            di=np.searchsorted(rngdays,day[rows]);n=np.bincount(di,minlength=len(rngdays))
            for target in np.unique(np.r_[GROUP,actual]):
                old=base[rows]==target;new=p[rows]==target
                net=np.bincount(di,weights=new.astype(int)-old.astype(int),minlength=len(n))
                diff=100*(draws@net)/np.maximum(1,draws@n);ci=np.quantile(diff,[.025,.975])
                result.append(dict(family=name,visible_packets=tag,truth=LABELS[actual],prediction=LABELS[target],rows=len(rows),
                    baseline_count=int(old.sum()),model_count=int(new.sum()),baseline_rate=float(old.mean()),model_rate=float(new.mean()),
                    rate_change_pp=float(100*(new.mean()-old.mean())),ci_lo_pp=ci[0],ci_hi_pp=ci[1]))
    table(dst/(model+'_family_outcomes.csv'),result)
    if model.startswith('fold_') or model=='base':
        names=list(data);comparisons=[]
        for a,jtarget in [(0,2),(0,3),(0,4),(1,2),(1,3)]:
            left,right=names[a],names[jtarget];rows=np.flatnonzero(data[left]|data[right])
            i=int(y[np.flatnonzero(data[left])[0]]);j=int(y[np.flatnonzero(data[right])[0]])
            length=(x[ix[rows],1]!=0).sum(1);z=scores(root,rows,model,i,j);tag=data[left][rows]
            for title,sel in [('all',np.ones(len(rows),bool)),('under20',length<20),('20-29',(length>=20)&(length<30)),('30',length==30)]:
                if len(np.unique(tag[sel]))<2:continue
                comparisons.append(dict(left=left,right=right,visible_packets=title,n_left=int(tag[sel].sum()),
                    n_right=int((~tag[sel]).sum()),auc=float(roc_auc_score(tag[sel],z[sel]))))
        table(dst/(model+'_pair_auc.csv'),comparisons)
    print('family outcomes',part,model,len(result),flush=True)

if __name__=='__main__':run(*sys.argv[1:])

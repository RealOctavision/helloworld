"""Hold every directional packet-size multiset fixed while changing just its assignment to time slots."""
from explain_pairs import parts, select, landmarks, TASKS
from shared import P, LABELS, GROUP, folder, read, dump, setup, threadpool_limits
from sklearn.metrics import roc_auc_score
import lightgbm as lgb
import numpy as np
import sys
OUT=P/'family_rules'
def reassign(x,mode,ids):
    if mode=='observed':return x
    if mode=='ascending':
        from packet_landmarks import ascending
        return ascending(x)
    v=x.copy();sign=x[:,1];sizes=x[:,2];rows=np.arange(len(x))[:,None];pos=np.arange(x.shape[2])[None,:]
    # A per-row shuffle depends only on the same input sizes and packet positions.
    # The evaluation cohort index is used only to identify rows when gathering raw data.
    key=(np.abs(x[:,2]).astype('u8')*(np.arange(30,dtype='u8')+1)**3).sum(1)
    key^=(key>>np.uint64(17));key*=np.uint64(104729)
    ran=(key[:,None]+np.uint64(0x9e3779b97f4a7c15)*(pos.astype('u8')+1))
    ran^=ran>>np.uint64(30);ran*=np.uint64(0xbf58476d1ce4e5b9);ran^=ran>>np.uint64(27)
    for side in (-1,1):
        active=sign==side;extent=active.sum(1);seq=np.argsort(~active,axis=1,kind='stable')
        order=np.argsort(np.where(active,ran,np.uint64(2**64-1)),axis=1,kind='stable')
        ok=pos<extent[:,None];ri,col=np.nonzero(ok)
        v[ri,2,seq[ri,col]]=sizes[ri,order[ri,col]]
    return v
def matrix(d,ids,mode):
    ix,x,s,_,_,_=d;out=[]
    for q in np.array_split(ids,max(1,(len(ids)+4095)//4096)):
        xx=x[ix[q]];xx=reassign(xx,mode,q);a=landmarks(xx,s[ix[q]])[0];out.append(a)
    return np.concatenate(out)
def run(task):
    tr=[parts(k) for k in ('train','trainplus')];case=[select(task,d,45000) for d in tr]
    q=parts('test');sel,y=select(task,q);days=read(folder('test'),'day')[sel]
    di=np.unique(days,return_inverse=True)[1];n=di.max()+1;rng=np.random.default_rng(680282)
    w=np.vstack([np.ones(n),rng.multinomial(n,np.full(n,1/n),size=1200)])
    preds={};stats={};draws={};obs_lengths=(q[1][q[0][sel],1]!=0).sum(1)
    for mode in ('observed','permuted','ascending'):
        mat=np.concatenate([matrix(d,ids,mode) for d,(ids,ys) in zip(tr,case)])
        label=np.concatenate([ys for _,ys in case])
        weights=.5*len(label)/np.bincount(label.astype(int))[label.astype(int)]
        train=lgb.Dataset(mat,label=label,weight=weights)
        model=lgb.train(dict(objective='binary',num_leaves=19,min_data_in_leaf=110,learning_rate=.055,
            feature_fraction=.9,max_bin=75,verbosity=-1,seed=4729,num_threads=2,force_col_wise=True),train,num_boost_round=140)
        p=model.predict(matrix(q,sel,mode),num_threads=2);p0=p>=.5
        stats[mode]={};draws[mode]={}
        for tag,mask in [('all',np.ones(len(y),bool)),('20_29',(obs_lengths>=20)&(obs_lengths<30))]:
            num=[];tot=[]
            for side in (False,True):
                hit=mask&(y==side);tot.append(w@np.bincount(di[hit],minlength=n))
                num.append(w@np.bincount(di[hit&(p0==y)],minlength=n))
            bal=(np.asarray(num)/np.maximum(1,tot)).mean(0);draws[mode][tag]=bal
            stats[mode][tag]=dict(rows=int(mask.sum()),auc=roc_auc_score(y[mask],p[mask]),balanced_accuracy=bal[0])
    for mode in ('ascending','permuted'):
        for tag in draws['observed']:
            delta=100*(draws['observed'][tag]-draws[mode][tag])
            stats[mode][tag]['observed_minus_control_pp']=delta[0];stats[mode][tag]['day95_pp']=np.quantile(delta[1:],[.025,.975])
    dump(OUT/('order_control_'+task+'.json'),stats);print(task,stats,flush=True)
def scope():
    ix,x,s,y,f,pair=parts('test');pred=read(P/'cache/test','score').argmax(1);mask=np.zeros(len(ix),bool)
    for lo in range(0,len(ix),8192):
        raw=ix[lo:lo+8192];xx=x[raw];sz=xx[:,2];eligible=(xx[:,1]==1)&(sz>383);cols=eligible.argmax(1)
        mask[lo:lo+len(raw)]=eligible.any(1)&(sz[np.arange(len(raw)),cols]>1215)&(s[raw,20]<=1.6054804921150208)
    out={}
    for title,z in [('all',np.ones(len(y),bool)),('ads_default_close',pair==min(GROUP[0],GROUP[1])*53+max(GROUP[0],GROUP[1]))]:
        group=mask&z;uu,cc=np.unique(y[group],return_counts=True);rec={LABELS[u]:int(c) for u,c in zip(uu,cc)}
        p=pred.copy();p[group]=GROUP[0];out[title]=dict(rows=int(z.sum()),rule_matched=int(group.sum()),class_counts=rec,original_correct=int((pred[group]==y[group]).sum()),override_correct=int((p[group]==y[group]).sum()),net_correct=int((p[group]==y[group]).sum()-(pred[group]==y[group]).sum()))
    dump(OUT/'rule_scope.json',out)
if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):
        for name in sys.argv[1:]:
            if name=='scope':scope()
            else:run(name)

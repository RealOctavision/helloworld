"""Fit cross-capture service verification on source setups, then score new mobile setups C and D."""
from itc_adapt import D,inputs,unit,projected,groups
from itc_score import one,met
from domain_pair import embedding,encoder
from explain_pairs import landmarks
from order_controls import reassign
from shared import np,setup,dump,threadpool_limits
from scipy.special import softmax,logsumexp
from sklearn.linear_model import LogisticRegression
import itertools
def observations(v):
    x=v['X'].astype('f4');s=v['s'].astype('f4');z,h,shape=inputs(x,s,v['extra'].astype('f4'))
    net=encoder();e=x.copy();e[:,:,8:]=0;l=np.zeros_like(x);l[:,:,:22]=x[:,:,8:]
    bag=landmarks(reassign(x,'ascending',None),s)[0]
    return z,[unit(h),unit(embedding(net,e)),unit(embedding(net,l))],shape,bag
def methods(v,z,views,shape,bag,train,target,save_bank=None):
    y=v['y'][train];cap=v['capture'][train];site=v['site'][train]
    matrices=[]
    for a in [*views,projected(shape,train),projected(bag,train)]:
        a=a.astype('f4');matrices.append(a@a[train].T)
    mats=np.stack(matrices,axis=2)
    labs=np.unique(y);prior=softmax(z[target],axis=1);res={}
    ds=cap[:,None]!=cap[None,:];different=site[:,None]!=site[None,:];same=y[:,None]==y[None,:]
    sims=mats[train,:,0];rows,cols=np.nonzero(ds&different)
    for mode in ('full','views','verify','hard_rivals'):
        if mode=='full':evidence=mats[target,:,0]
        elif mode=='views':evidence=mats[target].mean(2)
        else:
            jj,kk=rows,cols;truth=same[jj,kk];f=mats[train[jj],kk];weights=np.ones(len(jj))
            if mode=='hard_rivals':
                # Count the most similar source capture of each rival service once per query.
                near=np.zeros(len(jj),bool)
                for j in np.unique(jj):
                    ix=np.flatnonzero(jj==j)
                    for c in np.unique(y[kk[ix]]):
                        iy=ix[y[kk[ix]]==c];seen=set()
                        for k in iy[np.argsort(-sims[j,kk[iy]],kind='stable')]:
                            if cap[kk[k]] in seen:continue
                            seen.add(cap[kk[k]]);near[k]=True
                            if len(seen)>=3:break
                f,truth=f[near],truth[near];weights=weights[near]
            clf=LogisticRegression(C=3,solver='lbfgs',max_iter=300,class_weight='balanced').fit(f,truth,sample_weight=weights)
            if save_bank is not None and mode==save_bank[0]:
                pars=dict(coef=clf.coef_[0],intercept=clf.intercept_[0],temperature=save_bank[1],mix=save_bank[2])
                for j,a in enumerate(views):pars['v'+str(j)]=a[train]
                for j,a in enumerate([shape,bag],3):
                    lo,hi=np.percentile(a[train],[25,75],axis=0)
                    pars['v'+str(j)]=projected(a,train)[train];pars['center'+str(j)]=np.median(a[train],axis=0);pars['spread'+str(j)]=np.maximum(hi-lo,.25)
                np.savez_compressed(D/'verification_bank.npz',**pars)
            evidence=clf.decision_function(mats[target].reshape(-1,mats.shape[2])).reshape(len(target),-1)
            evidence/=max(.05,np.linalg.norm(clf.coef_))
        for temp,mix in itertools.product((.035,.075,.15),(.7,.9,.98)):
            sc=np.full((len(target),53),-1e5,'f4')
            for c,cc in groups(y,cap):
                top=np.sort(np.column_stack([evidence[:,q].max(1) for q in cc]),axis=1)[:,-5:]
                sc[:,c]=logsumexp(top/temp,axis=1)-np.log(top.shape[1])
            res[(mode,temp,mix)]=(mix*softmax(sc,axis=1)+(1-mix)*prior).argmax(1)
    return res
def run():
    with np.load(D/'cohort.npz') as a:v=dict(a)
    y=v['y'];site=v['site'];cap=v['capture'];z,views,f,b=observations(v);src=np.flatnonzero(np.isin(site,list('ABE')));dst=np.flatnonzero(np.isin(site,list('CD')))
    records={};pieces={}
    for name in 'ABE':
        tr=src[site[src]!=name];hold=src[site[src]==name];out=methods(v,z,views,f,b,tr,hold)
        for k,pred in out.items():pieces.setdefault(k,[]).append((y[hold],pred))
    for k,entries in pieces.items():
        yy=np.concatenate([t[0] for t in entries]);p=np.concatenate([t[1] for t in entries]);v0=met(yy,p,np.unique(y[src]));records[k]=[v0['accuracy'],v0['f1_supported']]
    modes=('full','views','verify','hard_rivals');chosen={m:max((k for k in pieces if k[0]==m),key=lambda k:records[k]) for m in modes}
    winner=max(chosen,key=lambda m:records[chosen[m]])
    dump(D/'similarity_lock.json',dict(source='A B E only',target='C D',winner=winner,source_rows=len(src),configs={m:dict(setting=k,acc_f1=records[k]) for m,k in chosen.items()}))
    p=methods(v,z,views,f,b,src,dst,chosen[winner]);np.save(D/'verification_prediction.npy',p[chosen[winner]])
    with np.load(D/'adapt_predictions.npz') as old:
        assert np.array_equal(dst,old['rows']);ref=old['capture'].copy()
    report={}
    for name,rows in [('C',site[dst]=='C'),('D',site[dst]=='D'),('CD',np.ones(len(dst),bool))]:
        rr=dst[rows];report[name]={m:one(y[rr],p[k][rows],ref[rows],cap[rr]) for m,k in chosen.items()}
    dump(D/'similarity_results.json',dict(source_chosen=winner,sets=report))
    print('cross-site verification',winner,{m:round(report['CD'][m]['accuracy'],4) for m in modes},flush=True)
if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):run()

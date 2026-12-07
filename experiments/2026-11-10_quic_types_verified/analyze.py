from pathlib import Path
import json, hashlib, warnings
import numpy as np

HERE=Path(__file__).resolve().parent
z=np.load(HERE/'sample.npz');x=z['ppi'];q=z['q'];y=z['y'];days=z['day'];services=z['services'];tr=z['split']=='202501';te=~tr
NAMES=['first_client_size','pre_server_client_count','early_server_bytes','early_server_count','first_server_size','first_server_delay','late_count','late_client_bytes','late_server_bytes','late_direction_changes','late_first_large_client_size','late_max_server_burst','late_median_ipt']

def first(m):return np.where(m.any(1),m.argmax(1),-1)
def region_features(x,b):
    out=np.zeros((len(x),13),float)
    for i,(a,bi) in enumerate(zip(x,b)):
        n=int((a[:,1]!=0).sum());t,d,s=a[:n].T;ss=np.flatnonzero(d<0);fs=ss[0] if len(ss) else n;end=bi if bi>=0 else n
        h=d[:end]<0;td,dd,sd=(t[bi+1:],d[bi+1:],s[bi+1:]) if bi>=0 else (t[:0],d[:0],s[:0])
        req=sd[(dd>0)&(sd>=200)];cur=mx=0
        for direction,size in zip(dd,sd):cur=cur+int(size) if direction<0 else 0;mx=max(mx,cur)
        out[i]=[s[0],(d[:fs]>0).sum(),s[:end][h].sum(),h.sum(),s[fs] if fs<n else 0,t[:fs+1].sum() if fs<n else 0,len(dd),sd[dd>0].sum(),sd[dd<0].sum(),(dd[1:]!=dd[:-1]).sum(),req[0] if len(req) else 0,mx,np.median(td) if len(td) else 0]
    return out

active=x[:,:,1]!=0;d=x[:,:,1];s=x[:,:,2];t=x[:,:,0];pos=np.arange(30)[None,:]
fs=first(d<0);bp=first((d>0)&(s<200)&(pos>fs[:,None])&(fs[:,None]>=0));bh=first(active&(d>0)&((q&4)!=0))
Xp=region_features(x,bp);Xh=region_features(x,bh)
old=np.load(HERE.parent/'2026-11-10_stage_feature_analysis/stage_features_sample.npz')
assert np.array_equal(Xp[tr].astype('f4'),old['Xtr']);assert np.array_equal(Xp[te].astype('f4'),old['Xte'])
low=q&31;lm=active&np.isin(low,[1,4,5]);rm=active&(q==128);zm=active&((low&2)!=0);om=active&~(lm|rm|zm)
assert np.all(lm.astype(int)+rm+zm+om==active)
masks={'L_initial_handshake':lm,'R_no_long_type':rm,'Z_0rtt':zm,'O_other':om}
TYPES=[];TN=[]
for group,m in masks.items():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        med_size=np.nan_to_num(np.nanmedian(np.where(m,s,np.nan),axis=1));med_ipt=np.nan_to_num(np.nanmedian(np.where(m,t,np.nan),axis=1))
    TYPES.extend([(m&(d>0)).sum(1),(m&(d<0)).sum(1),np.where(m&(d>0),s,0).sum(1),np.where(m&(d<0),s,0).sum(1),med_size,med_ipt])
    TN.extend([group+'_'+n for n in ['client_count','server_count','client_bytes','server_bytes','median_size','median_ipt']])
Xt=np.column_stack(TYPES).astype(float)

def edges(X):return [np.unique(np.quantile(X[:,j],np.linspace(0,1,25)[1:-1])) for j in range(X.shape[1])]
def digit(X,E):return np.column_stack([np.searchsorted(e,X[:,j],side='right') for j,e in enumerate(E)])
def fit_predict(A,ya,B,K,E,cols):
    scores=np.zeros((len(B),K))
    for j in cols:
        tab=np.ones((K,len(E[j])+1));np.add.at(tab,(ya,A[:,j]),1);log=np.log(tab/tab.sum(1,keepdims=True));scores+=log[:,B[:,j]].T
    return scores.argmax(1)
def metrics(yy,p,K):
    c=np.bincount(yy*K+p,minlength=K*K).reshape(K,K);tp=np.diag(c);den=c.sum(0)+c.sum(1)
    return {'balanced_accuracy':float(np.mean(tp/c.sum(1))),'macro_f1_sample':float(np.mean(np.divide(2*tp,den,out=np.zeros(K,float),where=den!=0)))}
def bootstrap(yy,p,day,K,weights=None):
    ud,di=np.unique(day,return_inverse=True);tot=np.bincount(di*K+yy,minlength=len(ud)*K).reshape(len(ud),K);cor=np.bincount(di[yy==p]*K+yy[yy==p],minlength=len(ud)*K).reshape(len(ud),K)
    if weights is None:weights=np.random.default_rng(942).multinomial(len(ud),np.ones(len(ud))/len(ud),size=1000)
    den=weights@tot;num=weights@cor
    assert (den>0).all()
    values=(num/den).mean(1)
    return [float(v) for v in np.quantile(values,[.025,.975])],values

google=[i for i,srv in enumerate(services) if str(srv).startswith('google') or srv=='youtube'];other=[i for i in range(len(services)) if i not in google]
groups={}
for name,classes in [('mixed20',list(range(20))),('google15',google),('nongoogle5',other)]:
    idxtr=np.flatnonzero(tr&np.isin(y,classes));idxte=np.flatnonzero(te&np.isin(y,classes));mp={c:i for i,c in enumerate(classes)}
    groups[name]=(idxtr,idxte,np.array([mp[v] for v in y[idxtr]]),np.array([mp[v] for v in y[idxte]]),len(classes))
prov=np.array([0 if c in google else other.index(c)+1 for c in y]);rng=np.random.default_rng(871)
def balanced_idxs(mask):
    parts=[]
    for c in range(6):
        ix=np.flatnonzero(mask&(prov==c));parts.append(rng.choice(ix,min(3000,len(ix)),replace=False))
    return np.sort(np.concatenate(parts))
pi=balanced_idxs(tr);pj=balanced_idxs(te);groups['provider6']=(pi,pj,prov[pi],prov[pj],6)

families={'proxy_regions':(Xp,{'early':list(range(6)),'late':list(range(6,13)),'all':list(range(13))}),
          'header_reference_regions':(Xh,{'early':list(range(6)),'late':list(range(6,13)),'all':list(range(13))}),
          'type_groups':(Xt,{'L':list(range(6)),'R':list(range(6,12)),'L_R':list(range(12)),'all':list(range(24))})}
res={'groups':{},'method':{'bins':'24 quantile bins with duplicate boundaries removed; training only','smoothing':1,'prior':'uniform','uncertainty':'1000 April date resamples of fixed January fit','feature_counts':{'L':6,'R':6,'L_R':12,'all_types':24}},'new_neural_training':False}
predsave={}
for name,(itr,ite,yt,ye,K) in groups.items():
    rr={'n_train':len(itr),'n_test':len(ite),'chance':1/K,'families':{}}
    for family,(X,sets) in families.items():
        E=edges(X[tr]);D=digit(X,E);ff={};boots={}
        for nm,cols in sets.items():
            pred=fit_predict(D[itr],yt,D[ite],K,E,cols);m=metrics(ye,pred,K);ci,bs=bootstrap(ye,pred,days[ite],K);m['balanced_accuracy_date_ci95']=ci;ff[nm]=m;boots[nm]=bs
            predsave[name+'__'+family+'__'+nm]=pred.astype('i1')
        pairs=[('all','late')] if family!='type_groups' else [('R','L'),('L_R','R'),('all','R')]
        ff['paired_differences']={a+'-'+b:{'difference':ff[a]['balanced_accuracy']-ff[b]['balanced_accuracy'],'date_ci95':[float(v) for v in np.quantile(boots[a]-boots[b],[.025,.975])]} for a,b in pairs}
        rr['families'][family]=ff
    res['groups'][name]=rr
    print(name,json.dumps(rr,ensure_ascii=False),flush=True)

# Train duplicate/conflict and temporal overlap sensitivity; equality uses full raw PPI.
finger=np.array([hashlib.blake2b(a.astype('<i4').tobytes(),digest_size=16).digest() for a in x],dtype='V16')
_,inv=np.unique(finger[tr],return_inverse=True);ti=np.flatnonzero(tr); order=np.argsort(inv,kind='stable');invsort=inv[order];cuts=np.r_[0,np.flatnonzero(np.diff(invsort))+1,len(order)]
keep=[];conflicts=0;conflict_rows=0
for a,b in zip(cuts[:-1],cuts[1:]):
    ids=ti[order[a:b]]
    if len(np.unique(y[ids]))>1:conflicts+=1;conflict_rows+=len(ids)
    else:keep.append(int(ids[0]))
keep=np.array(keep);clean_train=np.zeros(len(y),bool);clean_train[keep]=True;overlap=te&np.isin(finger,finger[tr]);clean_test=te&~overlap
sens={'train_before':int(tr.sum()),'train_after':len(keep),'conflict_groups':conflicts,'conflict_rows':conflict_rows,'duplicate_or_conflict_removed':int(tr.sum())-len(keep),'test_overlap_removed':int(overlap.sum()),'test_after':int(clean_test.sum()),'groups':{}}
for name,cl in [('mixed20',list(range(20))),('google15',google),('nongoogle5',other)]:
    it=np.flatnonzero(clean_train&np.isin(y,cl));ie=np.flatnonzero(clean_test&np.isin(y,cl));mp={c:i for i,c in enumerate(cl)};yt=np.array([mp[c] for c in y[it]]);ye=np.array([mp[c] for c in y[ie]]);E=edges(Xt[clean_train]);D=digit(Xt,E)
    sens['groups'][name]={'n_train':len(it),'n_test':len(ie)}
    for nm,cols in families['type_groups'][1].items():
        pred=fit_predict(D[it],yt,D[ie],len(cl),E,cols);sens['groups'][name][nm]=metrics(ye,pred,len(cl))
res['dedup_sensitivity']=sens

def mi(yy,xx,K,B):
    c=np.bincount(yy*B+xx,minlength=K*B).reshape(K,B).astype(float);c/=c.sum();py=c.sum(1);px=c.sum(0);den=py[:,None]*px[None,:];ok=c>0
    return float((c[ok]*np.log2(c[ok]/den[ok])).sum())
mir={};E=edges(Xh[tr]);D=digit(Xh,E)
for name in ['mixed20','google15','nongoogle5']:
    it,_,yt,_,K=groups[name];p=np.bincount(yt,minlength=K)/len(yt);H=float(-(p[p>0]*np.log2(p[p>0])).sum());rng=np.random.default_rng(481);perms=[rng.permutation(yt) for _ in range(5)];row={}
    for j,n in enumerate(NAMES):
        xx=D[it,j];raw=mi(yt,xx,K,len(E[j])+1);bias=float(np.mean([mi(yp,xx,K,len(E[j])+1) for yp in perms]));row[n]={'mi_bits':raw-bias,'normalized_by_empirical_entropy':(raw-bias)/H}
    mir[name]={'empirical_H_Y':H,'features':row}
res['header_reference_MI']=mir
res['type_group_coverage']={month:{n:{'flows_with_group':int(m[mask].any(1).sum()),'datagrams':int(m[mask].sum())} for n,m in masks.items()} for month,mask in [('202501',tr),('202504',te)]}
res['sample_boundary']={month:{'proxy_found':int((bp[mask]>=0).sum()),'H_found':int((bh[mask]>=0).sum()),'H_median_1based':float(np.median(bh[mask][bh[mask]>=0])+1),'proxy_median_1based':float(np.median(bp[mask][bp[mask]>=0])+1)} for month,mask in [('202501',tr),('202504',te)]}
np.savez_compressed(HERE/'features_and_predictions.npz',proxy=Xp,header_reference=Xh,type_features=Xt,b_proxy=bp,b_H=bh,region_names=NAMES,type_names=TN,**predsave)
(HERE/'results.json').write_text(json.dumps(res,ensure_ascii=False,indent=2))
print('ANALYSIS COMPLETE',json.dumps(sens,ensure_ascii=False),flush=True)

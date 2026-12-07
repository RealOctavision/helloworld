"""Submission analysis: corrected 19 features, explicit boundaries, actual bin counts.
Reads frozen verified samples. Does not change previous analyses or train neural networks.
"""
from pathlib import Path
import json,hashlib,warnings
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
VER=HERE.parent/'2026-11-10_quic_types_verified';OLD=HERE.parent/'2026-11-10_stage_feature_analysis'
z=np.load(VER/'sample.npz');x=z['ppi'];q=z['q'];y=z['y'];tr=z['split']=='202501';te=~tr;days=z['day'];services=z['services']
old=np.load(OLD/'stage_features_sample.npz');ot=np.load(OLD/'quic_types_sample.npz')
for tag,mask in [('tr',tr),('te',te)]:
    assert np.array_equal(old['ids_'+tag],z['id'][mask]);assert np.array_equal(ot['QP_'+tag],q[mask])
NAMES=['U1_first_size','U2_first_server_size','U3_first_server_delay','L1_server_LH_bytes','L2_server_LH_count','R1_count','R2_client_bytes','R3_server_bytes','R4_filtered_direction_changes','R5_first_large_client_size','R6_strict_server_burst','R7_original_IPT_median','T1_client_initial','T2_server_initial','T3_client_handshake','T4_server_handshake','T5_server_IH','T6_zero_RTT','T7_last_observed_LH']
def first(m):return np.where(m.any(1),m.argmax(1),-1)
def strict_burst(d,s,no_lh):
    cur=mx=0
    for di,si,keep in zip(d,s,no_lh):
        cur=cur+int(si) if di<0 and keep else 0;mx=max(mx,cur)
    return mx
assert strict_burst([-1,-1,-1],[500,1200,600],[True,False,True])==600
assert strict_burst([-1,-1,1,-1],[500,600,50,100],[True]*4)==1100

def features(X,Q):
    out=np.zeros((len(X),19),float)
    for i,a in enumerate(X):
        n=int((a[:,1]!=0).sum());ipt,d,s=a[:n].T;qq=Q[i,:n];lh=(qq&31)!=0;nl=~lh;cli=d>0;srv=d<0
        fs=np.flatnonzero(srv);fs=int(fs[0]) if len(fs) else n
        dn,sn=d[nl],s[nl];req=sn[(dn>0)&(sn>=200)];last=np.flatnonzero(lh)
        out[i]=[s[0] if n else 0,s[fs] if fs<n else 0,ipt[:fs+1].sum() if fs<n else 0,s[srv&lh].sum(),(srv&lh).sum(),nl.sum(),s[cli&nl].sum(),s[srv&nl].sum(),(dn[1:]!=dn[:-1]).sum(),req[0] if len(req) else 0,strict_burst(d,s,nl),np.median(ipt[nl]) if nl.any() else 0,(cli&((qq&1)!=0)).sum(),(srv&((qq&1)!=0)).sum(),(cli&((qq&4)!=0)).sum(),(srv&((qq&4)!=0)).sum(),(srv&((qq&5)==5)).sum(),((qq&2)!=0).sum(),last[-1]+1 if len(last) else 0]
    return out
F=features(x,q)

def edges(X):return [np.unique(np.quantile(X[:,j],np.linspace(0,1,25)[1:-1])) for j in range(X.shape[1])]
def digit(X,E):return np.column_stack([np.searchsorted(e,X[:,j],side='right') for j,e in enumerate(E)])
def predict(D,yt,itr,ite,K,E,cols):
    scores=np.zeros((len(ite),K))
    for j in cols:
        tab=np.ones((K,len(E[j])+1));np.add.at(tab,(yt,D[itr,j]),1);tab/=tab.sum(1,keepdims=True)
        assert np.allclose(tab.sum(1),1);scores+=np.log(tab[:,D[ite,j]]).T
    return scores.argmax(1)
def ba(yy,p,K):return float(np.mean([np.mean(p[yy==k]==k) for k in range(K)]))
def boot(yy,p,day,K):
    ud,di=np.unique(day,return_inverse=True);den=np.bincount(di*K+yy,minlength=len(ud)*K).reshape(len(ud),K);cor=np.bincount(di[yy==p]*K+yy[yy==p],minlength=len(ud)*K).reshape(len(ud),K)
    w=np.random.default_rng(942).multinomial(len(ud),np.ones(len(ud))/len(ud),size=1000);den=w@den;assert (den>0).all();return ((w@cor)/den).mean(1)
google=[i for i,s in enumerate(services) if str(s).startswith('google') or s=='youtube'];other=[i for i in range(20) if i not in google]
groups={}
for nm,cl in [('mixed20',list(range(20))),('google15',google),('nongoogle5',other)]:
    it=np.flatnonzero(tr&np.isin(y,cl));ie=np.flatnonzero(te&np.isin(y,cl));groups[nm]=(it,ie,np.searchsorted(cl,y[it]),np.searchsorted(cl,y[ie]),len(cl))
prov=np.array([0 if c in google else other.index(c)+1 for c in y]);rng=np.random.default_rng(871)
def bal_idxs(mask):return np.sort(np.concatenate([rng.choice(np.flatnonzero(mask&(prov==k)),min(3000,(mask&(prov==k)).sum()),replace=False) for k in range(6)]))
it,ie=bal_idxs(tr),bal_idxs(te);groups['provider6']=(it,ie,prov[it],prov[ie],6)
SETS={'U':list(range(3)),'L':[3,4],'U_L':list(range(5)),'R':list(range(5,12)),'T':list(range(12,19)),'U_L_R':list(range(12)),'all':list(range(19))}
E=edges(F[tr]);D=digit(F,E);res={'method':{'bins':'train-only 24 quantiles, duplicate edges removed, actual categories','smoothing':1,'prior':'uniform','date_bootstrap':1000,'R6':'strict consecutiveness in original PPI order; any LH or client breaks run','IPT':'original PPI interval; not recomputed between filtered datagrams'},'groups':{},'neural_training':False};predsave={}
for nm,(it,ie,yt,ye,K) in groups.items():
    rr={'n_train':len(it),'n_test':len(ie),'features':{}};boots={}
    for st,cols in SETS.items():
        pred=predict(D,yt,it,ie,K,E,cols);bs=boot(ye,pred,days[ie],K);rr['features'][st]={'ba':ba(ye,pred,K),'date_ci95':np.quantile(bs,[.025,.975]).tolist()};boots[st]=bs;predsave[nm+'__'+st]=pred
    rr['paired']={a+'-'+b:{'difference':rr['features'][a]['ba']-rr['features'][b]['ba'],'date_ci95':np.quantile(boots[a]-boots[b],[.025,.975]).tolist()} for a,b in [('U_L_R','R'),('U_L','U'),('all','R')]};res['groups'][nm]=rr
    print(nm,{k:round(v['ba']*100,3) for k,v in rr['features'].items()},flush=True)
# Boundary audit on exactly the shared sampled flows.
d=x[:,:,1];s=x[:,:,2];valid=d!=0;lh=(q&31)!=0;pos=np.arange(30)[None,:];fs=first(d<0);bH=first((d>0)&((q&4)!=0));bS=first((d>0)&(s<200)&(pos>fs[:,None])&(fs[:,None]>=0))
zero=((q&2)!=0).any(1);retry=((q&(8|16))!=0).any(1);undecidable=~lh[:,0]|(bH<0);beforeR=((~lh)&valid&(pos<bH[:,None])).any(1)
cats={'unclassifiable':undecidable,'zero_RTT':~undecidable&zero,'retry_vn':~undecidable&~zero&retry,'interleaved':~undecidable&~zero&~retry&beforeR,'ordinary':~undecidable&~zero&~retry&~beforeR}
res['sample_checks']={}
for mo,mask in [('202501',tr),('202504',te)]:
    norms=mask&cats['ordinary'];found=norms&(bS>=0)
    ah=(lh&valid&(pos>bH[:,None])&(bH[:,None]>=0)).any(1);ass=(lh&valid&(pos>bS[:,None])&(bS[:,None]>=0)).any(1)
    cc={name:{'n':int((mask&c).sum()),'proxy_found':int((mask&c&(bS>=0)).sum()),'exact':int((mask&c&(bS>=0)&(bS==bH)).sum())} for name,c in cats.items()}
    align={}
    for off in [-1,0,1]:
        kk=np.arange(max(0,-off),min(30,30-off));jj=kk+off;m=mask[:,None]&valid[:,jj]&(d[:,jj]>0)&((q[:,kk]&1)!=0)
        align[str(off)]={'n':int(m.sum()),'ok':int((m&(s[:,jj]>=1200)).sum())}
    res['sample_checks'][mo]={'n':int(mask.sum()),'categories':cc,'after_bH':{'numerator':int((norms&ah).sum()),'denominator':int(norms.sum())},'after_bS':{'numerator':int((found&ass).sum()),'denominator':int(found.sum())},'ordinary_missing_bS':int((norms&(bS<0)).sum()),'noLH_before_bH_flows':int((mask&beforeR).sum()),'alignment':align}
last=np.where(lh&valid,pos+1,0).max(1);res['last_observed_LH']={'n_found':int((last>0).sum()),'p10_p50_p90':np.percentile(last[last>0],[10,50,90]).tolist(),'share_after10':float((last[last>0]>10).mean()),'at30':int((last==30).sum()),'scope':'first maximum 30 PPI positions, not whole-flow last LH'}
# Dedup sensitivity follows the frozen raw-PPI rule.
finger=np.array([hashlib.blake2b(a.astype('<i4').tobytes(),digest_size=16).digest() for a in x],dtype='V16');_,inv=np.unique(finger[tr],return_inverse=True);ti=np.flatnonzero(tr);order=np.argsort(inv,kind='stable');cuts=np.r_[0,np.flatnonzero(np.diff(inv[order]))+1,len(order)];keep=[];conflict=0;cr=0
for a,b in zip(cuts[:-1],cuts[1:]):
    ids=ti[order[a:b]]
    if len(np.unique(y[ids]))>1:conflict+=1;cr+=len(ids)
    else:keep.append(int(ids[0]))
ct=np.zeros(len(y),bool);ct[keep]=True;ce=te&~np.isin(finger,finger[tr]);ed=edges(F[ct]);dd=digit(F,ed);sens={'train':int(ct.sum()),'test':int(ce.sum()),'conflict_groups':conflict,'conflict_rows':cr,'groups':{}}
for nm,cl in [('mixed20',list(range(20))),('google15',google),('nongoogle5',other)]:
    it=np.flatnonzero(ct&np.isin(y,cl));ie=np.flatnonzero(ce&np.isin(y,cl));yt=np.searchsorted(cl,y[it]);ye=np.searchsorted(cl,y[ie]);sens['groups'][nm]={st:ba(ye,predict(dd,yt,it,ie,len(cl),ed,SETS[st]),len(cl)) for st in ['U_L','R','U_L_R','all']}
res['dedup']=sens
# Bias-corrected empirical MI with the declared 19 features.
def mi(yy,xx,K,B):
    c=np.bincount(yy*B+xx,minlength=K*B).reshape(K,B).astype(float);c/=c.sum();den=c.sum(1)[:,None]*c.sum(0)[None,:];m=c>0;return float((c[m]*np.log2(c[m]/den[m])).sum())
res['MI']={}
for nm in ['google15','nongoogle5']:
    it,_,yt,_,K=groups[nm];p=np.bincount(yt,minlength=K)/len(yt);H=float(-(p[p>0]*np.log2(p[p>0])).sum());rng=np.random.default_rng(481);perms=[rng.permutation(yt) for _ in range(5)];rr={}
    for j,n in enumerate(NAMES):rr[n]=(mi(yt,D[it,j],K,len(E[j])+1)-np.mean([mi(yp,D[it,j],K,len(E[j])+1) for yp in perms]))/H
    res['MI'][nm]={'entropy':H,'normalized':rr}
np.savez_compressed(HERE/'features_predictions.npz',features=F,names=NAMES,bH=bH,bS=bS,**predsave)
(HERE/'results.json').write_text(json.dumps(res,ensure_ascii=False,indent=2))
inputs=[VER/'sample.npz',VER/'audit.json',VER/'results.json',OLD/'stage_types.py',OLD/'stage_features.py']
(HERE/'source_record.json').write_text(json.dumps({'inputs':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},'source_hdf5_hash_record':str((VER/'source_record.json').relative_to(ROOT)),'fixes':['R6 strict adjacency','actual quantile category counts','explicit bH and bS denominators','U features separate from LH-specific L']},indent=2))
print('COMPLETE',flush=True)

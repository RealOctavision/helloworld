"""Can a small labeled bank from other public mobile setups rescue the frozen 53-way model?"""
from shared import *
from itc_sources import D
from itc_score import one,met
from classifier import flow_features
from cesnet_models.models import model_30pktTCNET_256,Model_30pktTCNET_256_Weights
from sklearn.linear_model import LogisticRegression
from scipy.special import softmax,logsumexp
import hashlib
SEED=839119
@torch.inference_mode()
def inputs(x,s,e):
    q=ApplicationClassifier()
    old=[]
    for lo in range(0,len(x),256):
        sl=slice(lo,lo+256);a,b,c=q.components(x[sl],s[sl],e[sl]);old.append(target_scores(a,b,c,shape_features(x[sl],s[sl],e[sl]),q)[1])
    meta=Model_30pktTCNET_256_Weights.DEFAULT.value;path=P.parents[1]/'research/2026-09-22_plan_support/models'/meta.file_name
    ref=model_30pktTCNET_256(weights=None);state=torch.load(path,weights_only=True,map_location='cpu');state.pop('arcface_module.W',None);ref.load_state_dict(state);ref.eval()
    emb=[]
    for lo in range(0,len(x),128):
        v=meta.transforms['ppi_transform'](x[lo:lo+128].astype('f4',copy=True));emb.append(ref(torch.from_numpy(np.ascontiguousarray(v))).numpy())
    return np.concatenate(old),np.concatenate(emb),flow_features(x,s,e,'aligned')
def unit(a):return a/np.maximum(1.e-7,np.linalg.norm(a,axis=1,keepdims=True))
def projected(f,train):
    q1,q3=np.percentile(f[train],[25,75],axis=0);mu=np.median(f[train],axis=0)
    return unit(((f-mu)/np.maximum(q3-q1,.25)).clip(-4,4))
def groups(y,cap):
    return [(c,[np.flatnonzero((y==c)&(cap==k)) for k in np.unique(cap[y==c])]) for c in np.unique(y)]
def radii(sim,y,cap):
    # Estimate the local distance to an opposing service without a same-capture shortcut.
    valid=(y[:,None]!=y)&(cap[:,None]!=cap)
    closest=np.where(valid,sim,-1).max(1);return closest
def class_evidence(sim,ownsim,y,cap,method,temp):
    # Keep query labels, capture names and setup names outside the scoring rule.
    u=sim.copy()
    if method=='boundary':u-=radii(ownsim,y,cap)[None,:]
    scores=np.full((len(sim),53),-np.inf)
    for c,ss in groups(y,cap):
        if method=='knn':v=np.sort(u[:,np.concatenate(ss)],axis=1)[:,-5:]
        else:v=np.sort(np.column_stack([u[:,rr].max(1) for rr in ss]),axis=1)[:,-5:]
        scores[:,c]=logsumexp(v/temp,axis=1)-np.log(v.shape[1])
    return softmax(scores,axis=1)
def arms(y,cap,old,embedding,shape,train,target):
    ys=y[train];n=np.bincount(ys,minlength=53)
    info=json.loads((P/'cache/spare/cohort_ready.json').read_text());src=np.array(info['all_eligible'],float)+1;src/=src.sum()
    sizes=(n+.5)/(n.sum()+26.5)
    z=old[target];orig=softmax(z,axis=1);out={'frozen':{(0,):z.argmax(1)}}
    prior={};
    for w in (.3,.7,1.,1.5):prior[(w,)]=(z+w*np.log(sizes/src)).argmax(1)
    out['prior']=prior
    a=projected(shape,train);geometry_part=shape.shape[1]-288;b=projected(shape[:,:geometry_part],train)
    for method in ('knn','capture','boundary'):
        out[method]={}
    out['linear']={}
    for aligned,geom in ((False,b),(True,a)):
        for fraction in (0.,.5,1.):
            feat=np.column_stack([embedding*np.sqrt(1-fraction),geom*np.sqrt(fraction)])
            sim=feat[target]@feat[train].T;own=feat[train]@feat[train].T
            for temp in (.025,.075,.18):
                for method in ('knn','capture','boundary'):
                    p=class_evidence(sim,own,ys,cap[train],method,temp)
                    for mix in (.65,.9,.98):
                        out[method][(aligned,fraction,temp,mix)]=(mix*p+(1-mix)*orig).argmax(1)
            for c in (1.,10.,100.):
                fit=LogisticRegression(C=c,max_iter=400,solver='lbfgs').fit(feat[train],ys);p=np.zeros_like(z);p[:,fit.classes_]=fit.predict_proba(feat[target])
                for mix in (.65,.9,.98):out['linear'][(aligned,fraction,c,mix)]=(mix*p+(1-mix)*orig).argmax(1)
    return out
def run():
    with np.load(D/'cohort.npz') as a:v=dict(a)
    y=v['y'].astype('i4');site=v['site'];cap=v['capture'];old,emb,f=inputs(v['X'].astype('f4'),v['s'].astype('f4'),v['extra'].astype('f4'))
    source=np.isin(site,['A','B','E']);target=np.flatnonzero(~source);tr=np.flatnonzero(source)
    assert not np.intersect1d(cap[tr],cap[target]).size and set(site[target])=={'C','D'}
    d={};support=np.unique(y[tr])
    for m in 'ABE':
        train=np.flatnonzero(source&(site!=m));test=np.flatnonzero(site==m);res=arms(y,cap,old,emb,f,train,test)
        for method,grid in res.items():
            for setting,p in grid.items():d.setdefault((method,setting),[]).append((y[test],p))
    records=[]
    for (method,setting),blocks in d.items():
        yy=np.concatenate([a for a,_ in blocks]);p=np.concatenate([b for _,b in blocks]);mv=met(yy,p,support)
        records.append(dict(method=method,setting=setting,acc=mv['accuracy'],f1=mv['f1_supported']))
    methods=list(dict.fromkeys(r['method'] for r in records));choices={m:max([r for r in records if r['method']==m],key=lambda a:(a['acc'],a['f1'])) for m in methods}
    # Freeze model and all hyperparameters using three source setups only.
    chosen=max(choices.values(),key=lambda a:(a['acc'],a['f1']))['method']
    config=dict(source_setups=['A','B','E'],target_setups=['C','D'],criterion='max pooled source leave-one-setup-out accuracy, tie supported F1',
         selection=chosen,choices=choices,source_labels=len(tr),source_captures=len(np.unique(cap[tr])),source_classes=len(support),target_refit=0,
         source_rows_sha256=hashlib.sha256(tr.tobytes()).hexdigest())
    lock=D/'adapt_lock.json'
    if lock.exists():
        cfg=json.loads(lock.read_text());assert cfg==json.loads(json.dumps(config))
    else:dump(lock,config)
    full=arms(y,cap,old,emb,f,tr,target);pred={k:v[tuple(choices[k]['setting'])] for k,v in full.items()};out={}
    for collection,ix in [('CD',target),('C',target[site[target]=='C']),('D',target[site[target]=='D'])]:
        ss=np.searchsorted(target,ix);methods={}
        for label,a in pred.items():
            m=one(y[ix],a[ss],old[ix].argmax(1),cap[ix]);methods[label]=m
            for ctrl in ('linear','knn','capture'):
                basic=one(y[ix],a[ss],pred[ctrl][ss],cap[ix])
                m['vs_'+ctrl]=dict(delta_accuracy_pp=basic['delta_accuracy_pp'],paired_capture95_pp=basic['paired_capture95_pp'])
        out[collection]=methods
    np.savez(D/'adapt_predictions.npz',rows=target,**pred)
    dump(D/'adapt_results.json',dict(selection=chosen,source_labels=len(tr),target_rows=len(target),target_labels_used_to_fit=0,sets=out))
    print('mobile source-only adaptation',chosen,[(k,round(v['accuracy']*100,2)) for k,v in out['CD'].items()],flush=True)
if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):run()

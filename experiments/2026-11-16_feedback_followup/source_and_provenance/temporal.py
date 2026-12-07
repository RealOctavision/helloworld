"""Past-only 53-class training. All future evaluation is retrospective."""
from pathlib import Path
import argparse,json,time,hashlib,math,gc,sys
import numpy as np
import torch,tables,xgboost as xgb
from torch.nn import functional as F
from core import Classifier,metric,calibration,dump,setup
from context_model import ContextClassifier
from features import stats69
from prepare import read,priority,group_hash
from fit_bias import fit
from campaign import infer,tree_infer,slim
H=Path('/content/review53');T=H/'temporal';T.mkdir(exist_ok=True);O=H/'followup/temporal';O.mkdir(exist_ok=True,parents=True);C=53
setup(4);torch.backends.cuda.matmul.allow_tf32=False
def load(s):return {k:np.load(T/s/f'{k}.npy',mmap_mode='r') for k in ['X','s','y','id','month','day','gh']}
def save(s,parts):
    p=T/s;p.mkdir(exist_ok=True);n=sum(len(b['y']) for b in parts)
    for k in ['X','s','y','id','month','day','gh']:
        shape=(n,*parts[0][k].shape[1:]);z=np.lib.format.open_memmap(p/f'{k}.npy',mode='w+',dtype=parts[0][k].dtype,shape=shape);pos=0
        for b in parts:z[pos:pos+len(b['y'])]=b[k];pos+=len(b['y'])
        z.flush();del z
    y=np.load(p/'y.npy');dump(p/'manifest.json',dict(rows=n,support=np.bincount(y,minlength=C).tolist()))
def prepare():
    if (T/'ready.json').exists():return
    start=time.monotonic();buckets=[None]*C;population=np.zeros(C,'i8')
    with tables.open_file(H/'M.h5') as h:
        for j,node in enumerate(sorted(h.root.flows._f_iter_nodes(),key=lambda n:n.name)):
            month=int(node.name[1:7])
            if month>202412:continue
            d=read(node);population+=np.bincount(d['y'],minlength=C);pr=priority(d['id'])
            for c in np.unique(d['y']):
                ix=np.flatnonzero(d['y']==c);b={k:v[ix] for k,v in d.items()};b['priority']=pr[ix]
                if buckets[c] is not None:b={k:np.concatenate([buckets[c][k],v]) for k,v in b.items()}
                if len(b['y'])>30000:
                    keep=np.argpartition(b['priority'],29999)[:30000];b={k:v[keep] for k,v in b.items()}
                buckets[c]=b
            if j%30==0:print('TEMPORAL_TRAIN_PREP',j,round(time.monotonic()-start,1),flush=True)
    assert all(b is not None for b in buckets),'Missing past training class'
    save('train',buckets);del buckets;gc.collect();parts={'calibration':[],'selection':[],'test':[]}
    with tables.open_file(H/'XS.h5') as h:
        for node in sorted(h.root.flows._f_iter_nodes(),key=lambda n:n.name):
            month=int(node.name[1:7]);key='calibration' if month==202501 else ('selection' if month==202502 else ('test' if month in [202503,202504,202505] else None))
            if key:parts[key].append(read(node))
    for key,bs in parts.items():save(key,bs)
    train=load('train');cal=load('calibration');val=load('selection');test=load('test')
    assert train['month'].max()<=202412 and set(cal['month'])=={202501} and set(val['month'])=={202502} and set(test['month'])=={202503,202504,202505}
    source_ids=np.concatenate([train['id'],cal['id'],val['id']]);assert len(np.intersect1d(source_ids,test['id']))==0
    past=np.unique(np.ascontiguousarray(np.concatenate([train['gh'],cal['gh'],val['gh']])).view('V16').ravel());q=np.ascontiguousarray(test['gh']).view('V16').ravel();pos=np.searchsorted(past,q);novel=(pos==len(past))|(past[np.minimum(pos,len(past)-1)]!=q);np.save(T/'test/novel_mask.npy',novel)
    dump(T/'ready.json',dict(train_population=population.tolist(),splits={s:json.loads((T/s/'manifest.json').read_text()) for s in ['train','calibration','selection','test']},train_period='M June-December2024, cap30k/class',calibration='XS January2025',selection='XS February2025',test='XS March-May2025',test_rows_with_novel_size_direction=int(novel.sum()),source_test_id_overlap=0,source='public QUIC22 initialization; no mixed-month adapted weights',scope='retrospective temporal benchmark; design informed by earlier mixed-month research',elapsed=time.monotonic()-start))
    print('TEMPORAL_PREPARED',flush=True)
def train(arm,kind):
    name=f'{kind}_{arm}';out=O/name;out.mkdir(exist_ok=True)
    if (out/'result.json').exists():return
    td=load('train');cal=load('calibration');val=load('selection');test=load('test');seed=9411
    prior=np.array(json.loads((T/'ready.json').read_text())['train_population'],dtype='f8');prior/=prior.sum();q=np.sqrt(prior);q/=q.sum()
    config=dict(seed=seed,readout='position',bn_mode='train',context_scope='stats',context_seed=seed)
    if kind=='first30':m=Classifier(seed,arm,'position','public','train').cuda();steps=24000;lrs=[2e-4]
    else:
        ck=torch.load(O/f'first30_{arm}/model.pt',map_location='cpu',weights_only=True);m=ContextClassifier(config,arm).cuda();m.base.load_state_dict(ck['state']);steps=16000;lrs=[5e-5,5e-4]
    x=np.asarray(td['X'],dtype='f4');y=np.array(td['y'],dtype='i8');f=stats69(td['s'],arm) if kind=='whole' else None;buckets=[np.flatnonzero(y==c) for c in range(C)]
    groups=[dict(params=m.parameters(),lr=lrs[0])] if kind=='first30' else [dict(params=m.base.parameters(),lr=lrs[0]),dict(params=[p for n,p in m.named_parameters() if not n.startswith('base.')],lr=lrs[1])]
    opt=torch.optim.AdamW(groups,weight_decay=.01);torch.manual_seed(seed);rng=np.random.default_rng(seed);order=hashlib.sha256();start=time.monotonic()
    dump(out/'protocol.json',dict(arm=arm,kind=kind,seed=seed,steps=steps,batch=128,lrs=lrs,train_rows=len(y),sample_prior=q.tolist(),parameters=sum(p.numel() for p in m.parameters()),initialization='public QUIC22' if kind=='first30' else 'past-only first30 from this campaign',train_ids_sha256=hashlib.sha256(np.asarray(td['id'],dtype='<i8').tobytes()).hexdigest(),test_for_selection=False))
    for step in range(1,steps+1):
        labels=np.minimum(np.searchsorted(np.cumsum(q),rng.random(128)),52);u=rng.random(128);j=np.array([buckets[c][min(int(v*len(buckets[c])),len(buckets[c])-1)] for c,v in zip(labels,u)]);order.update(j.tobytes());m.train()
        rate=min(1,step/500)*(.01+.99*(1+math.cos(math.pi*step/steps))/2)
        for pg,lr in zip(opt.param_groups,lrs):pg['lr']=lr*rate
        xx=torch.as_tensor(x[j],device='cuda');z=m(xx) if kind=='first30' else m(xx,torch.as_tensor(f[j],device='cuda'));loss=F.cross_entropy(z,torch.as_tensor(y[j],device='cuda'));opt.zero_grad(set_to_none=True);loss.backward();norm=torch.nn.utils.clip_grad_norm_(m.parameters(),5);opt.step();assert torch.isfinite(loss) and torch.isfinite(norm)
        if step%2000==0:print('TEMPORAL_TRAIN',name,step,round(time.monotonic()-start,1),flush=True)
    torch.save(dict(state=m.state_dict(),config=config),out/'model.pt');del x,f,opt;gc.collect()
    mode='packet' if kind=='first30' else 'joint';cz=infer(m,cal,mode=mode);vz=infer(m,val,mode=mode);tz=infer(m,test,mode=mode)
    if kind=='whole':
        ty=np.array(td['y']);sup=np.bincount(ty,minlength=C);w=(len(ty)/(C*sup))[ty].astype('f4');tr=xgb.QuantileDMatrix(stats69(td['s'],arm),label=ty,weight=w,max_bin=128,nthread=4)
        params=dict(objective='multi:softprob',num_class=C,device='cuda',tree_method='hist',max_bin=128,max_depth=7,eta=.05,subsample=.8,colsample_bytree=.8,min_child_weight=10,reg_lambda=5,seed=seed,nthread=4)
        tree=xgb.train(params,tr,num_boost_round=400);tree.save_model(out/'tree.ubj');del tr;gc.collect()
        cz=.75*cz+.25*tree_infer(tree,cal,arm=arm);vz=.75*vz+.25*tree_infer(tree,val,arm=arm);tz=.75*tz+.25*tree_infer(tree,test,arm=arm)
    init=calibration(cz,cal['y'],prior,q);bb,_=fit(cz,cal['y'],init['bias']);candidates=[]
    for strength in [0,.5,1]:
        b=np.array(init['bias'])+strength*(bb-np.array(init['bias']));candidates.append(dict(strength=strength,bias=b.tolist(),selection_f1=metric(val['y'],(vz+b).argmax(1))['macro_f1']))
    best=max(candidates,key=lambda r:(r['selection_f1'],-r['strength']));pred=(tz+np.array(best['bias'])).argmax(1);novel=np.load(T/'test/novel_mask.npy')
    result=dict(evaluation=slim(metric(test['y'],pred)),by_month={str(month):slim(metric(test['y'][test['month']==month],pred[test['month']==month])) for month in [202503,202504,202505]},novel_pattern=slim(metric(test['y'][novel],pred[novel])),selected=best,candidates=candidates,batch_order_sha256=order.hexdigest(),elapsed=time.monotonic()-start)
    np.save(out/'predictions.npy',pred.astype('i2'));np.save(out/'calibration_logits.npy',cz);np.save(out/'test_logits.npy',tz);dump(out/'result.json',result);print('TEMPORAL_COMPLETE',name,result['evaluation']['macro_f1'],flush=True)
    em(cz,tz,cal,test,q,out)
def em(cz,tz,cal,test,q,out):
    from scipy.special import softmax,logsumexp
    # Fit temperature with January labels, then use only unlabeled target-month scores.
    pi=(np.bincount(cal['y'],minlength=C)+1).astype('f8');pi/=pi.sum();bias=np.log(pi)-np.log(np.maximum(q,1e-9));grid=[]
    for temp in np.geomspace(.5,3,15):
        s=cz/temp+bias;nll=float((logsumexp(s,axis=1)-s[np.arange(len(s)),cal['y']]).mean());grid.append((nll,float(temp)))
    _,temp=min(grid);rows=[];allpred=np.empty(len(test['y']),'i2');base=np.empty_like(allpred)
    for month in [202503,202504,202505]:
        ix=np.flatnonzero(test['month']==month);prob=softmax(tz[ix]/temp+bias,axis=1);prior=pi.copy()
        for _ in range(30):
            weighted=prob*(prior/pi);weighted/=weighted.sum(1,keepdims=True);prior=(weighted.sum(0)+10*pi)/(len(weighted)+10)
        weighted=prob*(prior/pi);weighted/=weighted.sum(1,keepdims=True)
        base[ix]=prob.argmax(1);allpred[ix]=weighted.argmax(1);rows.append(dict(month=month,baseline=slim(metric(test['y'][ix],base[ix])),global_em=slim(metric(test['y'][ix],allpred[ix])),estimated_prior=prior.tolist()))
    dump(out/'em.json',dict(scope='transductive monthly global EM, not online or group EM; calibrated posterior without F1-optimized bias',final_posterior_recomputed=True,temperature=temp,baseline=slim(metric(test['y'],base)),global_em=slim(metric(test['y'],allpred)),months=rows))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','train']);p.add_argument('--kind',choices=['first30','whole']);p.add_argument('--arm',choices=['no_ipt','with_ipt']);a=p.parse_args()
    if a.phase=='prepare':prepare()
    else:
        import fcntl
        lockdir=O/f'{a.kind}_{a.arm}';lockdir.mkdir(parents=True,exist_ok=True)
        with (lockdir/'execution.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            train(a.arm,a.kind)

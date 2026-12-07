"""Original vs enlarged Q1 support for an additional, otherwise matched neural readout."""
import argparse
import copy
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits

import matrix as m
import evaluate as ev
import retrieval as r
import extended_data as data

q=m.q;OUT=data.OUT
BANKS=('original_support','expanded_support')
MARKS=(800,1600,3200)
MIXES=(0,.25,.5,.75,1.)
T0='baseline'
PRESLOTS=['baseline','original_support','expanded_support','champion','matched_original','matched_expanded']
CHECK_NAMES=('natural','uniform','accuracy')


def head_path(bank,s,step):return OUT/f'{bank}_{s}_{step}.pt'


def make_feature_cache(seed,t,lock):
    target=OUT/f'fit_features_{seed}.npy'
    prov=OUT/f'fit_features_{seed}.json'
    if prov.exists():
        rec=q.read(prov);assert rec['source']==lock['sha256'] and q.sha(target)==rec['sha256']
        return np.load(target,mmap_mode='r')
    with np.load(OUT/f'fit_{seed}.npz') as a:x=a['X']; ids=a['id']
    with np.load(m.SRC/f'fit_{seed}.npz') as a:np.testing.assert_array_equal(a['id'],ids[:lock['old_n']])
    temp=target.with_name(target.name+'.tmp')
    dest=np.lib.format.open_memmap(temp,mode='w+',shape=(len(x),2134),dtype='f2')
    with np.load(m.SRC/f'teacher_features_{seed}.npz') as old:dest[:lock['old_n']]=old['fit']
    check,_=t.old.base.extractor.extract(x[:128].astype('f4'))
    np.testing.assert_allclose(check,dest[:128].astype('f4'),rtol=.001,atol=.001)
    for n in range(lock['old_n'],len(x),2048):
        z,_=t.old.base.extractor.extract(x[n:n+2048].astype('f4'))
        dest[n:n+len(z)]=z.astype('f2')
    dest.flush();del dest
    temp.replace(target)
    q.dump(prov,{'source':lock['sha256'],'sha256':q.sha(target),'id_sha256':m.rowhash(ids),'n':len(x),
                 'old_cached_fp16':q.sha(m.SRC/f'teacher_features_{seed}.npz'),'extractor':q.sha(m.SRC/f'neural_{seed}.pt')})
    return np.load(target,mmap_mode='r')


def sample_rows(y,ym):
    g=(ym-202501)*20+y
    assert g.min()==0 and g.max()==59
    order=np.argsort(g,kind='stable');counts=np.bincount(g,minlength=60)
    assert np.all(counts>0)
    return order,counts,np.r_[0,np.cumsum(counts)[:-1]]


def train(seed,bank,t,f,y,month,v,val):
    rec=OUT/f'{bank}_{seed}.json'
    if rec.exists():
        for step,h in q.read(rec)['states'].items():assert q.sha(head_path(bank,seed,int(step)))==h
        return
    gen=np.random.default_rng(seed+47119)
    p=np.repeat(np.array([.2,.3,.5])/20,20)
    order,counts,offset=sample_rows(y,month)
    initial=t.head.state_dict()
    torch.manual_seed(seed+99251)
    model=copy.deepcopy(t.head);model.load_state_dict(initial);model.train()
    opt=torch.optim.AdamW(model.parameters(),lr=.00035,weight_decay=.002)
    mean=t.mean.numpy();std=t.std.numpy()
    states={}; meta=dict(seed=seed,model=bank,n=len(y),group_n=counts.tolist())
    for step in range(1,MARKS[-1]+1):
        groups=gen.choice(60,size=384,p=p);u=gen.random(384)
        ix=order[offset[groups]+(u*counts[groups]).astype('i8')]
        batch=torch.from_numpy((f[ix].astype('f4')-mean)/std)
        pred=model(batch)
        loss=F.cross_entropy(pred,torch.from_numpy(y[ix]),label_smoothing=.02)
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if step not in MARKS:continue
        fp=head_path(bank,seed,step)
        torch.save(model.state_dict(),fp);states[str(step)]=q.sha(fp)
        model.eval();vp=r.rc.infer(model,v,512)
        m.to_npz(OUT/f'{bank}_{seed}_{step}_dev.npz',id=val['id'],prob=vp)
        model.train()
        print('trained',bank,seed,step,flush=True)
    q.dump(rec,dict(**meta,states=states,initial_replay=q.sha(r.REPLAY/'mixed20/teacher_selected.json'),
                    trainable=sum(v.numel() for v in model.parameters())))


def row_result(seed,label,step,mix,p,val):
    pred=p.argmax(1);parts=[]
    for k,mask in zip(('early','late'),q.block_masks(val)):
        a=q.metrics(val['y'][mask],pred[mask],m.C)
        parts.append(dict(seed=seed,period=k,family=label,step=step,mix=mix,n=int(mask.sum()),
                          natural=a['macro_f1'],uniform=a['uniform_macro_f1'],accuracy=a['accuracy']))
    return parts


def reduce_rules(rows):
    base={(a['seed'],a['period']):a for a in rows if a['family']==T0}
    grouped={}
    for a in rows:
        key=(a['family'],a['step'],a['mix'])
        b=base[a['seed'],a['period']]
        grouped.setdefault(key,[]).append([a['natural']-b['natural'],a['uniform']-b['uniform']])
    rule=[]
    for (name,step,mix),parts in grouped.items():
        d=np.asarray(parts)
        rule.append(dict(family=name,step=step,mix=mix,min_natural=float(d[:,0].min()),
                       mean_natural=float(d[:,0].mean()),min_uniform=float(d[:,1].min()),eligible=bool(
                           np.all(d[:,0]>=0) and np.all(d[:,1]>=-.003))))
    def rank(a):
        simpler={'baseline':0,'original_support':1,'expanded_support':2,'retrieval':3}
        return a['min_natural'],a['mean_natural'],-simpler[a['family']],-a['mix'],-a['step']
    baseline=next(x for x in rule if x['family']==T0)
    selected={T0:baseline}
    for bank in BANKS+('retrieval',):
        selected[bank]=max([baseline]+[x for x in rule if x['eligible'] and x['family']==bank],key=rank)
    champ=max(selected.values(),key=rank)
    return rule,selected,champ


def fit():
    protocol=OUT/'fit_design.json';pool=q.read(OUT/'pool_lock.json')
    design=dict(protocol=q.sha(m.HERE/'EXTENDED_PROTOCOL.md'),code=q.sha(Path(__file__)),
                pool=q.sha(OUT/'pool_lock.json'),retrieval_selection=q.sha(r.OUT/'selection_lock.json'),
                replay=q.sha(r.REPLAY/'mixed20/teacher_selected.json'),validation=q.sha(m.VAL),steps=list(MARKS),
                mix=list(MIXES),seeds=list(m.SEEDS))
    m.jsonlocked(protocol,design)
    neighbor=q.read(r.OUT/'selection_lock.json')['selected']
    with np.load(m.VAL) as z:val={k:z[k] for k in ('X','id','y','time_first')}
    rows=[]
    for seed in m.SEEDS:
        t=r.rc.Teacher('mixed20',seed)
        meta=pool['fits'][str(seed)]
        with np.load(OUT/f'fit_{seed}.npz') as d:y=d['y'].astype('int64');ym=d['day']//100
        f=make_feature_cache(seed,t,meta)
        # Exact fp32 validation (the older stored fitting feature tensors are fp16).
        vb=[]
        for lo in range(0,len(val['X']),1024):
            z,_=t.old.base.extractor.extract(val['X'][lo:lo+1024])
            vb.append(((z-t.mean.numpy())/t.std.numpy()).astype('f4'))
        v=np.concatenate(vb);del vb
        with np.load(r.OUT/f'dev_probs_{seed}.npz') as a:
            np.testing.assert_array_equal(a['id'],val['id'])
            base=a['base'];knn=(1-neighbor['mix'])*base+neighbor['mix']*a[str(neighbor['k'])]
        rows.extend(row_result(seed,T0,0,0,base,val))
        rows.extend(row_result(seed,'retrieval',int(neighbor['k']),float(neighbor['mix']),knn,val))
        for bank,n in zip(BANKS,(meta['old_n'],len(y))):
            train(seed,bank,t,f[:n],y[:n],ym[:n],v,val)
            for step in MARKS:
                with np.load(OUT/f'{bank}_{seed}_{step}_dev.npz') as a:
                    np.testing.assert_array_equal(a['id'],val['id'])
                    dev=a['prob']
                for mix in MIXES[1:]:
                    rows.extend(row_result(seed,bank,step,mix,(1-mix)*base+mix*dev,val))
        print('validated head families',seed,flush=True)
        del v,f,t,base
    ev.csvwrite(OUT/'development.csv',rows)
    rules,selection,champ=reduce_rules(rows)
    lock=dict(selection=selection,champion=champ,candidates=rules,development=q.sha(OUT/'development.csv'),
              design=q.sha(protocol),pool=design['pool'],retrieval=design['retrieval_selection'],
              models={bank:{str(s):q.read(OUT/f'{bank}_{s}.json')['states'] for s in m.SEEDS} for bank in BANKS})
    m.jsonlocked(OUT/'champion_lock.json',lock)
    print('CHAMPION',champ,flush=True)


class Teacher:
    """Frozen March-only global setting, canonical first-30-PPI input. No label input."""
    def __init__(self,seed,family='champion'):
        lock=q.read(OUT/'champion_lock.json')
        if family=='champion':cfg=lock['champion']
        elif family=='matched_original':cfg=dict(family=BANKS[0],step=1600,mix=.5)
        elif family=='matched_expanded':cfg=dict(family=BANKS[1],step=1600,mix=.5)
        else:cfg=lock['selection'][family]
        self.seed=seed;self.cfg=cfg;self.bank=cfg['family'];self.mix=cfg['mix']
        if self.bank=='retrieval':
            self.neighbor=r.ServingTeacher(seed,'selected')
        else:
            self.base=r.rc.Teacher('mixed20',seed)
            if self.bank!=T0:
                path=head_path(self.bank,seed,cfg['step'])
                assert q.sha(path)==lock['models'][self.bank][str(seed)][str(cfg['step'])]
                self.head=copy.deepcopy(self.base.head)
                self.head.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'));self.head.eval()

    def prob(self,x):
        if self.bank=='retrieval':return self.neighbor.prob(x)
        if self.bank==T0:return self.base.prob(x)
        parts=[]
        for lo in range(0,len(x),1024):
            f,q0=r.rc.extract('mixed20',self.base.old,x[lo:lo+1024])
            base=self.base.from_features(f,q0)
            z=(f-self.base.mean.numpy())/self.base.std.numpy()
            parts.append((1-self.mix)*base+self.mix*r.rc.infer(self.head,z,512))
        return np.concatenate(parts)

    def predict(self,x):
        return self.prob(x).argmax(1)


class Multi:
    """Share the exact retained encoders and tree across all confirmed readouts."""
    def __init__(self,seed):
        lock=q.read(OUT/'champion_lock.json')
        self.base=r.rc.Teacher('mixed20',seed);self.heads={};self.idx=None;self.cfg={}
        for name in PRESLOTS:
            if name=='champion':cfg=lock['champion']
            elif name.startswith('matched_'):cfg=dict(family=BANKS[int(name.endswith('expanded'))],step=1600,mix=.5)
            else:cfg=lock['selection'][name]
            self.cfg[name]=cfg
            bank,step=cfg['family'],cfg['step']
            if bank=='retrieval':
                if self.idx is None:self.idx=r.ServingTeacher(seed,'selected').index
            elif bank!=T0 and (bank,step) not in self.heads:
                fp=head_path(bank,seed,step);assert q.sha(fp)==lock['models'][bank][str(seed)][str(step)]
                net=copy.deepcopy(self.base.head);net.load_state_dict(torch.load(fp,weights_only=True,map_location='cpu'))
                self.heads[bank,step]=net.eval()

    def predict(self,x):
        out={k:[] for k in self.cfg}
        for lo in range(0,len(x),1024):
            f,q0=r.rc.extract('mixed20',self.base.old,x[lo:lo+1024])
            base=self.base.from_features(f,q0);z=(f-self.base.mean.numpy())/self.base.std.numpy()
            p={key:r.rc.infer(net,z,512) for key,net in self.heads.items()}
            for name,cfg in self.cfg.items():
                bank,step,w=cfg['family'],cfg['step'],cfg['mix']
                if bank==T0:a=base
                elif bank=='retrieval':
                    key=(bank,step)
                    if key not in p:p[key]=self.idx.predict_many(f,(step,))[step]
                    a=(1-w)*base+w*p[key]
                else:a=(1-w)*base+w*p[bank,step]
                out[name].append(a.argmax(1).astype('u1'))
        return {k:np.concatenate(v) for k,v in out.items()}


def confirm():
    lock=q.read(OUT/'champion_lock.json')
    assert q.sha(OUT/'development.csv')==lock['development']
    rows=[];external=[];services=[];cost=[]
    cats=q.read(m.SRC/'data.json')['classes']
    for seed in m.SEEDS:
        multi=Multi(seed)
        for split in ev.SPLITS:
            x,y,day,ids,w,h=ev.get_data(split)
            dest=OUT/f'pred_{split}_{seed}.npz';receipt=dest.with_suffix('.json')
            if receipt.exists():
                state=q.read(receipt)
                assert state['model']==q.sha(OUT/'champion_lock.json') and state['source']==h and state['pred']==q.sha(dest)
                with np.load(dest) as a:p={k:a[k] for k in PRESLOTS};np.testing.assert_array_equal(a['id'],ids)
            else:
                p=multi.predict(x)
                m.to_npz(dest,id=ids,y=y,day=day,weight=w,**p)
                q.dump(receipt,dict(model=q.sha(OUT/'champion_lock.json'),source=h,pred=q.sha(dest)))
            with np.load(r.OUT/f'pred_{split}_{seed}.npz') as a:
                np.testing.assert_array_equal(a['id'],ids);np.testing.assert_array_equal(p[T0],a[T0])
            for name,yp in p.items():
                mm=ev.metrics(ev.confusion(y,yp,w))
                rows.append(dict(seed=seed,split=split,family=name,n=len(y),weighted_n=float(w.sum()),**{k:float(mm[k]) for k in CHECK_NAMES}))
                for c in range(m.C):
                    services.append(dict(seed=seed,split=split,family=name,service=cats[c],f1=float(mm['services'][c]),
                                         support=int((y==c).sum())))
            print('confirmed additional support',split,seed,flush=True)
        for name,path,key in r.ext_data():
            with np.load(path) as a:x=a[key or 'x'].astype('f4');y=a['y'].astype(int)
            p=multi.predict(x)
            for family,yp in p.items():
                c=np.bincount(y,minlength=m.C);ok=np.bincount(y[yp==y],minlength=m.C)
                external.append(dict(site=name,seed=seed,family=family,n=len(y),classes=int((c>0).sum()),correct=int(ok.sum()),
                                     accuracy=float((y==yp).mean()),balanced_recall=float((ok[c>0]/c[c>0]).mean()),
                                     support=c.tolist(),hits=ok.tolist(),sha=q.sha(path)))
            np.testing.assert_array_equal(p['champion'],Teacher(seed,'champion').predict(x))
        candidate=Teacher(seed,'champion');rng=np.random.default_rng(seed+741)
        with np.load(m.VAL) as a:
            xx=a['X'][np.random.default_rng(70112).choice(len(a['id']),364,replace=False)]
        timing={'baseline':[],'champion':[]}
        for i,one in enumerate(xx):
            for name in rng.permutation(['baseline','champion']):
                model=multi.base if name=='baseline' else candidate
                start=time.perf_counter_ns()
                model.predict(one[None])
                if i>=32:timing[name].append((time.perf_counter_ns()-start)*1e-6)
        for name,times in timing.items():
            cfg=lock['champion'] if name=='champion' else lock['selection'][T0]
            extra=0
            if cfg['family'] in BANKS:extra=head_path(cfg['family'],seed,cfg['step']).stat().st_size
            if cfg['family']=='retrieval':extra=(r.OUT/f'index_{seed}.npz').stat().st_size
            cost.append(dict(seed=seed,family=name,n=len(times),p50_ms=float(np.percentile(times,50)),
                             p95_ms=float(np.percentile(times,95)),extra_artifact_bytes=extra))
    for path,tab in [('scores',rows),('services',services),('external',external),('cost',cost)]:
        ev.csvwrite(OUT/f'{path}.csv',tab)
    q.dump(OUT/'confirmation_receipt.json',dict(selection=q.sha(OUT/'champion_lock.json'),script=q.sha(Path(__file__)),
           results={name:q.sha(OUT/f'{name}.csv') for name in ('scores','external','services','cost')}))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['fit','test']);a=ap.parse_args()
    m.setup()
    with threadpool_limits(limits=1):
        if a.phase=='fit':fit()
        else:confirm()

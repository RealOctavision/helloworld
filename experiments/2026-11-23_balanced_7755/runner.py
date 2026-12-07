"""Balanced-data control of the wide-head whole_flow_with_ipt recipe (2026-11-23, copied from 2026-11-22_domain_cnn).
When protocol.json has "balanced" (prepare.py: every service has exactly 7,755 distinct train flows), every stage samples
rows uniformly (base: uniform over services, as before; joint: uniform instead of sqrt-prior), calibration uses the matching
uniform training prior, the original batch-order hash checks are skipped, and only the splits present are evaluated.
Oversampling grid (2026-11-23): env ALPHA=a samples services with probability ~ n_c**a in both stages (n_c = that stage's
train rows of service c; a=0 equal per service, a=1 no oversampling), gives the tree row weights ~ n_c**(a-1), and calibrates
from the matching training prior. PROTOCOL / DATA_DIR pick the protocol file and the unpacked-data folder (default protocol.json, data).
Original docstring:
Domain-decomposed variant of the wide-head whole_flow_with_ipt recipe (2026-11-21_widehead_final).
Env: GROUPS=1 -> base-stage position head predicts SNI domain groups (groups.json, sub_train.npy; training-time only),
service logits = log-sum-exp of each service's groups, loss = service CE + GROUP_WEIGHT * group CE.
CTX=stats_burst -> joint-stage context = 69 flow statistics + 25 direction-run features. Everything else is unchanged."""
import argparse
import os
import gc
import hashlib
import json
import math
from pathlib import Path
import time
import zipfile

import numpy as np
import torch
import xgboost as xgb
from torch import nn
from torch.nn import functional as F

import core
import fit_bias
from context_model import ContextClassifier
from features import features

H = Path(__file__).resolve().parent
P = json.loads((H/os.environ.get('PROTOCOL','protocol.json')).read_text())
DATA = H/os.environ.get('DATA_DIR','data')
PACKS = Path(os.environ.get('PACKS', H.parent))
ARM = 'with_ipt'
SEED = int(os.environ.get('SEED', '815'))  # seed replicates: base seed SEED, joint seed 8916+(SEED-815)
JOINT_SEED = 8916 + (SEED - 815)
SCOPE = os.environ.get('CTX', 'stats')  # 'stats' (original recipe) or 'stats_burst' (+25 direction-run features from the first 30 packets)
GROUP_WEIGHT = float(os.environ.get('GROUP_WEIGHT', '1'))  # weight of the domain-group loss when core.GROUPS (base stage only)
SUB = np.load(H/'sub_train.npy', mmap_mode='r') if core.GROUPS else None  # training-time sub-labels, aligned with the train split
BASE_CONFIG = dict(P['base'], seed=SEED)
BALANCED = 'balanced' in P  # balanced-data control: uniform sampling in every stage
ALPHA = float(os.environ['ALPHA']) if 'ALPHA' in os.environ else None  # oversampling grid: service probability ~ n_c**ALPHA
TRAIN_COUNTS = None  # joint-stage train rows per service (set in run); used by calibrate when ALPHA is set


def class_q(counts):
    q=np.asarray(counts,dtype='f8')**ALPHA
    return q/q.sum()
CHECKS = {
    'base': '25da168b26b057c0553aa2dab598b4313916e05d56adacc76c24b1460a50d1a9',
    'joint': '3a3418d944e60ae9265b692906254edbd6f77891fd73c72bb8e1e6a88ae6e7d2',
}


def unpack(split):
    dest = DATA/split
    if (dest/'ready').exists():
        return
    dest.mkdir(parents=True,exist_ok=True)
    n = P['splits'][split]['rows']
    arrays = {}
    cursor = 0
    for part in (p for p in P['parts'] if p['split']==split):
        path = PACKS/part['name']
        lo,hi = part['lo'],part['hi']
        assert cursor==lo and core.sha(path)==part['sha256']
        with np.load(path) as data:
            size = data['size']
            block = dict(X=np.stack((data['ipt'],np.sign(size),np.abs(size)),axis=1).astype('f4'))
            block.update({k:data[k] for k in data.files if k not in ['size','ipt']})
            for key,value in block.items():
                if key not in arrays:
                    arrays[key] = np.lib.format.open_memmap(dest/(key+'.npy'),'w+',dtype=value.dtype,shape=(n,*value.shape[1:]))
                arrays[key][lo:hi]=value
        cursor=hi
    assert cursor==n and np.bincount(arrays['y'],minlength=53).tolist()==P['splits'][split]['support']
    for a in arrays.values():a.flush()
    (dest/'ready').touch()
    print('DATA_READY',split,n,flush=True)


class Cohort:
    def __init__(self,split,codes):
        unpack(split)
        self.data = {p.stem:np.load(p,mmap_mode='r') for p in (DATA/split).glob('*.npy')}
        mapping = np.full(53,-1,dtype='i2')
        mapping[codes] = np.arange(len(codes))
        labels = mapping[self.data['y']]
        self.rows = np.flatnonzero(labels>=0)
        self.y = labels[self.rows].astype('i8')
        self.k = len(codes)
        assert np.bincount(self.y,minlength=self.k).min()>0

    def selected(self,key):
        return self.data[key][self.rows]

    def lengths(self):
        out = np.empty(len(self.rows),'u1')
        for lo in range(0,len(out),32768):
            chunk=self.rows[lo:lo+32768]
            out[lo:lo+len(chunk)]=np.searchsorted([8,16,29],(self.data['X'][chunk,1]!=0).sum(1))
        return out


@torch.inference_mode()
def infer(model,data,where=None,tree=None):
    model.eval()
    rows=data.rows if where is None else data.rows[where]
    out=np.empty((len(rows),data.k),'f4')
    for lo in range(0,len(rows),32768):
        ix=rows[lo:lo+32768]
        xx=data.data['X'][ix]
        ff=features(xx,data.data['s'][ix],ARM,SCOPE) if tree is not None else None
        ft=features(None,data.data['s'][ix],ARM,'stats') if tree is not None else None
        for j in range(0,len(ix),1024):
            x=torch.as_tensor(xx[j:j+1024],device='cuda')
            z=model(x) if ff is None else model(x,torch.as_tensor(ff[j:j+1024],device='cuda'))
            out[lo+j:lo+j+len(z)] = z.cpu().numpy()
        if tree is not None:
            pred=tree.predict(xgb.DMatrix(ft,nthread=2),output_margin=True)
            out[lo:lo+len(ix)] = .75*out[lo:lo+len(ix)] + .25*pred
    assert np.isfinite(out).all()
    return out


def recover_base_metadata(out,train):
    """Rebuild the completed base-stage sampling ledger after an interrupted JSON write."""
    import re
    path=H/'first_attempt.log'
    log=path.read_text()
    assert 'Object of type int64 is not JSON serializable' in log
    history=[dict(step=int(step),macro_f1=float(score)) for step,score in
             re.findall(r'^VALID '+out.name+r' (\d+) ([0-9.]+)$',log,re.M)]
    assert [v['step'] for v in history]==list(range(8000,48001,8000))
    limit=int(np.searchsorted(train.rows,P['base_n']))
    rows=train.rows[:limit]
    y=train.y[:limit]
    buckets=[np.flatnonzero(y==c) for c in range(train.k)]
    sizes=np.array([len(b) for b in buckets])
    indices=np.concatenate(buckets)
    offsets=np.r_[0,np.cumsum(sizes)[:-1]]
    q=np.ones(train.k)/train.k
    cdf=np.cumsum(q);cdf/=cdf[-1]
    rng=np.random.default_rng(BASE_CONFIG['seed'])
    order=hashlib.sha256()
    for _ in range(48):
        uniforms=rng.random((1000,2,128))
        labels=np.searchsorted(cdf,uniforms[:,0],side='right')
        rank=(uniforms[:,1]*sizes[labels]).astype('i8')
        order.update(rows[indices[offsets[labels]+rank]].tobytes())
    digest=order.hexdigest()
    if train.k==53:assert digest==CHECKS['base']
    core.dump(out/'base.json',dict(rows=limit,steps=48000,seed=BASE_CONFIG['seed'],
              support=sizes.tolist(),batch_order_sha256=digest,history=history,
              metadata_recovery='Order regenerated from original RNG. Diagnostic history recovered from 6-decimal logs. Original selected base.pt preserved.'))
    print('RECOVERED_BASE_METADATA',out.name,digest,flush=True)


def train_stage(out,stage,train,prior,cal,valid):
    joint = stage=='joint'
    filename = out/(stage+'.pt')
    config = dict(BASE_CONFIG,context_scope=SCOPE,context_seed=JOINT_SEED,num_class=train.k)
    if filename.exists():
        if not joint and not (out/'base.json').exists():recover_base_metadata(out,train)
        return
    core.setup(2 if joint else 4)
    if joint:
        model = ContextClassifier(config,ARM).cuda()
        model.base.load_state_dict(torch.load(out/'base.pt',map_location='cpu',weights_only=True))
        seed,steps,rates=JOINT_SEED,16000,[5e-5,5e-4]
        q=(class_q(np.bincount(train.y,minlength=train.k)) if ALPHA is not None else
           np.ones(train.k)/train.k if BALANCED else np.sqrt(prior)/np.sqrt(prior).sum())
        extra=list(model.packet.parameters())+list(model.metadata.parameters())+list(model.residual.parameters())
        params=[dict(params=model.base.parameters(),lr=rates[0]),dict(params=extra,lr=rates[1])]
        torch.manual_seed(seed)
        limit=len(train.rows)
    else:
        seed,steps,rates=config['seed'],config['steps'],[config['lr']]
        torch.manual_seed(seed)
        model=core.Classifier(seed,ARM,'position','public','train').cuda()
        init=hashlib.sha256(b''.join(v.cpu().numpy().tobytes() for v in model.state_dict().values())).hexdigest()
        # widehead: the head differs, so the original initial-state hash cannot match; backbone init is unchanged.
        params=model.parameters()
        limit=int(np.searchsorted(train.rows,P['base_n']))
        q=class_q(np.bincount(train.y[:limit],minlength=train.k)) if ALPHA is not None else prior**0
        q=q/q.sum()
    y=train.y[:limit]
    rows=train.rows[:limit]
    buckets=[np.flatnonzero(y==c) for c in range(train.k)]
    opt=torch.optim.AdamW(params,lr=rates[0],weight_decay=.01)
    rng=np.random.default_rng(seed)
    order=hashlib.sha256()
    best=-1
    history=[]
    if joint:
        ff=np.empty((limit,{'stats':69,'stats_burst':94}[SCOPE]),'f4')
        for lo in range(0,limit,32768):
            chunk=rows[lo:lo+32768]
            ff[lo:lo+len(chunk)]=features(train.data['X'][chunk],train.data['s'][chunk],ARM,SCOPE)
    else:
        ci=cal.selected('basecal')
    print('START',out.name,stage,limit,steps,flush=True)
    for step in range(1,steps+1):
        model.train()
        labels=(np.minimum(np.searchsorted(np.cumsum(q),rng.random(128)),train.k-1) if joint
                else rng.choice(train.k,128,p=q))
        uniform=rng.random(128)
        batch=np.array([buckets[c][min(int(u*len(buckets[c])),len(buckets[c])-1)] for c,u in zip(labels,uniform)])
        source=rows[batch]
        order.update(source.tobytes())
        rate=min(1,step/500)*(.01+.99*(1+math.cos(math.pi*step/steps))/2)
        for pg,lr in zip(opt.param_groups,rates):pg['lr']=lr*rate
        x=torch.as_tensor(train.data['X'][source],device='cuda')
        opt.zero_grad(set_to_none=True)
        z=model(x,torch.as_tensor(ff[batch],device='cuda')) if joint else model(x)
        loss=F.cross_entropy(z,torch.as_tensor(y[batch],device='cuda'))
        if core.GROUPS and not joint:
            g=torch.as_tensor(np.asarray(SUB[source],dtype='i8'),device='cuda');known=g>=0
            if known.any():loss=loss+GROUP_WEIGHT*F.cross_entropy(model.head[-1].groups[known],g[known])
        loss.backward()
        norm=nn.utils.clip_grad_norm_(model.parameters(),5.)
        opt.step()
        if step%2000==0:
            assert torch.isfinite(loss) and torch.isfinite(norm)
            print('TRAIN',out.name,stage,step,round(float(loss.detach()),4),flush=True)
        if not joint and step%config['eval_every']==0:
            cz=infer(model,cal,ci)
            bias=core.calibration(cz,cal.y[ci],prior,q)['bias']
            vz=infer(model,valid)
            score=core.metric(valid.y,(vz+np.asarray(bias)).argmax(1))['macro_f1']
            history.append(dict(step=step,macro_f1=score))
            if score>best:
                best=score
                torch.save(model.state_dict(),out/'base_best.pt')
            print('VALID',out.name,step,round(score,6),flush=True)
    digest=order.hexdigest()
    if train.k==53 and SEED==815 and not BALANCED and ALPHA is None:assert digest==CHECKS[stage],(digest,CHECKS[stage])
    if joint:torch.save(model.state_dict(),filename)
    else:(out/'base_best.pt').replace(filename)
    core.dump(out/(stage+'.json'),dict(history=history,rows=limit,seed=seed,steps=steps,
              batch_order_sha256=digest,support=np.bincount(y,minlength=train.k).tolist()))
    print('TRAINED',out.name,stage,flush=True)


def train_tree(out,train):
    file=out/'tree.ubj'
    params=dict(P['tree']['params'],num_class=train.k)
    model=xgb.Booster(params)
    if file.exists():
        model.load_model(file)
        model.set_param({'device':'cuda','nthread':2})
        return model
    n=len(train.y)
    f=np.empty((n,69),'f4')
    for lo in range(0,n,32768):
        ix=train.rows[lo:lo+32768]
        f[lo:lo+len(ix)]=features(None,train.data['s'][ix],ARM,'stats')
    if ALPHA is None:
        w=(n/(train.k*np.bincount(train.y)))[train.y].astype('f4')
    else:
        w=(np.bincount(train.y,minlength=train.k).astype('f8')**(ALPHA-1))[train.y];w=(w*n/w.sum()).astype('f4')
    tr=xgb.QuantileDMatrix(f,label=train.y,weight=w,max_bin=128,nthread=2)
    del f
    gc.collect()
    model=xgb.Booster(params,[tr])
    for i in range(P['tree']['rounds']):
        model.update(tr,i)
        if (i+1)%50==0:print('TREE',out.name,i+1,flush=True)
    model.save_model(file)
    core.dump(out/'tree.json',dict(params=params,rounds=P['tree']['rounds'],rows=n,sha256=core.sha(file)))
    return model


def calibrate(out,model,tree,prior,cal,selection):
    cz=infer(model,cal,tree=tree)
    vz=infer(model,selection,tree=tree)
    ci,vi=cal.selected('probe'),selection.selected('probe')
    q=np.ones(cal.k)/cal.k if BALANCED else np.sqrt(prior)/np.sqrt(prior).sum()
    effective=np.exp(.75*np.log(q)-.25*np.log(cal.k));effective/=effective.sum()
    if ALPHA is not None:effective=q=class_q(TRAIN_COUNTS)  # CNN sampling and tree weights both give service mass ~ n_c**ALPHA
    pcz,pvz=cz[ci],vz[vi]
    start=np.asarray(core.calibration(pcz,cal.y[ci],prior,effective)['bias'],dtype='f4')
    b,_=fit_bias.fit(pcz,cal.y[ci],start)
    def select_strength(start, fitted, z, y, groups=None):
        options=[]
        for strength in [0.,.5,1.]:
            bias=start+strength*(fitted-start)
            pred=(z+(bias if groups is None else bias[groups])).argmax(1)
            score=core.metric(y,pred)['macro_f1']
            options.append((score,strength,bias))
        return max(options,key=lambda v:(v[0],-v[1]))
    _,shrink,initial=select_strength(start,b,pvz,selection.y[vi])
    del pcz,pvz
    b,_=fit_bias.fit(cz,cal.y,initial)
    cg,vg=cal.lengths(),selection.lengths()
    bb=np.tile(b,(4,1))
    cp=(cz+b).argmax(1)
    for g in range(4):
        keep=cg==g
        fixed=np.bincount(cal.y[~keep]*cal.k+cp[~keep],minlength=cal.k**2).reshape(cal.k,cal.k)
        bb[g],_=fit_bias.fit(cz[keep],cal.y[keep],b,fixed_cm=fixed)
        cp[keep]=(cz[keep]+bb[g]).argmax(1)
    score,strength,bias=select_strength(b[None,:],bb,vz,selection.y,vg)
    core.dump(out/'frozen.json',dict(bias=bias.tolist(),shrink=shrink,length_strength=strength,
              length_bounds=[8,16,29],selection_macro_f1=score,cal_rows=len(cal.y),selection_rows=len(selection.y),
              seed=JOINT_SEED,tree_weight=.25,cnn_weight=.75,cal_probe=int(ci.sum()),selection_probe=int(vi.sum()),
              checkpoint_sha256=core.sha(out/'joint.pt'),tree_sha256=core.sha(out/'tree.ubj')))
    print('FROZEN',out.name,score,flush=True)


def run(name):
    out=H/os.environ.get('RUN',name)
    out.mkdir(exist_ok=True)
    codes=P['cohorts'][name]['codes']
    core.C=fit_bias.C=len(codes)
    prior=np.array(P['train_population'],dtype='f8')[codes]
    prior/=prior.sum()
    train,cal,valid=(Cohort(s,codes) for s in ['train','calibration','base_valid'])
    global TRAIN_COUNTS
    TRAIN_COUNTS=np.bincount(train.y,minlength=train.k)
    core.dump(out/'sampling.json',dict(alpha=ALPHA,protocol=os.environ.get('PROTOCOL','protocol.json'),train_rows=int(len(train.y)),
              base_rows=int(np.searchsorted(train.rows,P['base_n'])),train_counts=TRAIN_COUNTS.tolist()))
    for stage in ['base','joint']:
        train_stage(out,stage,train,prior,cal,valid)
        gc.collect()
        torch.cuda.empty_cache()
    tree=train_tree(out,train)
    model=ContextClassifier(dict(BASE_CONFIG,num_class=train.k,context_scope=SCOPE,context_seed=JOINT_SEED),ARM).cuda()
    model.load_state_dict(torch.load(out/'joint.pt',map_location='cpu',weights_only=True))
    if not (out/'frozen.json').exists():
        calibrate(out,model,tree,prior,cal,Cohort('selection',codes))
    frozen=json.loads((out/'frozen.json').read_text())
    for split in [s for s in ['test','xs_test'] if s in P['splits']]:
        test=Cohort(split,codes)
        z=infer(model,test,tree=tree)
        pred=(z+np.array(frozen['bias'])[test.lengths()]).argmax(1)
        m=test.selected('month')
        overall=core.metric(test.y,pred)
        monthly={str(month):core.metric(test.y[m==i],pred[m==i]) for i,month in enumerate(P['months'])}
        core.dump(out/(split+'.json'),dict(overall=overall,by_month=monthly,raw=core.metric(test.y,z.argmax(1)),
                   classes=P['cohorts'][name]['classes'],codes=codes,device=torch.cuda.get_device_name(),
                   torch=torch.__version__,xgboost=xgb.__version__,freeze_sha256=core.sha(out/'frozen.json')))
        np.save(out/(split+'_pred.npy'),np.asarray(codes,'u1')[pred])
        print('RESULT',name,split,overall['rows'],overall['macro_f1'],overall['accuracy'],flush=True)
    archive=H/(out.name+'_results.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for file in sorted(out.iterdir()):
            if file.suffix in {'.json','.npy','.pt'}:z.write(file,file.name)
    print('ARCHIVE',name,core.sha(archive),flush=True)


if __name__=='__main__':
    import importlib.metadata as md
    assert torch.cuda.is_available() and torch.__version__==BASE_CONFIG['pytorch']
    assert xgb.__version__==P['tree']['xgboost'] and md.version('cesnet-models')=='0.4.1'
    assert core.sha(core.PUBLIC)==BASE_CONFIG['public_sha256']
    parser=argparse.ArgumentParser()
    parser.add_argument('cohort',choices=P['cohorts'])
    run(parser.parse_args().cohort)

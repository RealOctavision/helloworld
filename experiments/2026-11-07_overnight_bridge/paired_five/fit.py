"""Five genuinely fitted teachers and paired same-student transfer controls in every budget/date cell."""
import argparse,copy,hashlib,itertools,json,sys,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
TD=HERE.parent/'teacher'
sys.path.insert(0,str(TD))
import matrix as m
import replicates as rep
q=m.q
# Precedence ensures early access for primary study as soon as the corresponding teacher is bound.
CELLS=('q116000','jan4000','q14000','jan16000')
SEEDS=(301,302,303,304,305)
ARMS=('public_CE','public_KD','adapted_CE','adapted_KD','adapted_singleKD')
STEPS=1700
def cell_path(key,seed):return (TD if seed<=302 else rep.REPS)/'matrix'/f'{key}_s{seed}'
def data(key,seed):
    folder=TD if seed<=302 else rep.REPS
    file=m.SRC/f'fit_{seed}.npz' if seed<=302 else rep.SOURCE
    with np.load(folder/f'indices_{seed}.npz') as z:ix=z[key]
    with np.load(file) as z:x,y,ids=(z[k][ix] for k in ('X','y','id'))
    info=q.read(folder/'design_lock.json')
    cell=info['seeds'][str(seed)]['cells'][key] if seed<=302 else info['cells'][f'{key}_s{seed}']
    assert m.rowhash(ids)==cell['id_sha256'] and np.array_equal(np.bincount(y),np.full(20,len(y)//20))
    return x.astype('f4',copy=False),y.astype('i8',copy=False),ids
def lock():
    files=[HERE/'PLAN.md',Path(__file__),TD/'design_lock.json',rep.REPS/'design_lock.json',
           TD/'matrix.py',TD/'replicates.py',Path(q.__file__),q.PUBLIC]
    m.jsonlocked(HERE/'design.json',dict(files={str(f.relative_to(ROOT)):q.sha(f) for f in files},cells=list(CELLS),
                                         seeds=list(SEEDS),arms=list(ARMS),steps=STEPS))
def teacher_parts(key,seed):
    cell=cell_path(key,seed)
    ck=cell/'single.pt'; hp=cell/'global_raw_temporal.pt'
    for f in [ck,hp]:
        assert q.read(f.with_suffix('.json'))['sha256']==q.sha(f)
    deep=q.lib.Teacher(20)
    state=torch.load(ck,weights_only=True,map_location='cpu')
    deep.load_state_dict(state)
    extractor=q.TemporalFeatures(deep.eval(),20)
    params=torch.load(hp,weights_only=True,map_location='cpu')
    model=q.FeatureHead(len(params['mean']),20).eval()
    model.load_state_dict(params['model'])
    def prob(x):
        outputs=[[],[]]
        for i in range(0,len(x),1536):
            feats,single=extractor.extract(x[i:i+1536])
            feats=(feats-params['mean'].numpy())/params['std'].numpy()
            both=.75*q.softmax(q.infer(model,feats,512))+.25*single
            outputs[0].append(single);outputs[1].append(both)
        return tuple(np.concatenate(v) for v in outputs)
    return state,prob
def tensors_digest(state):
    h=hashlib.sha256()
    for k,v in state.items():
        h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def train(key,seed):
    out=HERE/f'{key}_s{seed}'
    out.mkdir(exist_ok=True)
    tx,y,ids=data(key,seed)
    state,teacher=teacher_parts(key,seed)
    single,both=teacher(tx)
    for qtar in [single,both]:
        assert qtar.shape==(len(y),20) and np.isfinite(qtar).all()
        np.testing.assert_allclose(qtar.sum(1),1,atol=1e-5)
    targets={'single':torch.from_numpy(single),'dual':torch.from_numpy(both)}
    del teacher
    modelpub=q.lib.make_teacher(20,seed,q.PUBLIC).eval()
    pub=modelpub.state_dict()
    init={}
    for flavor,weights in [('public',pub),('adapted',state)]:
        torch.manual_seed(seed+50197)
        model=q.Prefix(20,3,weights)
        init[flavor]=copy.deepcopy(model.state_dict())
        assert sum(v.numel() for v in model.parameters())==443528
    for k,v in init['public'].items():
        if k.startswith('readout.'):assert torch.equal(v,init['adapted'][k])
    tx=torch.from_numpy(tx);ty=torch.from_numpy(y)
    input_hash=m.rowhash(ids)
    logs={}
    for arm in ARMS:
        file=out/(arm+'.pt'); recfile=out/(arm+'.json')
        if recfile.exists():
            rec=q.read(recfile);assert rec['sha256']==q.sha(file) and rec['ids']==input_hash
            logs[arm]=rec
            continue
        mode,objective=arm.split('_')
        model=q.Prefix(20,3)
        model.load_state_dict(init[mode])
        g=torch.Generator().manual_seed(seed+90187)
        torch.manual_seed(seed+37517)
        opt=torch.optim.AdamW(model.parameters(),lr=.00015,weight_decay=.00015)
        sampler=hashlib.sha256()
        for step in range(1,STEPS+1):
            model.train()
            rows=torch.randint(len(y),(112,),generator=g)
            sampler.update(rows.numpy().tobytes())
            batch=tx[rows]
            if step%2:
                mask=batch[:,1]!=0
                noise=torch.randint(-8,9,batch[:,2].shape,generator=g)
                sampler.update(noise.numpy().tobytes())
                batch[:,2]=torch.where(mask,(batch[:,2]+noise).clamp(1,1500),0)
            logits=model(batch)
            loss=F.cross_entropy(logits,ty[rows],label_smoothing=.015)
            if objective!='CE':
                prob=targets['single' if objective=='singleKD' else 'dual'][rows]
                loss=.6*loss+.4*F.kl_div(logits.log_softmax(1),prob,reduction='batchmean')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),3.,error_if_nonfinite=True)
            opt.step()
        temp=file.with_suffix('.tmp')
        torch.save(model.state_dict(),temp);temp.replace(file)
        rec=dict(sha256=q.sha(file),seed=seed,key=key,arm=arm,ids=input_hash,rows=len(y),steps=STEPS,
                 last_loss=float(loss.detach()),sampling=sampler.hexdigest(),final_rng=m.rowhash(torch.get_rng_state().numpy()),
                 initial=tensors_digest(init[mode]),readout_init=tensors_digest({k:v for k,v in init[mode].items() if k.startswith('readout.')}),
                 teacher_head=q.sha(cell_path(key,seed)/'global_raw_temporal.pt'),teacher_encoder=q.sha(cell_path(key,seed)/'single.pt'),
                 target_single=m.rowhash(single),target_dual=m.rowhash(both))
        q.dump(recfile,rec)
        logs[arm]=rec
        print('fit',key,seed,arm,'last loss',round(float(loss.detach()),4),flush=True)
    for field in ['sampling','final_rng','readout_init','target_single','target_dual']:
        assert len({v[field] for v in logs.values()})==1,field
    m.jsonlocked(out/'complete.json',{arm:v['sha256'] for arm,v in logs.items()})

def queue():
    m.setup();lock()
    slots=[(key,s) for key in CELLS for s in SEEDS]
    while True:
        todo=[(k,s) for k,s in slots if not (HERE/f'{k}_s{s}'/'complete.json').exists()]
        if not todo:break
        ready=[(k,s) for k,s in todo if (cell_path(k,s)/'global_raw_temporal.json').exists()]
        if not ready:time.sleep(45);continue
        train(*ready[0])
    m.jsonlocked(HERE/'training_complete.json',dict(design=q.sha(HERE/'design.json'),
                 all_fits={f'{k}_s{s}':q.sha(HERE/f'{k}_s{s}'/'complete.json') for k,s in slots}))
    print('ALL 100 student fits frozen',flush=True)
if __name__=='__main__':queue()

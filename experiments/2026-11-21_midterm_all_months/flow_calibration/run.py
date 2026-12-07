"""Paired 2x2 test of flow features and class decision offsets on frozen M2."""
import copy
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import time
import zipfile

import numpy as np
import torch
from torch import nn

from cnn_comparison import Classifier
from flow_core import flow_features
from original_train import metrics

HERE = Path(__file__).resolve().parent
P = json.loads((HERE/'protocol.json').read_text())
OUT = HERE/'results'


def sha(path):
    with path.open('rb') as fp:
        return hashlib.file_digest(fp,'sha256').hexdigest()


def load_inputs():
    n = sum(p['rows'] for p in P['parts'])
    x = torch.empty(n,3,30,device='cuda')
    stats = torch.empty(n,69,device='cuda')
    y, split, month = (np.empty(n,dtype='u1') for _ in range(3))
    pos = 0
    for part in P['parts']:
        path = HERE.parent/part['name']
        assert sha(path)==part['sha256']
        sl = slice(pos,pos+part['rows'])
        with np.load(path) as a:
            signed = a['size']
            raw = np.stack([a['ipt'],np.sign(signed),np.abs(signed)],axis=1)
            x[sl] = torch.from_numpy(raw.astype('f4')).cuda()
            stats[sl] = flow_features(torch.from_numpy(a['stats']).cuda(),'with_ipt','full')
            y[sl],split[sl],month[sl] = a['y'],a['split'],a['month']
        pos = sl.stop
    assert torch.isfinite(stats).all()
    return x,stats,y,split,month


@torch.inference_mode()
def cnn_logits(cnn,x,rows,k):
    out = torch.empty(len(rows),k,device='cuda')
    with torch.autocast('cuda',dtype=torch.bfloat16):
        for offset in range(0,len(rows),1024):
            sl = slice(offset,offset+1024)
            out[sl] = cnn(x[rows[sl]]).float()
    assert torch.isfinite(out).all()
    return out


@torch.no_grad()
def with_statistics(head,base,stats,rows):
    head.eval()
    logit = base.clone()
    for lo in range(0,len(rows),4096):
        sl = slice(lo,lo+4096)
        logit[sl] += head(stats[rows[sl]])
    assert torch.isfinite(logit).all()
    return logit


def fit_head(raw,s,rows,y,k):
    torch.manual_seed(P['seed'])
    head = nn.Sequential(nn.Linear(69,256),nn.GELU(),nn.LayerNorm(256),nn.Dropout(.1),
                         nn.Linear(256,128),nn.GELU(),nn.Linear(128,k)).cuda()
    nn.init.zeros_(head[-1].weight)
    nn.init.zeros_(head[-1].bias)
    opt = torch.optim.AdamW(head.parameters(),lr=P['head_lr'],weight_decay=.01,fused=True)
    tr, va = rows['train'], rows['selection']
    labels = torch.from_numpy(y['train']).cuda()
    batch,epochs = P['head_batch'],P['head_epochs']
    sched = torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=P['head_lr'],
        total_steps=math.ceil(len(tr)/batch)*epochs,pct_start=.05,cycle_momentum=False)
    best, history = None, []
    for epoch in range(1,epochs+1):
        head.train()
        loss_sum = torch.zeros((),device='cuda')
        for ix in torch.randperm(len(tr),device='cuda').split(batch):
            opt.zero_grad(set_to_none=True)
            score = raw['train'][ix] + head(s[tr[ix]])
            loss = nn.functional.cross_entropy(score,labels[ix])
            loss.backward()
            opt.step()
            sched.step()
            loss_sum += loss.detach()*len(ix)
        avg_loss = loss_sum.item()/len(tr)
        assert math.isfinite(avg_loss)
        pred = with_statistics(head,raw['selection'],s,va).argmax(1).cpu().numpy()
        f1 = metrics(y['selection'],pred,k)['macro_f1']
        history.append(dict(epoch=epoch,train_ce=avg_loss,validation_f1=f1))
        print('stats epoch',epoch,'validation',round(f1,5),flush=True)
        if best is None or f1>best[0]:
            best = f1,epoch,copy.deepcopy(head.state_dict())
    head.load_state_dict(best[2])
    return head,best[1],history


def macro(y,p,k):
    cm = np.bincount(y*k+p,minlength=k*k).reshape(k,k)
    denom = cm.sum(0)+cm.sum(1)
    return float(np.divide(2*cm.diagonal(),denom,out=np.zeros(k),where=denom>0).mean())


def fit_bias(cal,y,val,vy):
    """Fixed coordinate grids from the project, matching argmax's lower-index ties."""
    k = cal.shape[1]
    fitted = np.zeros(k,dtype='f4')
    scores = cal.copy()
    row = np.arange(len(y))
    order = np.argsort(-np.bincount(y,minlength=k),kind='stable')
    for grid in [(-1.,-.5,0.,.5,1.),(-.5,-.25,0.,.25,.5),(-.25,0.,.25)]:
        for c in order:
            col = scores[:,c].copy()
            scores[:,c] = -np.inf
            other = scores.argmax(1)
            threshold = scores[row,other]
            def candidate(delta):
                v = col+delta
                p = np.where((v>threshold)|((v==threshold)&(c<other)),c,other)
                return macro(y,p,k),-abs(delta)
            delta = max(grid,key=candidate)
            fitted[c] += delta
            scores[:,c] = col+delta
    candidates = {a:macro(vy,(val+a*fitted).argmax(1),k) for a in (0.,.25,.5,.75,1.)}
    shrink = max(candidates,key=lambda a:(candidates[a],-a))
    return dict(bias=(shrink*fitted).tolist(),fitted=fitted.tolist(),
                shrink=shrink,validation=candidates)


def run_cohort(name,data,base_dir=HERE):
    start = time.monotonic()
    x,s,source,split,month = data
    codes = P['cohorts'][name]['codes']
    k = len(codes)
    lookup = np.full(53,-1,dtype='i8')
    lookup[codes] = np.arange(k)
    labels = lookup[source]
    rows,y = {},{}
    for part in ('train','calibration','selection','test'):
        ix = np.flatnonzero((labels>=0)&(split==P[part+'_split']))
        expected = np.array([np.asarray(P['expected'][part][str(m)])[codes] for m in P['months']])
        assert np.array_equal(expected,np.bincount(month[ix].astype('i8')*k+labels[ix],
                                                  minlength=12*k).reshape(12,k))
        rows[part] = torch.from_numpy(ix).cuda()
        y[part] = labels[ix]
        if part=='test':
            test_months = month[ix]
    cnn = Classifier(HERE/'public.pth',P['seed'],'with_ipt')
    if k!=20:
        cnn.head = nn.Linear(448,k)
    ckpt = base_dir/(name+'.pt')
    assert sha(ckpt)==P['base_models'][name]
    cnn.load_state_dict(torch.load(ckpt,weights_only=True,map_location='cpu'),strict=True)
    cnn.cuda().eval().requires_grad_(False)
    print('start',name,flush=True)
    raw = {part:cnn_logits(cnn,x,rows[part],k) for part in ('train','calibration','selection')}
    head,epoch,history = fit_head(raw,s,rows,y,k)
    biases = {}
    for model in ('packet','flow'):
        def scores(part):
            z = raw[part]
            if model=='flow':
                z = with_statistics(head,z,s,rows[part])
            return z.cpu().numpy()
        biases[model] = fit_bias(scores('calibration'),y['calibration'],scores('selection'),y['selection'])
        print('bias',model,'shrink',biases[model]['shrink'],flush=True)
    torch.save({key:v.cpu() for key,v in head.state_dict().items()},OUT/(name+'_head.pt'))
    settings = dict(base_checkpoint_sha256=sha(ckpt),stats_checkpoint_sha256=sha(OUT/(name+'_head.pt')),
                    selected_epoch=epoch,history=history,biases=biases)
    (OUT/(name+'_settings.json')).write_text(json.dumps(settings,indent=2))
    test = cnn_logits(cnn,x,rows['test'],k)
    reference_path = base_dir/(name+'_prediction.npy')
    assert sha(reference_path)==P['base_predictions'][name]
    prediction,summary = {},{}
    for model,z in [('packet',test),('flow',with_statistics(head,test,s,rows['test']))]:
        score = z.cpu().numpy()
        adjusted = score+np.asarray(biases[model]['bias'],dtype='f4')
        for arm,pred in [(model,score.argmax(1)),(model+'_bias',adjusted.argmax(1))]:
            prediction[arm] = pred.astype('u1')
            summary[arm] = metrics(y['test'],pred,k)
            print('TEST',name,arm,summary[arm]['macro_f1'],summary[arm]['accuracy'],flush=True)
    mismatch = int(np.count_nonzero(np.load(reference_path)!=prediction['packet']))
    np.savez_compressed(OUT/(name+'_predictions.npz'),**prediction)
    (OUT/(name+'_test.json')).write_text(json.dumps(dict(scores=summary,base_mismatches=mismatch,
        counts={p:len(r) for p,r in rows.items()},seconds=time.monotonic()-start),indent=2))


def main():
    OUT.mkdir(exist_ok=True)
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision('high')
    assert sha(HERE/'public.pth')==P['checkpoint_sha256']
    env=dict(gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),cuda=torch.version.cuda,
             cesnet=importlib.metadata.version('cesnet-models'))
    (OUT/'environment.json').write_text(json.dumps(env))
    print(env,flush=True)
    data = load_inputs()
    for name in ('google_included20','google_only20','non_google13'):
        run_cohort(name,data)
    path=HERE.parent/'flow_bias_results.zip'
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(OUT.iterdir()):
            z.write(f,f.name)
    print('RESULT_SHA256',sha(path),flush=True)


if __name__=='__main__':
    main()

"""Sequential MPS stages with atomic epoch checkpoints and a hard deadline."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F
from sklearn.metrics import precision_recall_fscore_support,confusion_matrix

from models import digest,parameter_digest,prepare_inputs,make_optimizer,make_scheduler,loss_kd

HERE=Path(__file__).resolve().parent
CLASSES=['youtube','instagram','tiktok','snapchat','spotify','discord']


def utc():return datetime.now(timezone.utc).isoformat()


def write_json(path,value):
    path=Path(path);temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n');temp.replace(path)


def log(event,**values):print(json.dumps(dict(utc=utc(),event=event,**values),ensure_ascii=False,allow_nan=False),flush=True)


def save_state(path,value):
    path=Path(path);temp=path.with_suffix(path.suffix+'.tmp');torch.save(value,temp);temp.replace(path)


def cpu_state(model):return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}


def load_split(path):
    with np.load(path,allow_pickle=False) as source:a={k:source[k].copy() for k in source.files}
    a['x']=prepare_inputs(a.pop('X'));a['labels']=torch.from_numpy(a['y'].astype(np.int64))
    if len(np.unique(a['id']))!=len(a['id']):raise ValueError('Repeated sample ID')
    if not torch.isfinite(a['x']).all():raise ValueError('Nonfinite inputs')
    a['source_sha256']=digest(path)
    return a


@torch.inference_mode()
def predict(model,x,device,batch=256,features=False,deadline=float('inf')):
    model.eval();scores=[];f=[]
    for part in x.split(batch):
        if time.time()>=deadline:raise TimeoutError('Prediction deadline reached')
        result=model(part.to(device),return_features=features)
        if features:z,h=result;f.append(h.float().cpu())
        else:z=result
        scores.append(z.float().cpu())
    z=torch.cat(scores)
    if not torch.isfinite(z).all():raise FloatingPointError('Nonfinite logits')
    return (z,torch.cat(f)) if features else z


def metrics(y,logits):
    pred=logits.argmax(1).numpy();p,r,f,n=precision_recall_fscore_support(y,pred,labels=np.arange(6),zero_division=0)
    return dict(accuracy=float((pred==y).mean()),macro_f1=float(f.mean()),
        cross_entropy=float(F.cross_entropy(logits,torch.as_tensor(y,dtype=torch.long))),
        per_class=[dict(name=name,precision=float(a),recall=float(b),f1=float(c),support=int(d)) for name,a,b,c,d in zip(CLASSES,p,r,f,n)],
        confusion_matrix=confusion_matrix(y,pred,labels=np.arange(6)).tolist())


def train_stage(out,model,tr,val,cfg,device,deadline,targets=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    binding=dict(config=cfg,train_sha256=tr['source_sha256'],validation_sha256=val['source_sha256'],
        initial_parameter_sha256=parameter_digest(model),classes=CLASSES,
        code_sha256={f:digest(HERE/f) for f in ['models.py','train.py']},
        targets_sha256=targets['sha256'] if targets else None)
    if (out/'config.json').exists():
        if json.loads((out/'config.json').read_text())!=binding:raise ValueError('Stage binding changed '+str(out))
    else:write_json(out/'config.json',binding)
    if (out/'metrics.json').exists():
        r=json.loads((out/'metrics.json').read_text())
        for f,h in r['artifacts'].items():
            if digest(out/f)!=h:raise ValueError('Completed artifact changed '+str(out/f))
        log('stage_reused',name=cfg['name']);return r
    if time.time()>=deadline:
        write_json(out/'progress.json',dict(status='deadline',completed_epoch=0));return dict(status='deadline',name=cfg['name'])
    model.to(device);o=make_optimizer(model,cfg['lr'],cfg['weight_decay'],cfg['mode'])
    steps_per_epoch=len(tr['y'])//cfg['batch']
    if steps_per_epoch<1:raise ValueError('No complete batches')
    sched=make_scheduler(o,cfg['epochs'],steps_per_epoch,cfg['warmup_epochs'])
    shuffle=torch.Generator().manual_seed(cfg['seed']);torch.manual_seed(cfg['seed'])
    if device.type=='mps':torch.mps.manual_seed(cfg['seed'])
    history=[];best=None;best_model=None;best_epoch=0;stale=0;steps=0;elapsed=0.;start=1
    last=out/'last.pt'
    if last.exists():
        r=torch.load(last,map_location='cpu',weights_only=True)
        if r['binding']!=binding:raise ValueError('Resume binding mismatch')
        model.load_state_dict(r['model'],strict=True);o.load_state_dict(r['optimizer']);sched.load_state_dict(r['scheduler'])
        shuffle.set_state(r['shuffle_rng']);torch.set_rng_state(r['torch_rng'])
        if device.type=='mps':torch.mps.set_rng_state(r['mps_rng'])
        history=r['history'];best=tuple(r['best']) if r['best'] is not None else None
        best_model=r['best_model']
        if best_model is not None:save_state(out/'best.pt',best_model)
        best_epoch=r['best_epoch'];stale=r['stale'];steps=r['steps'];elapsed=r['seconds'];start=r['epoch']+1
        log('stage_resumed',name=cfg['name'],next_epoch=start)
    log('stage_started',name=cfg['name'],rows=len(tr['y']),parameters=sum(p.numel() for p in model.parameters()),next_epoch=start)
    completed=False
    for epoch in range(start,cfg['epochs']+1):
        if time.time()>=deadline:break
        started=time.monotonic();model.train();total=0.;seen=0
        order=torch.randperm(len(tr['y']),generator=shuffle)[:steps_per_epoch*cfg['batch']]
        for bi,idx in enumerate(order.split(cfg['batch']),1):
            if time.time()>=deadline:
                write_json(out/'progress.json',dict(status='deadline',completed_epoch=epoch-1,partial_epoch=epoch,batch=bi-1))
                log('deadline',name=cfg['name'],completed_epoch=epoch-1);return dict(status='deadline',name=cfg['name'],completed_epoch=epoch-1)
            x=tr['x'][idx].to(device);y=tr['labels'][idx].to(device)
            target=targets['logits'][idx].to(device) if targets else None
            o.zero_grad(set_to_none=True)
            if cfg['feature_weight']:
                z,f=model(x,return_features=True)
                feature_target=targets['features'][idx].to(device)
                fl=1-(F.normalize(model.projector(f),dim=1)*F.normalize(feature_target.detach(),dim=1)).sum(1).mean()
            else:z=model(x);fl=0.
            loss=loss_kd(z,y,target,cfg['alpha'],cfg['tau'])+cfg['feature_weight']*fl
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite training objective')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),float('inf'),error_if_nonfinite=True)
            o.step();sched.step();total+=float(loss.detach())*len(idx);seen+=len(idx);steps+=1
            if bi==1 or bi%25==0:
                write_json(out/'progress.json',dict(status='training',epoch=epoch,completed_epoch=epoch-1,batch=bi,total_batches=steps_per_epoch,updated_utc=utc()))
        z=predict(model,val['x'],device,deadline=deadline);v=metrics(val['y'],z)
        key=(v['accuracy'],v['macro_f1'],-v['cross_entropy']) if cfg['role']=='teacher' else (v['macro_f1'],-v['cross_entropy'])
        # Official teacher selection begins at zero-based num_epochs//2.
        eligible=epoch>cfg['epochs']//2
        if eligible and (best is None or key>best):
            best=key;best_epoch=epoch;stale=0;best_model=cpu_state(model)
        elif eligible:stale+=1
        elapsed+=time.monotonic()-started
        row=dict(epoch=epoch,train_objective=total/seen,validation_macro_f1=v['macro_f1'],validation_accuracy=v['accuracy'],
                 validation_ce=v['cross_entropy'],best_epoch=best_epoch,seconds=elapsed,optimizer_steps=steps)
        history.append(row)
        save_state(last,dict(binding=binding,model=cpu_state(model),optimizer=o.state_dict(),scheduler=sched.state_dict(),
            epoch=epoch,history=history,best=best,best_model=best_model,best_epoch=best_epoch,stale=stale,steps=steps,seconds=elapsed,
            shuffle_rng=shuffle.get_state(),torch_rng=torch.get_rng_state(),mps_rng=torch.mps.get_rng_state() if device.type=='mps' else None))
        if best_model is not None:save_state(out/'best.pt',best_model)
        write_json(out/'history.json',history);write_json(out/'progress.json',dict(status='training',updated_utc=utc(),**row))
        if epoch==1 or epoch%5==0 or epoch==cfg['epochs']:log('epoch',name=cfg['name'],**row)
        if cfg['patience'] and eligible and stale>=cfg['patience']:completed=True;break
        if epoch==cfg['epochs']:completed=True
    # A resumed checkpoint may already contain all requested epochs.
    if history and (history[-1]['epoch']>=cfg['epochs'] or (cfg['patience'] and stale>=cfg['patience'])):completed=True
    if not completed or best is None:
        write_json(out/'progress.json',dict(status='deadline',completed_epoch=history[-1]['epoch'] if history else 0))
        return dict(status='deadline',name=cfg['name'])
    model.load_state_dict(best_model,strict=True);save_state(out/'best.pt',best_model)
    z=predict(model,val['x'],device,deadline=deadline);v=metrics(val['y'],z)
    np.savez_compressed(out/'validation_predictions.npz',logits=z.numpy(),y=val['y'],id=val['id'],date=val['date'])
    training_params=sum(p.numel() for p in model.parameters())
    projector_params=sum(p.numel() for p in model.projector.parameters()) if hasattr(model,'projector') and model.projector is not None else 0
    r=dict(status='complete',name=cfg['name'],config=cfg,binding=binding,validation=v,best_epoch=best_epoch,
           epochs_run=history[-1]['epoch'],training_seconds=elapsed,training_rows=len(tr['y']),validation_rows=len(val['y']),
           parameters=training_params,inference_parameters=training_params-projector_params,
           limitation='Development-selected result, not independent-test performance; MPS is not bitwise deterministic',
           artifacts={f:digest(out/f) for f in ['best.pt','last.pt','validation_predictions.npz']})
    write_json(out/'metrics.json',r);write_json(out/'progress.json',dict(status='complete',updated_utc=utc(),best_epoch=best_epoch))
    log('stage_complete',name=cfg['name'],macro_f1=v['macro_f1'],accuracy=v['accuracy'],seconds=elapsed)
    model.cpu()
    if device.type=='mps':torch.mps.empty_cache()
    return r


def cache_targets(out,model,tr,device,deadline=float('inf')):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);path=out/'targets.npz'
    bind=dict(teacher_sha256=parameter_digest(model),train_sha256=tr['source_sha256'],classes=CLASSES)
    if path.exists():
        meta=json.loads((out/'targets.json').read_text())
        if meta['binding']!=bind or digest(path)!=meta['sha256']:raise ValueError('Teacher target identity changed')
    else:
        z,f=predict(model,tr['x'],device,features=True,deadline=deadline)
        np.savez_compressed(path,logits=z.numpy(),features=f.numpy(),id=tr['id'])
        write_json(out/'targets.json',dict(binding=bind,sha256=digest(path),scope='Training rows only; no validation/test targets'))
    with np.load(path,allow_pickle=False) as a:
        if not np.array_equal(a['id'],tr['id']):raise ValueError('Target row order mismatch')
        return dict(logits=torch.from_numpy(a['logits'].copy()),features=torch.from_numpy(a['features'].copy()),sha256=digest(path))

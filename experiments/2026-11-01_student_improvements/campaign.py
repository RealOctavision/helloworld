"""CUDA-only bounded student intervention campaign; immutable input manifest."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
from pathlib import Path
import json,hashlib,math,time,traceback,zipfile,subprocess,platform
import numpy as np
import torch
from torch.nn import functional as F
from student_variants import make_model,VARIANTS
HERE=Path(__file__).resolve().parent;OUT=HERE/'results'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n');t.replace(p)
def state_digest(m):
    h=hashlib.sha256()
    for n,t in sorted(m.state_dict().items()):h.update(n.encode());h.update(str((t.dtype,tuple(t.shape))).encode());h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def score(y,logits,C):
    p=logits.argmax(1).numpy();cm=np.bincount(y*C+p,minlength=C*C).reshape(C,C)
    den=cm.sum(0)+cm.sum(1);f=np.divide(2*np.diag(cm),den,out=np.zeros(C),where=den>0)
    return dict(n=len(y),macro_f1=float(f.mean()),accuracy=float(np.mean(y==p)),gt_cross_entropy=float(F.cross_entropy(logits,torch.tensor(y,dtype=torch.long))),confusion=cm.tolist())
def key(m,e):return m['macro_f1'],-m['gt_cross_entropy'],-e
def stats_for(d,variant,mean,std):
    return d['ppi_stats'] if variant=='ppi_stats'else (d['full_stats']-mean)/std if variant=='full_stats'else np.zeros((len(d['y']),1),dtype='float32')
@torch.inference_mode()
def predict(m,x,s):
    m.eval();return torch.cat([m(x[i:i+512],s[i:i+512]).cpu()for i in range(0,len(x),512)])
def savecp(p,m,meta,epoch):
    t=p.with_suffix('.tmp');torch.save(dict(model={k:v.detach().cpu()for k,v in m.state_dict().items()},meta=meta,epoch=epoch),t);t.replace(p)
def archive(co):
    arc=HERE/'archives';arc.mkdir(exist_ok=True)
    paths=sorted(p for p in (OUT/co).rglob('*')if p.is_file()and p.suffix!='.tmp')
    hashes={str(p.relative_to(OUT)):digest(p)for p in paths}
    path=arc/f'{co}.zip';tmp=path.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED)as z:
        for p in paths:z.write(p,str(p.relative_to(OUT)))
        z.writestr('file_hashes.json',json.dumps(hashes,sort_keys=True))
    tmp.replace(path);dump(path.with_suffix('.zip.json'),dict(bytes=path.stat().st_size,sha256=digest(path),files=len(paths)))
def fit(co,seed,variant,kd,protocol,deadline):
    tr=dict(np.load(HERE/'inputs'/f'{co}_s{seed}.npz'));va=dict(np.load(HERE/'inputs'/f'{co}_validation.npz'))
    C=len(protocol['cohorts'][co]['classes']);epochs=150 if variant=='long150'else 50
    name=f'{variant}{"_KD"if kd else ""}_s{seed}';out=OUT/co/name;out.mkdir(parents=True,exist_ok=False)
    mean=tr['full_stats'].mean(0);std=tr['full_stats'].std(0);std[std<1e-8]=1
    sx=stats_for(tr,variant,mean,std);sv=stats_for(va,variant,mean,std)
    m=make_model(C,variant,seed).cuda();initial=state_digest(m)
    if variant in ['baseline','long150','rf19']:
        expected=next(r['initial_state_sha256']for r in protocol['preflight_checks']if(r['cohort'],r['seed'])==(co,seed));assert initial==expected
    meta=dict(cohort=co,seed=seed,variant=variant,kd=kd,classes=protocol['cohorts'][co]['classes'],epochs=epochs,initial_state_sha256=initial,
       parameters=sum(p.numel()for p in m.parameters()),protocol_sha256=digest(HERE/'protocol.json'),input_sha256=digest(HERE/'inputs'/f'{co}_s{seed}.npz'),
       full_mean=mean.tolist(),full_std=std.tolist(),device=torch.cuda.get_device_name(),precision='FP32',alpha=.5 if kd else 0,T=1)
    opt=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.0001);steps=math.ceil(len(tr['y'])/128);total=steps*epochs;warm=steps*5
    def factor(t):return (t+1)/warm if t<warm else .5*(1+math.cos(math.pi*min(t-warm,total-warm)/(total-warm)))
    sched=torch.optim.lr_scheduler.LambdaLR(opt,factor)
    x=torch.tensor(tr['X'],dtype=torch.float32,device='cuda');y=torch.tensor(tr['y'],dtype=torch.long,device='cuda');s=torch.tensor(sx,device='cuda')
    vx=torch.tensor(va['X'],dtype=torch.float32,device='cuda');vs=torch.tensor(sv,device='cuda');tl=torch.tensor(tr['teacher_logits'],device='cuda')if kd else None
    torch.manual_seed(seed+30000);history=[];best=None;start=time.perf_counter()
    for epoch in range(epochs):
        if time.time()>deadline:raise TimeoutError('GPU training wall-clock limit reached')
        perm=torch.randperm(len(y),generator=torch.Generator().manual_seed(seed*100000+epoch)).cuda();m.train();losses=[]
        for ii in perm.split(128):
            opt.zero_grad(set_to_none=True);logits=m(x[ii],s[ii]);loss=F.cross_entropy(logits,y[ii])
            if kd:loss=.5*loss+.5*F.kl_div(F.log_softmax(logits,1),F.softmax(tl[ii],1),reduction='batchmean')
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
            loss.backward()
            if not torch.stack([torch.isfinite(p.grad).all()for p in m.parameters()if p.grad is not None]).all():raise FloatingPointError('Nonfinite gradient')
            opt.step();sched.step();losses.append(float(loss.detach()))
        vl=predict(m,vx,vs);sc=score(va['y'],vl,C);history.append(dict(epoch=epoch+1,train_loss=float(np.mean(losses)),validation=sc,updates=(epoch+1)*steps))
        if best is None or key(sc,epoch+1)>best:best=key(sc,epoch+1);savecp(out/'best.pt',m,meta,epoch+1)
        savecp(out/'last.pt',m,meta,epoch+1);dump(out/'history.json',history)
        dump(OUT/'status.json',dict(state='running',cohort=co,run=name,epoch=epoch+1,epochs=epochs,completed_fits=len(list(OUT.glob('*/*/metrics.json'))),elapsed_fit_seconds=time.perf_counter()-start))
    lasttrain=score(tr['y'],predict(m,x,s),C)
    cp=torch.load(out/'best.pt',map_location='cpu',weights_only=True);m.load_state_dict(cp['model']);vl=predict(m,vx,vs);trainlogits=predict(m,x,s)
    np.savez_compressed(out/'validation_predictions.npz',id=va['id'],y=va['y'],logits=vl.numpy())
    np.savez_compressed(out/'training_predictions.npz',id=tr['id'],y=tr['y'],logits=trainlogits.numpy())
    result=dict(**meta,selected_epoch=cp['epoch'],validation=score(va['y'],vl,C),training=score(tr['y'],trainlogits,C),last_training=lasttrain,elapsed_seconds=time.perf_counter()-start,best_sha256=digest(out/'best.pt'),last_sha256=digest(out/'last.pt'))
    dump(out/'metrics.json',result);print(json.dumps(dict(completed=name,cohort=co,validation_f1=result['validation']['macro_f1'],train_accuracy=result['training']['accuracy'],seconds=result['elapsed_seconds'])),flush=True)
    return result
def main():
    assert torch.cuda.is_available(),'CUDA unavailable; CPU training is forbidden'
    assert not OUT.exists(),'Refuse duplicate campaign/output overwrite'
    for rel,h in json.loads((HERE/'input_hashes.json').read_text()).items():assert digest(HERE/rel)==h,rel
    OUT.mkdir();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    protocol=json.loads((HERE/'protocol.json').read_text());start=time.time();deadline=start+protocol['maximum_gpu_training_seconds']
    dump(OUT/'environment.json',dict(torch=str(torch.__version__),numpy=str(np.__version__),python=platform.python_version(),cuda=torch.version.cuda,device=torch.cuda.get_device_name(),started_utc=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat()))
    for cmd,name in [(['nvidia-smi'],'nvidia-smi.txt'),([__import__('sys').executable,'-m','pip','freeze'],'pip-freeze.txt')]:
        (OUT/name).write_text(subprocess.check_output(cmd,text=True))
    try:
        for co in protocol['cohorts']:
            results=[]
            for variant in VARIANTS:
                for seed in protocol['seeds']:results.append(fit(co,seed,variant,False,protocol,deadline))
                archive(co)
            candidates=['size_embedding','rf19','position_pool','ppi_stats','pair_relations','phase_direction','long_gap']
            ranks={v:float(np.mean([r['validation']['macro_f1']for r in results if r['variant']==v]))for v in candidates}
            chosen=max(candidates,key=lambda v:(ranks[v],-candidates.index(v)))
            dump(OUT/co/'kd_selection.json',dict(validation_means=ranks,selected=chosen,rule=protocol['kd_followup']['rule']))
            for seed in protocol['seeds']:fit(co,seed,chosen,True,protocol,deadline)
            archive(co)
        state='completed';reason=None
    except Exception as e:
        state='budget_stopped'if isinstance(e,TimeoutError)else'failed';reason=traceback.format_exc();print(reason,flush=True)
        for co in protocol['cohorts']:
            if (OUT/co).exists():archive(co)
    dump(OUT/'status.json',dict(state=state,reason=reason,completed_fits=len(list(OUT.glob('*/*/metrics.json'))),expected_fits=protocol['planned_fits'],elapsed_seconds=time.time()-start))
    arc=HERE/'archives'
    with zipfile.ZipFile(arc/'operations.zip','w',zipfile.ZIP_DEFLATED)as z:
        for p in OUT.iterdir():
            if p.is_file():z.write(p,p.name)
        for p in [HERE/'campaign.log',HERE/'protocol.json',HERE/'input_hashes.json',HERE/'student_variants.py',HERE/'campaign.py']:
            if p.exists():z.write(p,p.name)
    p=arc/'operations.zip';dump(p.with_suffix('.zip.json'),dict(bytes=p.stat().st_size,sha256=digest(p)))
    print('TERMINAL',json.dumps(json.loads((OUT/'status.json').read_text())),flush=True)
if __name__=='__main__':main()

"""Matched source replay + soft distillation, followed by plain held-forward CNN evaluation."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
from pathlib import Path
import argparse,hashlib,json,math,time,platform,importlib.metadata
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from model import Classifier,state_digest,metrics
H=Path(__file__).resolve().parent
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,x):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');t.replace(p)
def arraysha(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def configure():
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    assert torch.cuda.is_available() and importlib.metadata.version('cesnet-models')=='0.4.1'
    return dict(python=platform.python_version(),torch=str(torch.__version__),cuda=torch.version.cuda,numpy=np.__version__,gpu=torch.cuda.get_device_name(),cesnet_models=importlib.metadata.version('cesnet-models'))
@torch.inference_mode()
def predict(m,x):
    m.eval();z=torch.cat([m(b).cpu() for b in x.split(512)])
    assert torch.isfinite(z).all();return z
def order(n,ns,seed,epoch):
    rng=np.random.default_rng(seed*1000+epoch)
    target=rng.permutation(n).astype(np.int64)
    source=np.concatenate([rng.permutation(ns) for _ in range(math.ceil(n/ns))])[:n].astype(np.int64)
    return target,source
def lr_factor(update,p):
    warm=p['warmup_updates'];total=p['total_updates']
    return (update+1)/warm if update<warm else .5*(1+math.cos(math.pi*(update-warm)/(total-warm-1)))
def make_model(seed,checkpoint):
    m=Classifier(H/'bundle/public_checkpoint.pth',seed,'with_ipt').cuda()
    m.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True)['model'],strict=True);return m
def train(p):
    assert not (H/'tests').exists(), 'May must remain absent until all training is frozen'
    B=H/'bundle';manifest=json.loads((H/'bundle_manifest.json').read_text())
    for name,value in manifest['files'].items():assert sha(B/name)==value,name
    O=H/'training';O.mkdir(exist_ok=False);dump(O/'environment.json',configure())
    april=np.load(B/'april_inputs.npz');assert 'y' not in april.files and len(april['id'])==379194
    ax=torch.tensor(april['X'],dtype=torch.float32,device='cuda');val=dict(np.load(B/'validation.npz'))
    vx=torch.tensor(val['X'],dtype=torch.float32,device='cuda');assert np.bincount(val['y'],minlength=20).tolist()==[200]*20
    deadline=time.monotonic()+p['training_limit_seconds'];records=[]
    for seed in p['seeds']:
        source=dict(np.load(B/f'train_s{seed}.npz'));assert np.bincount(source['y'],minlength=20).tolist()==[1000]*20
        assert not np.intersect1d(source['id'],april['id']).size and not np.intersect1d(val['id'],april['id']).size
        sx=torch.tensor(source['X'],dtype=torch.float32,device='cuda');sy=torch.tensor(source['y'],dtype=torch.long,device='cuda')
        targets=np.load(B/f'targets_s{seed}.npz');assert np.array_equal(targets['id'],april['id']) and 'y' not in targets.files
        T=manifest['targets'][str(seed)]['temperature'];initial_hash=None
        for arm in p['arms']:
            folder=O/f'{arm}_s{seed}';folder.mkdir();m=make_model(seed,B/f'initial_s{seed}.pt')
            before=state_digest(m);initial_hash=before if initial_hash is None else initial_hash;assert before==initial_hash
            bn={k:b.detach().cpu().clone() for k,b in m.named_buffers() if 'running_' in k or 'num_batches_tracked' in k}
            q=torch.tensor(targets[arm],dtype=torch.float32,device='cuda')
            assert torch.isfinite(q).all() and (q>=0).all() and torch.allclose(q.sum(1),torch.ones(len(q),device='cuda'),atol=1e-6,rtol=0)
            initial_validation=metrics(val['y'],predict(m,vx))
            torch.manual_seed(seed+70000);torch.cuda.manual_seed_all(seed+70000)
            optimizer=torch.optim.AdamW(m.parameters(),lr=p['learning_rate'],weight_decay=p['weight_decay'])
            updates=0;history=[];orderhash=hashlib.sha256();start=time.perf_counter();april_seen=0;source_seen=0
            for epoch in range(p['april_passes']):
                ti,si=order(len(ax),len(sx),seed,epoch);orderhash.update(ti.tobytes());orderhash.update(si.tobytes())
                tg=torch.as_tensor(ti,device='cuda');sg=torch.as_tensor(si,device='cuda');m.train();ce_sum=torch.zeros((),device='cuda');kl_sum=torch.zeros((),device='cuda')
                for offset in range(0,len(ax),64):
                    if time.monotonic()>deadline:raise TimeoutError('Fixed training time budget exhausted; partial outputs preserved')
                    tb=tg[offset:offset+64];sb=sg[offset:offset+64];n=len(tb)
                    lr=p['learning_rate']*lr_factor(updates,p)
                    for group in optimizer.param_groups:group['lr']=lr
                    optimizer.zero_grad(set_to_none=True);z=m(torch.cat([sx[sb],ax[tb]],0))
                    ce=F.cross_entropy(z[:n],sy[sb]);kl=F.kl_div(F.log_softmax(z[n:]/T,dim=1),q[tb],reduction='batchmean')*(T*T)
                    loss=ce+kl;assert torch.isfinite(loss);loss.backward()
                    nn.utils.clip_grad_norm_(m.parameters(),float('inf'),error_if_nonfinite=True)
                    optimizer.step();ce_sum+=ce.detach()*n;kl_sum+=kl.detach()*n
                    updates+=1;april_seen+=n;source_seen+=n
                    if updates%1000==0:
                        status=dict(seed=seed,arm=arm,updates=updates,total_updates=p['total_updates'],seconds=time.perf_counter()-start)
                        dump(O/'status.json',status);print(json.dumps(status),flush=True)
                vm=metrics(val['y'],predict(m,vx));row=dict(pass_number=epoch+1,updates=updates,source_ce=float(ce_sum)/len(ax),target_kl_T2=float(kl_sum)/len(ax),validation_f1=vm['macro_f1'],validation_ce=vm['ce'],seconds=time.perf_counter()-start)
                history.append(row);dump(folder/'history.json',history)
                torch.save(dict(model={k:t.detach().cpu() for k,t in m.state_dict().items()},updates=updates,seed=seed,arm=arm),folder/'last.pt')
                print('PASS_COMPLETE',json.dumps(dict(seed=seed,arm=arm,**row)),flush=True)
            assert updates==p['total_updates'] and april_seen==source_seen==2*len(ax)
            assert all(torch.equal(bn[k],b.detach().cpu()) for k,b in m.named_buffers() if k in bn)
            (folder/'last.pt').replace(folder/'final.pt')
            rec=dict(seed=seed,arm=arm,initial_state_sha256=before,final_sha256=sha(folder/'final.pt'),batch_order_sha256=orderhash.hexdigest(),
                temperature=T,source_rows=len(sx),april_rows=len(ax),source_examples_seen=source_seen,april_examples_seen=april_seen,updates=updates,
                initial_validation=initial_validation,final_validation=vm,bn_running_statistics_unchanged=True,seconds=time.perf_counter()-start)
            dump(folder/'metrics.json',rec);records.append(rec);dump(O/'results.json',dict(status='running',results=records))
            del m,optimizer,q;torch.cuda.empty_cache()
        pair=[r for r in records if r['seed']==seed]
        for k in ['initial_state_sha256','batch_order_sha256','updates','source_examples_seen','april_examples_seen']:assert pair[0][k]==pair[1][k],k
    for name,value in manifest['files'].items():assert sha(B/name)==value,name
    dump(O/'results.json',dict(status='complete',protocol_sha256=sha(H/'protocol.json'),results=records))
    dump(O/'selection.json',dict(status='fixed_final_updates_before_may_upload',protocol_sha256=sha(H/'protocol.json'),
        models={f"{r['arm']}_s{r['seed']}":dict(sha256=r['final_sha256'],updates=r['updates']) for r in records}))
    dump(O/'status.json',dict(status='complete',fits=4));print('TRAINING_COMPLETE',flush=True)
def evaluate(p):
    selection=json.loads((H/'training/selection.json').read_text());assert selection['status']=='fixed_final_updates_before_may_upload'
    assert selection['protocol_sha256']==sha(H/'protocol.json')
    assert json.loads((H/'training/results.json').read_text())['status']=='complete'
    for name,r in selection['models'].items():assert sha(H/'training'/name/'final.pt')==r['sha256']
    testmanifest=json.loads((H/'tests/manifest.json').read_text())
    assert sha(H/'tests/may.npz')==testmanifest['sha256']
    O=H/'evaluation';O.mkdir(exist_ok=False);dump(O/'environment.json',configure())
    test=dict(np.load(H/'tests/may.npz'));x=torch.tensor(test['X'],dtype=torch.float32,device='cuda');records=[]
    for seed in p['seeds']:
        for arm in ['baseline',*p['arms']]:
            cp=H/f'bundle/initial_s{seed}.pt' if arm=='baseline' else H/f'training/{arm}_s{seed}/final.pt'
            m=make_model(seed,cp);before=state_digest(m);logits=predict(m,x).numpy();pred=logits.argmax(1).astype(np.int16)
            np.savez_compressed(O/f'{arm}_s{seed}_predictions.npz',id=test['id'],pred=pred,logits=logits)
            scores={'full':metrics(test['y'],logits)}
            for mask in ['common_size_dir_unseen','april_exact_unseen']:
                ix=test[mask];scores[mask]=metrics(test['y'][ix],logits[ix])
            assert state_digest(m)==before
            row=dict(seed=seed,arm=arm,checkpoint_sha256=sha(cp),scores=scores);records.append(row)
            dump(O/'results.json',dict(status='running',results=records));print('EVAL',seed,arm,scores['full']['macro_f1'],flush=True)
            del m;torch.cuda.empty_cache()
    dump(O/'results.json',dict(status='complete',protocol_sha256=sha(H/'protocol.json'),selection_sha256=sha(H/'training/selection.json'),results=records))
    print('EVALUATION_COMPLETE',flush=True)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['train','eval']);args=ap.parse_args();p=json.loads((H/'protocol.json').read_text())
    for name in ['run.py','model.py']:assert sha(H/name)==p['code_hashes'][name],name
    train(p) if args.phase=='train' else evaluate(p)
if __name__=='__main__':main()

"""Official TabM adapted to first30 packet metadata, no external pretraining."""
import argparse,shutil
import tabm
import rtdl_num_embeddings as rtdl
from core import *

def numeric(x,arm):
    size=x[:,2].astype('f4')/1500
    return np.concatenate([size,np.log1p(x[:,0].astype('f4'))/10],axis=1) if arm=='with_ipt' else size

class PacketTabM(nn.Module):
    def __init__(self,arm,bins,keep,k=16,width=256):
        super().__init__();self.arm=arm;self.k=k;self.register_buffer('keep',torch.as_tensor(keep,dtype=torch.long))
        emb=rtdl.PiecewiseLinearEmbeddings(bins,d_embedding=8,activation=True,version='B')
        self.model=tabm.TabM.make(n_num_features=len(keep),cat_cardinalities=[3]*30,d_out=C,
            num_embeddings=emb,k=k,d_block=width,n_blocks=3,dropout=.1)
    def forward(self,x,individual=False):
        num=x[:,2]/1500
        if self.arm=='with_ipt':num=torch.cat([num,torch.log1p(x[:,0])/10],dim=1)
        z=self.model(num[:,self.keep],(x[:,1]+1).long())
        if individual:return z
        # Official classification aggregation: average probabilities, not logits.
        return torch.logsumexp(z.log_softmax(-1),dim=1)-math.log(self.k)

def main():
    p=argparse.ArgumentParser();p.add_argument('--name',required=True);p.add_argument('--arm',required=True)
    p.add_argument('--source',default='medium');p.add_argument('--cap',type=int,default=10000)
    p.add_argument('--seed',type=int,default=815);p.add_argument('--steps',type=int,default=18000)
    p.add_argument('--batch',type=int,default=256);p.add_argument('--k',type=int,default=16)
    p.add_argument('--width',type=int,default=256);p.add_argument('--eval-every',type=int,default=6000)
    p.add_argument('--device',default='mps');a=p.parse_args();setup(3);t=time.monotonic()
    out=HERE/'runs'/a.name;out.mkdir(parents=True,exist_ok=True);assert not (out/'protocol.json').exists()
    (out/'source').mkdir(exist_ok=True)
    for f in ['core.py','train_tabm.py']:shutil.copy2(HERE/f,out/'source'/f)
    d=load_arrays();td=DATA if a.source=='xs' else HERE/'medium';manifest=json.loads((td/'manifest.json').read_text())
    ix=np.load(td/f'train_cap{a.cap}.npy');tx=np.load(td/'X.npy',mmap_mode='r');ty=np.load(td/'y.npy',mmap_mode='r')
    assert (np.load(td/'split.npy',mmap_mode='r')[ix]==0).all()
    x=np.array(tx[ix],dtype='f4');y=np.array(ty[ix],dtype='i8');class_rows=[np.flatnonzero(y==c) for c in range(C)]
    rng=np.random.default_rng(a.seed);torch.manual_seed(a.seed)
    # Unsupervised bins are fitted on a fixed subset of TRAIN only.
    binix=np.random.default_rng(815).choice(len(x),min(100000,len(x)),replace=False)
    num=numeric(x[binix],a.arm);keep=np.flatnonzero(np.ptp(num,axis=0)>0)
    bins=rtdl.compute_bins(torch.from_numpy(num[:,keep]),n_bins=16)
    m=PacketTabM(a.arm,bins,keep,a.k,a.width).to(a.device)
    prior=np.array(manifest['counts']['train']['support'] if a.source=='xs' else manifest['train_support'],dtype='f8');prior/=prior.sum()
    sample=np.full(C,1/C);calix=np.load(DATA/'calibration_probe.npy');valix=np.load(DATA/'selection_probe.npy')
    caly=np.array(d['y'][calix]);valy=np.array(d['y'][valix]);opt=torch.optim.AdamW(m.parameters(),lr=8e-4,weight_decay=1e-4)
    config=dict(**vars(a),bins=[b.tolist() for b in bins],keep=keep.tolist())
    dump(out/'protocol.json',dict(**config,architecture='official TabM with piecewise-linear numerical embeddings and direction one-hots',
        train_rows=len(x),train_indices_sha256=sha(td/f'train_cap{a.cap}.npy'),parameters=sum(v.numel() for v in m.parameters()),
        train_manifest_sha256=sha(td/'manifest.json'),sample_prior=sample.tolist(),public_pretraining=False,
        optimizer=dict(lr=8e-4,weight_decay=1e-4,batch=a.batch,schedule='warmup500 cosine'),
        versions=dict(torch=torch.__version__,tabm=tabm.__version__),test_accessed=False))
    history=[];best=-1.;orderhash=hashlib.sha256();print('TABM_START',a.name,len(x),flush=True)
    for step in range(1,a.steps+1):
        m.train();classes=rng.integers(C,size=a.batch);u=rng.random(a.batch)
        rows=np.array([class_rows[c][min(int(v*len(class_rows[c])),len(class_rows[c])-1)] for c,v in zip(classes,u)])
        orderhash.update(ix[rows].tobytes());xx=torch.as_tensor(x[rows],device=a.device);yy=torch.as_tensor(y[rows],device=a.device)
        lr=8e-4*min(step/500,1)*(.01+.99*(1+math.cos(math.pi*step/a.steps))/2)
        for g in opt.param_groups:g['lr']=lr
        opt.zero_grad(set_to_none=True);z=m(xx,individual=True)
        loss=F.cross_entropy(z.flatten(0,1),yy[:,None].expand(-1,a.k).reshape(-1));loss.backward();nn.utils.clip_grad_norm_(m.parameters(),5);opt.step()
        if step%500==0:
            lv=float(loss.detach().cpu());assert math.isfinite(lv);print('TABM_TRAIN',step,lv,round(time.monotonic()-t,1),flush=True)
        if step%a.eval_every==0 or step==a.steps:
            cal=infer(m,d['X'],calix,a.device,batch=512);val=infer(m,d['X'],valix,a.device,batch=512)
            cor=calibration(cal,caly,prior,sample);raw=metric(valy,val.argmax(1));corrected=metric(valy,(val+np.array(cor['bias'])).argmax(1))
            r=dict(step=step,raw=raw,corrected=corrected,calibration=cor,elapsed=time.monotonic()-t);history.append(r);dump(out/'history.json',history)
            state={k:v.detach().cpu() for k,v in m.state_dict().items()}
            torch.save(dict(state=state,config=config,step=step,correction=cor),out/'last.pt')
            if corrected['macro_f1']>best:
                best=corrected['macro_f1'];torch.save(dict(state=state,config=config,step=step,correction=cor),out/'best.pt')
                np.save(out/'calibration_logits.npy',cal);np.save(out/'selection_logits.npy',val);dump(out/'best_metrics.json',r)
            print('TABM_VALID',step,raw['macro_f1'],corrected['macro_f1'],round(time.monotonic()-t,1),flush=True)
    dump(out/'complete.json',dict(best_selection_macro_f1=best,completed_steps=a.steps,batch_order_sha256=orderhash.hexdigest(),elapsed_seconds=time.monotonic()-t,test_accessed=False))

if __name__=='__main__':main()

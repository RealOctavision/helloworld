"""Restore boundary margins in a sub-megabyte student without changing any packed weight code."""
from student_tune import start,logits
from slim import D,AppClassifier,package_for
from sequence import source
from shared import P,read,measure,dump,setup,threadpool_limits
from io import BytesIO
from torch.nn import functional as F
import numpy as np
import torch,math,json,zipfile,sys
def fit(mode,device,packing):
    parent='distilled_tuned_boundary';src=D/(parent+'_precision')/(parent+'_bits_rival290.quicmodel')
    if packing!='tensor':
        state=json.loads((D/(parent+'_group_rival')/'results.json').read_text());src=D/(state['final']+'.quicmodel')
    tag=parent+'_bits_'+packing+'_scale_'+mode;dest=D/(tag+'.quicmodel')
    if (D/(tag+'.done.json')).is_file():return
    original=AppClassifier(src);meta=original.meta;quant=meta['quantized']
    m=start('distilled');m.load_state_dict(original.net.state_dict());m=m.to(device).eval()
    srcnet=start('distilled');srcnet.load_state_dict(AppClassifier(package_for(parent)).net.state_dict());srcnet=srcnet.to(device).eval()
    ref={};sc={};aff={};master={};ranges={};deltas={}
    with zipfile.ZipFile(src) as f:
        with np.load(BytesIO(f.read('weights.npz')),allow_pickle=False) as st:
            deltas={k:torch.from_numpy(st[k+'__scale'].copy()).to(device) for k in quant}
    warm_state=srcnet.state_dict()
    for k,v in m.named_parameters():
        if k in quant:
            ref[k]=v.detach().clone();sc[k]=torch.nn.Parameter(torch.zeros([len(v)]+[1]*(v.ndim-1),device=device))
            if packing=='groups_codes':
                layout=meta['precision_layout'][k];br=np.repeat(layout,meta['precision_group_rows'])[:len(v)]
                kk=torch.tensor((2**(br-1)-1).astype('f4'),device=device).reshape([-1]+[1]*(v.ndim-1));ranges[k]=kk
                master[k]=torch.nn.Parameter((warm_state[k]/(deltas[k]*kk)).clamp(-1.,1.).detach())
        elif v.is_floating_point() and v.ndim<=1:aff[k]=v
        else:v.requires_grad_(False)
    assert ref
    params=dict(m.named_parameters());opt=torch.optim.Adam([{'params':list(sc.values()),'lr':.0014},{'params':list(aff.values()),'lr':.00013}])
    if master:opt.add_param_group({'params':list(master.values()),'lr':.00115})
    rng=np.random.default_rng(19077);torch.manual_seed(9217);train=P/'cache/trainplus';ix,x,s,_=source('trainplus');truth=read(train,'y')
    other=P/'cache/spare';xx,ss,yy=[read(other,k) for k in ('X','s','y')]
    vi,vx,vs,_=source('valid');vy=read(P/'cache/valid','y');pilot=np.sort(rng.choice(len(vi),22000,False))
    saved=[];best=-1.
    with zipfile.ZipFile(src) as f:
        graph=f.read('graph.pt')
        with np.load(BytesIO(f.read('weights.npz')),allow_pickle=False) as archive:base_weights=dict(archive)
    def apply_scale():
        with torch.no_grad():
            for k,sv in sc.items():
                if k in master:ref[k]=((master[k].clamp(-1.,1.)*ranges[k]).round()*deltas[k]).detach()
                params[k].copy_(ref[k]*sv.clamp(-.5,.5).exp())
    def publish():
        arrays=dict(base_weights);state=m.state_dict()
        for k,sv in sc.items():arrays[k+'__scale']=base_weights[k+'__scale']*sv.detach().cpu().clamp(-.5,.5).exp().numpy()
        if master:
            from precision import pack
            for k,t in master.items():
                bound=ranges[k];codes=((t.detach().clamp(-1.,1.)*bound).round()+bound).cpu().numpy().astype('u1')
                step=meta['precision_group_rows'];bits=meta['precision_layout'][k]
                arrays[k]=np.concatenate([pack(codes[j*step:(j+1)*step].reshape(-1),b) for j,b in enumerate(bits)])
        for k in aff:arrays[k]=state[k].detach().cpu().numpy()
        buf=BytesIO();np.savez(buf,**arrays)
        with zipfile.ZipFile(dest.with_suffix('.candidate'),'w',zipfile.ZIP_DEFLATED,compresslevel=8) as f:
            f.writestr('model.json',json.dumps(meta));f.writestr('graph.pt',graph,compress_type=zipfile.ZIP_LZMA);f.writestr('weights.npz',buf.getvalue())
        tmp=dest.with_suffix('.candidate')
        if tmp.stat().st_size>=850000:return False
        tmp.replace(dest);return True
    steps=800
    for step in range(1,steps+1):
        if step%4:
            ids=rng.integers(len(truth),size=256);a=x[ix[ids]];b=s[ix[ids]];y=truth[ids]
        else:
            ids=rng.integers(len(yy),size=256);a=xx[ids];b=ss[ids];y=yy[ids]
        a,b,t=[torch.from_numpy(v).to(device) for v in (a.astype('f4'),b.astype('f4'),y.astype('i8'))]
        apply_scale();m.zero_grad(set_to_none=True);opt.zero_grad(set_to_none=True);z=m(a,b)
        with torch.no_grad():teacher=srcnet(a,b)
        if mode=='hard':loss=F.cross_entropy(z,t)
        else:
            p=(teacher/2).softmax(1);vl,ii=teacher.topk(4,1);sp=z.gather(1,ii);unc=.25+.75*torch.exp(-(vl[:,0]-vl[:,1])/3)
            primary=(p*((teacher/2).log_softmax(1)-(z/2).log_softmax(1))).sum(1)
            boundary=((sp-sp[:,:1]).clamp(-8,0)-(vl-vl[:,:1]).clamp(-8,0)).square().mean(1)
            loss=1.7*primary.mean()+.18*(unc*boundary).mean()+.35*F.cross_entropy(z,t)
        loss.backward()
        for k,sv in sc.items():
            p=params[k]
            if p.grad is not None:
                sv.grad=(p.grad*p.detach()).flatten(1).sum(1).reshape_as(sv)
                if k in master:master[k].grad=p.grad*(deltas[k]*ranges[k]*sv.detach().clamp(-.5,.5).exp())
        for group,lr in zip(opt.param_groups,(.0014,.00013,.00115)):
            group['lr']=lr*(.2+.8*(1+math.cos(step*math.pi/steps))*.5)
        torch.nn.utils.clip_grad_norm_(list(sc.values())+list(aff.values())+list(master.values()),4);opt.step()
        if step in (90,250,475,800):
            apply_scale();p=logits(m,vx,vs,vi[pilot],device).argmax(1);v=measure(vy[pilot],p);saved.append([step,v['accuracy'],v['macro_f1']])
            if v['accuracy']>best and publish():best=v['accuracy']
            print('stored-code calibration',mode,saved[-1],flush=True)
    net=AppClassifier(dest);pr=np.concatenate([net.predict(vx[rr],vs[rr]) for rr in np.array_split(vi,80)]);v=measure(vy,pr)
    assert dest.stat().st_size<850000
    dump(D/(tag+'.done.json'),dict(bytes=dest.stat().st_size,full_dev_accuracy=v['accuracy'],full_dev_macro_f1=v['macro_f1'],prior_bytes=src.stat().st_size,mode=mode,trial=saved,train_steps=steps))
    print('fixed codebook student',tag,dest.stat().st_size,v['accuracy'],flush=True)
if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):
        for mode in sys.argv[2:]:
            packing,_,objective=mode.partition('/')
            fit(objective or mode,sys.argv[1],packing if objective else 'tensor')

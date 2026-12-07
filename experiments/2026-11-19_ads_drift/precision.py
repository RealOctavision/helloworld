"""Allocate stored bits by the measured sensitivity of competing service margins."""
from shared import *
from slim import package_for,D,AppClassifier
from sequence import source
from packed_runtime import unpack
from io import BytesIO
import zipfile,math
from torch.nn import functional as F
BITS=(2,3,4,5,6,8)

def sensitivity(parent,names,objective='rival'):
    dest=D/(parent+'_precision_sensitivity'+('' if objective=='rival' else '_'+objective)+'.npz')
    if dest.is_file():
        with np.load(dest) as z:return dict(z)
    r=P/'cache/spare';xs,stats,y=[read(r,k) for k in ('X','s','y')];net=AppClassifier(package_for(parent)).net
    params=dict(net.named_parameters());hit=[k for k in names if k in params]
    for k in hit:params[k].requires_grad_(True)
    sums={k:np.zeros(tuple(params[k].shape),'f4') for k in hit};rng=np.random.default_rng(96852)
    for group in range(24):
        ix=rng.choice(len(y),96,False);lab=torch.from_numpy(y[ix].astype('i8'));xx=torch.from_numpy(xs[ix].astype('f4'));ss=torch.from_numpy(stats[ix].astype('f4'))
        pred=net(xx,ss);other=pred.detach().clone();other.scatter_(1,lab[:,None],-1.e9)
        true=pred.gather(1,lab[:,None]);rival=pred.gather(1,other.argmax(1,keepdim=True));margin=(true-rival).squeeze(1)
        weight=(.12+torch.sigmoid(2.5-margin.detach().abs())).sqrt();sign=torch.from_numpy(rng.choice([-1.,1.],len(ix)).astype('f4'))
        value=weight*margin
        if objective=='crossentropy':value=F.cross_entropy(pred,lab,reduction='none')
        elif objective=='random':
            other=(lab+torch.from_numpy(np.random.default_rng(8921+group).integers(1,53,len(ix))))%53
            value=weight*(true.squeeze(1)-pred.gather(1,other[:,None]).squeeze(1))
        grad=torch.autograd.grad((sign*value).sum(),[params[k] for k in hit],allow_unused=True)
        for k,g in zip(hit,grad):
            if g is not None:sums[k]+=g.detach().numpy()**2
    assert sum(v.sum() for v in sums.values())>0
    np.savez_compressed(dest,**sums);return sums
def quantize(x,bits,weight):
    k=(1<<(bits-1))-1;w=x.reshape(len(x),-1);g=weight.reshape(w.shape);maxv=np.maximum(1.e-12,abs(w).max(1,keepdims=True))
    best=np.full((len(x),1),np.inf);sc=maxv/k
    for clip in (1.,.91,.80,.68,.56):
        scale=maxv*(clip/k);idx=np.clip(np.rint(w/scale),-k,k);cost=((idx*scale-w)**2*g).sum(1,keepdims=True)
        use=cost<best;best=np.minimum(best,cost);sc=np.where(use,scale,sc)
    code=(np.rint(w/sc).clip(-k,k)+k).astype('u1');scale=sc.reshape([len(x)]+[1]*(x.ndim-1)).astype('f4')
    return code.reshape(-1),scale,float(best.sum())
def pack(a,bits):
    bb=np.bitwise_and(a[:,None],np.left_shift(1,np.arange(bits,dtype='u1')))>0
    return np.packbits(bb,bitorder='little')
def layout(errors,sizes,average):
    # One Lagrange multiplier trades the estimated margin distortion against bits.
    e=np.array(errors,'f8');size=np.asarray(sizes,'f8');bb=np.array(BITS)
    e/=max(1.e-25,e.sum());size/=size.sum()
    low,hi=0.,1.e6;chosen=None
    for _ in range(80):
        lam=(low+hi)/2;idx=np.argmin(e+lam*size[:,None]*bb,axis=1)
        if np.dot(bb[idx],size)<=average:chosen=idx;hi=lam
        else:low=lam
    return np.asarray(BITS)[chosen].tolist()
def fit(parent):
    src=package_for(parent);p=AppClassifier(src);state=p.net.state_dict();names=p.meta['quantized']
    if (D/(parent+'_precision_search.json')).exists():return
    jac=sensitivity(parent,names)
    with zipfile.ZipFile(src) as z:graph=z.read('graph.pt')
    root=D/(parent+'_precision');root.mkdir(exist_ok=True);opts=[]
    ix,x,s,_=source('valid');y=read(P/'cache/valid','y');rng=np.random.default_rng(18922);pilot=np.sort(rng.choice(len(ix),14000,False))
    for mode in ('uniform','mse','rival'):
        cache={};errors=[];sizes=[]
        for k in names:
            w=state[k].detach().numpy().astype('f4');sizes.append(w.size)
            importance=np.ones_like(w)/(np.mean(w*w)+1.e-8) if mode!='rival' or k not in jac else jac[k]+max(1.e-12,.03*jac[k].mean())
            line=[]
            for bits in BITS:
                code,sc,cost=quantize(w,bits,importance);cache[k,bits]=(pack(code,bits),sc);line.append(cost)
            errors.append(line)
        values=(2.,3.,4.,5.) if mode=='uniform' else (2.35,2.65,2.9,3.16,3.5,3.9,4.5,5.2)
        for average in values:
            bits=[int(average)]*len(names) if mode=='uniform' else layout(errors,sizes,average)
            mapping=dict(zip(names,bits));tag=parent+'_bits_'+mode+str(round(average*100));target=root/(tag+'.quicmodel')
            arr={}
            for k,v in state.items():
                if k in mapping:arr[k],arr[k+'__scale']=cache[k,mapping[k]]
                elif k.endswith('.leaf') or k=='leaf':arr[k]=v.detach().numpy().astype('f2')
                else:arr[k]=v.detach().numpy()
            buf=BytesIO();np.savez(buf,**arr);meta=dict(p.meta,precision_layout=mapping,runtime='FP32 inference from bit-packed signed per-channel weights')
            with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=8) as zz:
                zz.writestr('model.json',json.dumps(meta));zz.writestr('graph.pt',graph,compress_type=zipfile.ZIP_LZMA);zz.writestr('weights.npz',buf.getvalue())
            net=AppClassifier(target);p1=net.predict(x[ix[pilot]],s[ix[pilot]]);v=measure(y[pilot],p1)
            opts.append(dict(tag=tag,mode=mode,average=average,bytes=target.stat().st_size,acc=v['accuracy'],f1=v['macro_f1']))
        print('precision pilot',parent,mode,[(o['bytes'],round(o['acc'],4)) for o in opts if o['mode']==mode],flush=True)
    # Compare equal file budgets and retain each actual exported frontier leader.
    chosen={}
    for mode in ('uniform','mse','rival'):
        for budget in (550000,850000,1250000):
            pool=[v for v in opts if v['mode']==mode and v['bytes']<budget]
            if pool:
                win=max(pool,key=lambda a:(a['acc'],a['f1']));chosen[win['tag']]=win
    import os
    for tag,v in chosen.items():
        dst=D/(tag+'.quicmodel');p=root/dst.name
        if not dst.exists():os.link(p,dst)
        net=AppClassifier(dst);pred=[]
        for part in np.array_split(ix,80):pred.append(net.predict(x[part],s[part]))
        full=measure(y,np.concatenate(pred));dump(D/(tag+'.done.json'),dict(bytes=dst.stat().st_size,full_dev_accuracy=full['accuracy'],full_dev_macro_f1=full['macro_f1'],parent=parent,pilot=v,source='2304 training flows; signed margin Jacobian probes; standalone reloaded FP32 CPU classification'))
        print('published precision student',tag,dst.stat().st_size,full['accuracy'],flush=True)
    dump(D/(parent+'_precision_search.json'),dict(parent=parent,options=opts,finalists=list(chosen),pilot_rows=len(pilot)))
if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):
        for model in sys.argv[1:]:fit(model)

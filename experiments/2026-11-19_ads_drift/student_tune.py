"""Transfer a reconciled four-service teacher into a fully trainable portable network."""
from shared import *
from sequence import source
from slim import PacketOrder,SmallRanker,AppClassifier,D
from torch import nn
from torch.nn import functional as F
from scipy.special import logsumexp
from io import BytesIO
import zipfile,math
from export import Serve

class Student(nn.Module):
    def __init__(self,kind,metric):
        super().__init__();self.base=Serve(kind,metric);self.order=PacketOrder();self.rank=SmallRanker(307)
        self.register_buffer('bias',torch.zeros(53))
    def forward(self,x,s):
        base=self.base(x,s);idx,rel,delta=self.rank(self.order(x,s),base)
        return base.scatter_add(1,idx,delta)+self.bias

def start(name):
    ck=PREV/'deploy'/(name+'.quicmodel')
    with zipfile.ZipFile(ck) as z:meta=json.loads(z.read('model.json'))
    m=Student(meta['kind'],meta['metric'])
    m.base.load_state_dict(AppClassifier(ck).net.state_dict(),strict=True)
    return m

def publish(model,target):
    ix,x,s,_=source('valid');ii=ix[:97];xx=torch.from_numpy(x[ii].astype('f4'));ss=torch.from_numpy(s[ii].astype('f4'))
    model=model.to('cpu').eval()
    with torch.no_grad():
        pred=model(xx,ss);graph=torch.jit.trace(model,(xx[:9],ss[:9]),check_trace=False)
        assert torch.allclose(graph(xx,ss),pred,rtol=2.e-4,atol=2.e-4)
        values={};quant=[]
        for k,t in graph.state_dict().items():
            a=t.detach().numpy().copy()
            if t.ndim>=2 and k.endswith('.weight') and t.is_floating_point():
                scale=np.maximum(abs(a).max(tuple(range(1,t.ndim)),keepdims=True)/127,1.e-12).astype('f4')
                values[k]=np.rint(a/scale).clip(-127,127).astype('i1');values[k+'__scale']=scale;quant.append(k)
            else:values[k]=a
        for t in graph.state_dict().values():t.zero_()
        buf=BytesIO();torch.jit.save(graph,buf);arrays=BytesIO();np.savez(arrays,**values)
    with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        z.writestr('model.json',json.dumps(dict(kind=target.stem,classes=LABELS,quantized=quant,runtime='FP32 CPU; per-output-channel INT8 storage')))
        z.writestr('graph.pt',buf.getvalue());z.writestr('weights.npz',arrays.getvalue())
    real=AppClassifier(target);p=real.predict(xx.numpy(),ss.numpy());return float((p==pred.argmax(1).numpy()).mean())

def teacher(root,rows,mode):
    z=read(root,'score')[rows].copy()
    if mode in ('graph','boundary'):
        ids=np.argsort(-z,axis=1,kind='stable')[:,:4];a=np.take_along_axis(z,ids,1);v=a+read(root,'graph_aligned_choice')[rows]
        v+=logsumexp(a,1,keepdims=True)-logsumexp(v,1,keepdims=True);np.put_along_axis(z,ids,v,1)
    return z

@torch.inference_mode()
def logits(m,x,s,ii,dev):
    ans=[];m.eval()
    for lo in range(0,len(ii),512):
        ids=ii[lo:lo+512];a=torch.from_numpy(x[ids].astype('f4')).to(dev);b=torch.from_numpy(s[ids].astype('f4')).to(dev)
        ans.append(m(a,b).cpu().numpy())
    return np.concatenate(ans)

def train(name,mode,dev):
    target=D/(name+'_tuned_'+mode);torch.manual_seed(6219);rng=np.random.default_rng(81243);m=start(name).to(dev)
    if target.with_suffix('.done.json').exists():return
    # Keep running BN statistics fixed so small, correlated training batches
    # cannot inject a new source prior into the deployed model.
    m.eval();opt=torch.optim.AdamW([dict(params=m.base.parameters(),lr=.000045),
                                   dict(params=m.rank.parameters(),lr=.00045)],weight_decay=.008)
    p=P/'cache/trainplus';at,x,s,e=source('trainplus');y=read(p,'y')
    mined=P/'cache/mined';mx=read(mined,'X');ms=read(mined,'s');my=read(mined,'y')
    natural=np.asarray(read(PREV/'cache/adapt','eligible_prior'),'f8')+1;natural=natural/natural.sum()
    mined_count=np.bincount(my,minlength=53);ratio=(mined_count/mined_count.sum())/natural
    rates=torch.tensor(np.log(np.maximum(ratio,1.e-10)),dtype=torch.float32,device=dev)
    balanced_bias=torch.tensor(-np.log(natural),dtype=torch.float32,device=dev)
    archive=DATA/'train';ay=read(archive,'y');ax=read(archive,'X');as_=read(archive,'s')
    members=[np.flatnonzero(ay==c) for c in range(53)]
    vi,vx,vs,_=source('valid');vy=read(P/'cache/valid','y');keep=np.sort(rng.choice(len(vi),65000,replace=False))
    prior=np.bincount(y,minlength=53)+1;lp=np.log(prior/prior.sum()).astype('f4');lp-=lp.mean()
    best=-1.;history=[];steps=3600
    for step in range(1,steps+1):
        # Full soft targets are always out of fold. Additional mined samples
        # supply gold labels and receive their known sampling-prior correction.
        foreign=step%4==0
        if foreign:
            rows=rng.integers(len(my),size=300);a=mx[rows];b=ms[rows];yy=my[rows]
        else:
            if step%8==3:
                sampled=rng.integers(53,size=300)
                rows=np.array([members[c][rng.integers(len(members[c]))] for c in sampled])
                a=ax[rows];b=as_[rows];yy=ay[rows]
            else:
                rows=rng.integers(len(y),size=300);ids=at[rows];a=x[ids];b=s[ids];yy=y[rows]
        xx=torch.from_numpy(a.astype('f4')).to(dev);ss=torch.from_numpy(b.astype('f4')).to(dev)
        label=torch.from_numpy(yy.astype('i8')).to(dev);out=m(xx,ss)
        ce=F.cross_entropy(out+(rates if foreign else balanced_bias if step%8==3 else 0),label)
        loss=ce
        if not foreign and step%8!=3 and mode!='hard':
            q=torch.from_numpy(teacher(p,rows,mode)).to(dev);t=2.;soft=(q/t).softmax(1)
            kd=-(soft*(out/t).log_softmax(1)).sum(1)
            if mode=='boundary':
                top=q.topk(3,1);student=out.gather(1,top.indices);margin=top.values[:,0]-top.values[:,1]
                risk=(1+1.4*torch.exp(-margin.clip(0,9)/2));kd=(kd*risk).sum()/risk.sum()
                edge=-((top.values/t).softmax(1)*(student/t).log_softmax(1)).sum(1).mean()
                loss=.35*ce+.5*t*t*kd+.15*t*t*edge
            else:loss=.35*ce+.65*t*t*kd.mean()
        mult=min(1,step/110)*(.12+.88*(1+math.cos(step*math.pi/steps))/2)
        for g,lr in zip(opt.param_groups,[.000045 if name=='distilled' else .00012,.00045]):g['lr']=lr*mult
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),4);opt.step()
        if step in (450,1100,2000,2900,3600):
            v=logits(m,vx,vs,vi[keep],dev);opts=[]
            for tilt in [-.22,-.1,0,.1,.2]:
                pred=(v-tilt*lp).argmax(1);r=measure(vy[keep],pred);opts.append(dict(step=step,tilt=tilt,acc=r['accuracy'],f1=r['macro_f1']))
            o=max(opts,key=lambda a:a['acc']);history.append(o)
            if o['acc']>best:
                best=o['acc'];torch.save(dict(state={k:v.detach().cpu() for k,v in m.state_dict().items()},choice=o,lp=torch.from_numpy(lp)),target.with_suffix('.pt'))
            dump(target.with_suffix('.progress.json'),history);print('student',target.name,o,flush=True)
    ck=torch.load(target.with_suffix('.pt'),weights_only=True);fresh=start(name);fresh.load_state_dict(ck['state'])
    fresh.bias.copy_(-ck['choice']['tilt']*ck['lp'])
    path=target.with_suffix('.quicmodel');agree=publish(fresh,path)
    # Rank deployed, quantized packages on the full fixed development set.
    pack=AppClassifier(path);pp=np.concatenate([pack.predict(vx[ids],vs[ids]) for ids in np.array_split(vi,60)])
    met=measure(vy,pp);dump(target.with_suffix('.done.json'),dict(choice=ck['choice'],full_dev_accuracy=met['accuracy'],full_dev_macro_f1=met['macro_f1'],bytes=path.stat().st_size,parity97=agree))
    print('student package',target.name,met['accuracy'],met['macro_f1'],path.stat().st_size,flush=True)

if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):
        for arg in sys.argv[2:]:
            name,mode=arg.split('_');train(name,mode,sys.argv[1])

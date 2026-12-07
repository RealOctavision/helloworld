"""Distill privileged teacher ranks into a small deployable contextual student head."""
from shared import *
from history_rows import D
from history_tiny_runtime import adjusted,observe
from torch import nn
from torch.nn import functional as F
from reserve import keys
from io import BytesIO
def inputs(part,key):
    with np.load(D/(part+'_'+key+'_tiny.npz')) as f:q=dict(f)
    q['geom']=read(D,part+'_tiny_geom');return q
class Head(nn.Module):
    def __init__(self,width):
        super().__init__();h=20;self.embedding=nn.Embedding(53,6);self.common=nn.Linear(width,h);self.winner=nn.Linear(6,h,bias=False);self.role=nn.Linear(6,h,bias=False)
        self.rank=nn.Linear(4,h,bias=False);self.out=nn.Linear(h,1);nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias)
        self.register_buffer('eye',torch.eye(4))
    def forward(self,top,x):
        role=self.embedding(top);shared=self.common(x)+self.winner(role[:,0]);h=torch.tanh(shared[:,None,:]+self.role(role)+self.rank(self.eye)[None,:,:]);return 3*torch.tanh(self.out(h)[:,:,0])
def extract(model,mix):
    out={k.replace('.','_'):v.detach().cpu().numpy().astype('f2') for k,v in model.state_dict().items() if k!='eye'};out['embedding']=out.pop('embedding_weight');out['mix']=np.array(mix,'f4');return out
def use(q,model):
    st={k:v.astype('f4') for k,v in model.items()};out=np.empty(len(q['top']),'u1')
    for lo in range(0,len(out),8192):
        sl=slice(lo,lo+8192);top=q['top'][sl];z=adjusted(top,q['raw'][sl],q['z'][sl],q['geom'][sl].astype('f4'),st)
        out[sl]=top[np.arange(len(top)),z.argmax(1)]
    return out
def fit(key):
    cfgfile=D/(key+'_head_lock.json')
    if cfgfile.exists():return
    d=inputs('valid',key);teacher=inputs('valid','teacher');top=d['top'];n=len(top);raw=d['raw'];z=d['z'];g=d['geom'].astype('f4')
    x=observe(raw,z,g);y=read(P/'cache/valid','y');a=read(folder('valid'),'X');idx=read(P/'cache/valid','ix')
    part=np.concatenate([keys(a[ids]).view('<u8').reshape(-1,2)[:,1]%3 for ids in np.array_split(idx,10)])
    tr=np.flatnonzero(part!=2);va=np.flatnonzero(part==2);gdata={k:v[va] for k,v in d.items()};true=top==y[:,None]
    parent=top[np.arange(n),z.argmax(1)];basef=measure(y[va],parent[va])['macro_f1']
    tt=teacher['top'];tz=teacher['z'];tz=tz-tz.max(1,keepdims=True)
    matched=top[:,:,None]==tt[:,None,:];v=np.max(np.where(matched,tz[:,None,:],-14),axis=2)
    t=torch.from_numpy(top.astype('i8'));xx=torch.from_numpy(x);zz=torch.from_numpy(z);target=torch.tensor(v,dtype=torch.float32);truth=torch.from_numpy(true)
    records=[];states={};all_rows=np.arange(n)
    for mode,lamb in [('hard',0.),('soft',.45),('rival',.65)]:
        torch.manual_seed(84524);model=Head(x.shape[1]);opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.012)
        best=None;state=None;rng=np.random.default_rng(15325);order=tr.copy()
        for ep in range(12):
            rng.shuffle(order);opt.param_groups[0]['lr']=.002*(.15+.85*(1+np.cos(ep*np.pi/12))/2)
            for lo in range(0,len(order),896):
                ix=order[lo:lo+896];p=zz[ix]+model(t[ix],xx[ix]);ok=truth[ix];log=p.log_softmax(1)
                hard=-(log[ok]).sum()/max(int(ok.sum()),1);T=1.5;soft=-((target[ix]/T).softmax(1)*(p/T).log_softmax(1)).sum(1)
                if mode=='rival':
                    m=(target[ix].topk(2).values);w=1.+2.*torch.exp(-(m[:,0]-m[:,1]).abs()/2);soft=(soft*w).sum()/w.sum()
                else:soft=soft.mean()
                loss=(1-lamb)*hard+lamb*T*T*soft;opt.zero_grad();loss.backward();opt.step()
            if ep not in (2,5,8,11):continue
            for mix in [0,.5,.85,1.15,1.5]:
                tmp=extract(model,mix);pp=use(gdata,tmp);m=measure(y[va],pp)
                c=dict(mode=mode,epoch=ep+1,mix=mix,acc=m['accuracy'],f1=m['macro_f1'])
                if m['macro_f1']>=basef-1.e-12 and (best is None or (c['acc'],c['f1'])>(best['acc'],best['f1'])):best=c;state=tmp
        records.append(best);states[mode]=state;np.savez_compressed(D/(key+'_head_'+mode+'.npz'),**state);print(key,best,flush=True)
    winner=max(records,key=lambda q:(q['acc'],q['f1']));path=D/(key+'_head_'+winner['mode']+'.npz')
    dump(cfgfile,dict(winner=winner,models=records,train=len(tr),selection=len(va),source='disjoint packet shapes',parent_accuracy=float((parent[va]==y[va]).mean()),parent_f1=basef,bytes=path.stat().st_size))
def score(part,key):
    cfg=json.loads((D/(key+'_head_lock.json')).read_text());q=inputs(part,key);result={}
    y=read(D,part+'_y') if part.startswith('fresh') else read(P/'cache'/part,'y')
    if part.startswith('fresh'):day=(read(D,part+'_start')//86400).astype('i4')
    else:
        with np.load(D/(part+'_meta.npz')) as meta:day=(meta['start']//86400).astype('i4')
    prior=q['top'][np.arange(len(y)),q['z'].argmax(1)];ev=local_evaluation()
    for k in ['reference',*[m['mode'] for m in cfg['models']]]:
        if k=='reference':p=prior
        else:
            with np.load(D/(key+'_head_'+k+'.npz')) as f:p=use(q,dict(f))
        m=summarize(y,day,p,prior);m.update(ev.number(y,p));result[k]=m
        if k==cfg['winner']['mode']:np.save(D/(part+'_'+key+'_head_pred.npy'),p)
    dump(D/(part+'_'+key+'_head_results.json'),dict(rows=len(y),classes=len(np.unique(y)),winner=cfg['winner']['mode'],metrics=result))
if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):
        if sys.argv[1]=='fit':fit(sys.argv[2])
        else:score(sys.argv[1],sys.argv[2])

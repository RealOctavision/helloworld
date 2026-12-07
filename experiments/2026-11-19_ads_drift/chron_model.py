"""Forward-only 53-way prediction with paired cross-month exchange examples.

Development months are December/January. February through May are evaluated
with one lock. Raw packet groups never cross the train, development, and test
partitions. All features and weights are learned from the earlier months.
"""
from chron_data import month
from sequence import tokenize
from flights import geometry, ledger, headers
from shared import *
from torch import nn
from torch.nn import functional as F
import math

HIST=[str(202400+i) for i in range(6,12)]
DEV=['202412','202501']
FUTURE=['202502','202503','202504','202505']
OUT=P/'chron_clean'
OUT.mkdir(exist_ok=True)

def prepare():
    rng=np.random.default_rng(42980)
    for mo in HIST+DEV+FUTURE:
        dst=OUT/mo;dst.mkdir(exist_ok=True)
        if (dst/'ready.json').exists():continue
        if mo in HIST:
            d=month(mo,'train');ids=np.sort(rng.choice(len(d['y']),min(139000,len(d['y'])),replace=False))
        else:
            d=month(mo,'valid' if mo in DEV else 'test',True);ids=np.arange(len(d['y']))
        store={}
        for lo in range(0,len(ids),4096):
            ix=ids[lo:lo+4096];xx,ss,e=d['x'][ix],d['s'][ix],d['e'][ix]
            f=np.column_stack([geometry(xx,ss,e),ledger(xx,ss),headers(d['q'][ix],d['ev'][ix])])
            for k,v in [('tok',tokenize(xx)),('f',f),('day',d['day'][ix]),('y',d['y'][ix]),('key',d['key'][ix])]:
                save_block(store,dst,k,lo,v,len(ids))
        for v in store.values():v.flush()
        dump(dst/'ready.json',dict(n=len(ids),support=np.bincount(d['y'][ids],minlength=53)))
    dump(OUT/'data_ready.json',dict(historical=HIST,validation=DEV,prospective=FUTURE))

class Compact(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.size=nn.ModuleList(nn.Embedding(n,32,padding_idx=0) for n in [3003,513,33])
        self.time=nn.Embedding(65,16,padding_idx=0)
        self.pos=nn.Parameter(torch.randn(30,32)*.02)
        self.conv=nn.Sequential(nn.Conv1d(32,48,3,padding=1),nn.SiLU(),nn.Conv1d(48,32,3,padding=2,dilation=2))
        self.meta=nn.Sequential(nn.Linear(width,160),nn.LayerNorm(160),nn.SiLU(),nn.Linear(160,64),nn.SiLU())
        self.packet=nn.Sequential(nn.Linear(192,128),nn.LayerNorm(128),nn.SiLU(),nn.Linear(128,80))
        self.clock=nn.Sequential(nn.Linear(48,32),nn.SiLU())
        self.fuse=nn.Sequential(nn.Linear(176,160),nn.LayerNorm(160),nn.SiLU(),nn.Dropout(.12),nn.Linear(160,96),nn.SiLU())
        self.out=nn.Linear(96,53);self.view=nn.Linear(80,53)

    def encode(self,t,f):
        mask=t[:,:,0]!=0
        h=(sum(emb(t[:,:,j]) for j,emb in enumerate(self.size))+self.pos)*mask[:,:,None]
        h=(h+self.conv(h.transpose(1,2)).transpose(1,2))*mask[:,:,None]
        h=h.reshape(-1,3,10,32);m=mask.reshape(-1,3,10,1).sum(2).clamp_min(1)
        a=self.packet(torch.cat([h.sum(2)/m,h.amax(2)],2).flatten(1))
        tm=self.time(t[:,:,3]).reshape(-1,3,10,16).sum(2)/m
        context=torch.cat([self.meta(f),self.clock(tm.flatten(1))],1)
        return a,context

    def forward(self,t,f):
        a,c=self.encode(t,f);return self.out(self.fuse(torch.cat([a,c],1)))

def matrices(months,mean=None,std=None):
    fs=np.concatenate([read(OUT/m,'f') for m in months])
    if mean is None:
        mean=fs[::5].mean(0,dtype='f8').astype('f4')
        std=np.maximum(.01,fs[::5].std(0,dtype='f8')).astype('f4')
    fs-=mean;fs/=std;np.clip(fs,-8,8,out=fs)
    data=dict(f=torch.from_numpy(fs),
        tok=torch.from_numpy(np.concatenate([read(OUT/m,'tok') for m in months])),
        y=torch.from_numpy(np.concatenate([read(OUT/m,'y') for m in months]).astype('i8')),
        mo=torch.cat([torch.full((len(read(OUT/m,'y')),),j) for j,m in enumerate(months)]))
    return data,mean,std

@torch.inference_mode()
def logits(model,d):
    model.eval()
    return torch.cat([model(t.long(),f) for t,f in zip(d['tok'].split(768),d['f'].split(768))]).numpy()

def forward_lock(model,d,lp):
    sc=logits(model,d);y=d['y'].numpy();m=d['mo'].numpy()
    opts=[]
    for tilt in [-.3,0,.25,.5,.75,1.]:
        pred=(sc-tilt*lp).argmax(1);v=[measure(y[m==j],pred[m==j]) for j in range(len(DEV))]
        opts.append(dict(tilt=tilt,acc=np.mean([r['accuracy'] for r in v]),f1=np.mean([r['macro_f1'] for r in v])))
    return max(opts,key=lambda r:r['f1'])

def fit(name,seed,epochs=10):
    torch.manual_seed(seed);gen=torch.Generator().manual_seed(seed+101)
    train,avg,std=matrices(HIST);val,_,_=matrices(DEV,avg,std)
    count=np.bincount(train['y'],minlength=53)+1;lp=np.log(count/count.sum()).astype('f4')
    net=Compact(len(avg));op=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.015)
    best=-1.;rec=[];dest=OUT/f'{name}_{seed}'
    for epoch in range(epochs):
        net.train();order=torch.randperm(len(train['y']),generator=gen)
        op.param_groups[0]['lr']=.001*(.12+.88*(1+math.cos(epoch*math.pi/epochs))/2)
        for ii in order.split(640):
            y=train['y'][ii];mo=train['mo'][ii]
            a,c=net.encode(train['tok'][ii].long(),train['f'][ii])
            z=net.out(net.fuse(torch.cat([a,c],1)))
            loss=F.cross_entropy(z,y)+.20*F.cross_entropy(net.view(a),y)
            if name in ('paired','random_pair','same_month'):
                same=(y[:,None]==y[None,:]);same.fill_diagonal_(False)
                match=same & ((mo[:,None]==mo[None,:]) if name=='same_month' else (mo[:,None]!=mo[None,:]))
                if name=='random_pair':
                    sim=torch.rand(match.shape,generator=gen)
                else:
                    u=F.normalize(a.detach(),dim=1);sim=u@u.T
                ok=match.any(1)
                if ok.any():
                    j=sim.masked_fill(~match,-9).argmax(1)
                    # Preserve the source packet pattern. Transfer only some of
                    # the flow context of a same-service historical example.
                    mix=.25+.5*torch.rand(len(ii),1,generator=gen)
                    cc=c*(1-mix)+c[j]*mix
                    alt=net.out(net.fuse(torch.cat([a,cc],1)))
                    loss=loss+.40*F.cross_entropy(alt[ok],y[ok])
            elif name=='worst_month':
                row=F.cross_entropy(z,y,reduction='none')
                losses=torch.stack([row[mo==j].mean() for j in range(len(HIST)) if (mo==j).any()])
                loss=loss+.4*(torch.softmax(losses.detach()*5,0)*losses).sum()
            op.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),4);op.step()
        choice=forward_lock(net,val,lp);rec.append(choice)
        if choice['f1']>best:
            best=choice['f1']
            torch.save(dict(state=net.state_dict(),avg=torch.from_numpy(avg),std=torch.from_numpy(std),
                 lp=torch.from_numpy(lp),choice={k:float(v) for k,v in choice.items()},epoch=epoch+1),dest.with_suffix('.pt'))
        dump(dest.with_suffix('.dev.json'),rec)
        print(name,seed,epoch+1,choice,flush=True)
    dump(dest.with_suffix('.done.json'),dict(epochs=epochs,best_f1=best))

def evaluate(entries):
    for entry in entries:
        src=OUT/entry;ck=torch.load(src.with_suffix('.pt'),weights_only=True)
        net=Compact(len(ck['avg']));net.load_state_dict(ck['state'])
        for mo in DEV+FUTURE:
            d,_,_=matrices([mo],ck['avg'].numpy(),ck['std'].numpy())
            raw=logits(net,d);pred=(raw-ck['choice']['tilt']*ck['lp'].numpy()).argmax(1)
            dest=OUT/f'{entry}_{mo}.npz'
            np.savez(dest,raw=raw.astype('f2'),pred=pred.astype('u1'))
            metr=measure(d['y'].numpy(),pred)
            dump(dest.with_suffix('.metrics.json'),metr)
            print(entry,mo,metr['accuracy'],metr['macro_f1'],flush=True)

if __name__=='__main__':
    setup(3)
    with threadpool_limits(limits=3):
        action,*args=sys.argv[1:]
        if action=='prepare':prepare()
        elif action=='eval':evaluate(args)
        else:
            for name in args:fit(name,int(action))

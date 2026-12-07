"""Distill the pairwise teacher onto the existing portable 53-service student.

The extra student head reads two directional packet orders and flow counters.
Its inputs need neither header parsing nor the ensemble's logits at deployment.
"""
from shared import *
from sequence import source
from duels import gate,features as edge_features
from packed_runtime import AppClassifier
from scipy.special import logsumexp
from torch import nn
from torch.nn import functional as F
from io import BytesIO
import zipfile,math
import lightgbm as lgb

D=P/'slim';D.mkdir(exist_ok=True)

class PacketOrder(nn.Module):
    def forward(self,x,s):
        sign=x[:,1];size=x[:,2];time=x[:,0];pos=torch.arange(30,device=x.device).expand(x.shape[0],-1)
        out=[torch.log1p(s.clamp_min(0))/8,(sign*torch.log1p(size.clamp_min(0)))/7]
        for cut in (0,96,384):
            for d in (1,-1):
                active=(sign==d)&(size>cut);idx=torch.argsort(torch.where(active,pos,pos+30),dim=1)[:,:10]
                good=torch.gather(active,1,idx);sz=torch.gather(size,1,idx)
                opp=torch.gather(((sign==-d)&(size>cut)).float().cumsum(1),1,idx)
                dt=torch.gather(time,1,idx)
                cap=(size*active).amax(1,keepdim=True)
                out.extend([torch.where(good,sz/1500,-1.),torch.where(good,(cap-sz)/1500,-1.),
                    torch.where(good,opp/15,-1.),torch.where(good,torch.log1p(dt.clamp_min(0))/8,-1.)])
        return torch.cat(out,1)

class SmallRanker(nn.Module):
    def __init__(self,width):
        super().__init__();self.shape=nn.Sequential(nn.Linear(width,176),nn.LayerNorm(176),nn.SiLU(),nn.Linear(176,96),nn.SiLU())
        self.labels=nn.Embedding(53,32)
        self.rank=nn.Sequential(nn.Linear(96+32+8,96),nn.SiLU(),nn.Linear(96,48),nn.SiLU(),nn.Linear(48,1))
        nn.init.zeros_(self.rank[-1].weight);nn.init.zeros_(self.rank[-1].bias)
    def forward(self,f,b):
        top,ix=torch.topk(b,4,dim=1)
        rel=top-top[:,:1]
        emb=self.labels(ix)
        shared=self.shape(f).unsqueeze(1).expand(-1,4,-1)
        ranks=torch.eye(4,device=f.device).unsqueeze(0).expand(f.shape[0],-1,-1)
        delt=self.rank(torch.cat([shared,emb,rel[:,None,:].expand(-1,4,-1)/5,ranks],2)).squeeze(2)
        return ix,rel,delt

class Package(nn.Module):
    def __init__(self,base,rank,mix):
        super().__init__();self.base=base;self.features=PacketOrder();self.rank=rank;self.mix=mix
    def forward(self,x,s):
        b=self.base(x,s);ix,z,delta=self.rank(self.features(x,s),b)
        # Keep the four-way conditional teacher task at inference, including ties.
        return torch.full_like(b,-1.e5).scatter(1,ix,z+self.mix*delta)

def cache_inputs(part,basepath='distilled'):
    f=P/'cache'/part;dst=f/('slim_'+basepath+'_ready.json')
    if dst.exists():return
    net=AppClassifier(PREV/'deploy'/(basepath+'.quicmodel')).net
    ix,x,s,e=source(part);n=len(ix);stored={}
    with torch.inference_mode():
        for lo in range(0,n,640):
            idx=ix[lo:lo+640];xx=torch.from_numpy(np.array(x[idx],dtype='f4'));ss=torch.from_numpy(np.array(s[idx],dtype='f4'))
            for k,v in [('slim_'+basepath,net(xx,ss)),('slim_order',PacketOrder()(xx,ss))]:
                save_block(stored,f,k,lo,v.numpy().astype('f4' if k!='slim_order' else 'f2'),n)
    for d in stored.values():d.flush()
    dump(dst,dict(rows=n))

def soft_teacher(part,kind='aligned'):
    path=P/'cache'/part;dest=path/('soft_duel_'+kind+'.npy')
    if (path/('soft_duel_'+kind+'_ready.json')).exists():return
    key,base,gap=gate(part);z=read(path,'score');out=np.lib.format.open_memmap(dest,mode='w+',dtype='f4',shape=z.shape);out[:]=z
    cfg=json.loads((P/'runs'/('duel_'+kind)/'lock.json').read_text());opt=cfg['choice']
    for pair in cfg['pairs']:
        k=pair['k'];i,j=divmod(k,53);use=np.flatnonzero((key==k)&(gap<=opt['cut']))
        if not len(use):continue
        n=lgb.Booster(model_file=str(P/'runs'/('duel_'+kind)/f'{k}.txt'))
        for lo in range(0,len(use),8192):
            rows=use[lo:lo+8192];f=edge_features(part,rows,i,j,kind);delta=n.predict(f,raw_score=True,num_threads=2)
            zz=z[rows][:,[i,j]];m=zz[:,0]-zz[:,1]+opt['weight']*delta
            pairz=np.column_stack([m,np.zeros_like(m)]);pairz+=logsumexp(zz,1,keepdims=True)-logsumexp(pairz,1,keepdims=True)
            out[np.ix_(rows,[i,j])]=pairz
    out.flush();dump(path/('soft_duel_'+kind+'_ready.json'),dict(rows=len(z)))

def fit(mode,basepath='distilled',epochs=14):
    path=P/'cache/trainplus';val=P/'cache/valid';n=len(read(path,'y'))
    data=read(path,'slim_order');b=read(path,'slim_'+basepath);y=read(path,'y')
    tutor=read(path,'score') if mode=='original' else read(path,'soft_duel_aligned')
    bf=read(val,'slim_'+basepath);f=read(val,'slim_order');vy=read(val,'y')
    # Samples where no shortlist decision can plausibly change are skipped only
    # during fitting. All flows receive predictions in development and testing.
    eligible=[]
    for lo in range(0,n,8192):
        z=b[lo:lo+8192];s=np.partition(z,-2,axis=1)[:,-2:]
        eligible.append(lo+np.flatnonzero((s.max(1)-s.min(1)<9)|(z.argmax(1)!=tutor[lo:lo+8192].argmax(1))))
    rows=np.concatenate(eligible)
    torch.manual_seed(4312);rng=np.random.default_rng(5137)
    model=SmallRanker(data.shape[1]);op=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.02)
    best=-1.;target=D/(basepath+'_'+mode)
    for epoch in range(epochs):
        model.train();order=rng.permutation(rows);op.param_groups[0]['lr']=.001*(.1+.9*(1+math.cos(epoch*math.pi/epochs))/2)
        for lo in range(0,len(order),640):
            ids=order[lo:lo+640];bb=torch.from_numpy(np.asarray(b[ids],'f4'));ff=torch.from_numpy(np.asarray(data[ids],'f4'))
            ix,rel,d=model(ff,bb);pred=rel+d
            eq=ix==torch.from_numpy(y[ids].astype('i8'))[:,None];inside=eq.any(1)
            hard=-pred.log_softmax(1)[eq].mean() if inside.any() else pred.sum()*0
            teacher=torch.from_numpy(tutor[ids]).gather(1,ix)
            loss=hard
            if mode!='hard':
                T=2.;soft=-((teacher/T).softmax(1)*(pred/T).log_softmax(1)).sum(1)
                if mode=='boundary':
                    prob=teacher.softmax(1);weight=1+1.5*(1-prob.max(1).values)
                    soft=(soft*weight).sum()/weight.sum()
                else:soft=soft.mean()
                loss=.32*hard+.68*T*T*soft
            op.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5);op.step()
        if epoch in [2,5,9,epochs-1]:
            model.eval();deltas=[];indices=[];relatives=[]
            with torch.inference_mode():
                for lo in range(0,len(vy),2048):
                    sl=slice(lo,lo+2048);ix,rel,de=model(torch.from_numpy(np.array(f[sl],'f4')),torch.from_numpy(np.array(bf[sl],'f4')))
                    deltas.append(de.numpy());indices.append(ix.numpy());relatives.append(rel.numpy())
            delta=np.concatenate(deltas);ix=np.concatenate(indices);rel=np.concatenate(relatives);options=[]
            for mix in [0,.3,.6,.85,1.1,1.4]:
                p=ix[np.arange(len(vy)),(rel+mix*delta).argmax(1)];m=measure(vy,p)
                options.append(dict(mix=mix,acc=m['accuracy'],f1=m['macro_f1']))
            choice=max(options,key=lambda q:q['acc'])
            if choice['acc']>best:
                best=choice['acc'];torch.save(dict(state=model.state_dict(),width=data.shape[1],mix=choice['mix']),target.with_suffix('.pt'))
                dump(target.with_suffix('.json'),dict(choice=choice,options=options,epochs=epoch+1,trained_rows=len(rows)))
            print(basepath,mode,epoch+1,choice,flush=True)
    dump(target.with_suffix('.done.json'),dict(epochs=epochs))

def export(mode,basepath='distilled'):
    ck=torch.load(D/(basepath+'_'+mode+'.pt'),weights_only=True)
    rank=SmallRanker(ck['width']);rank.load_state_dict(ck['state'])
    net=Package(AppClassifier(PREV/'deploy'/(basepath+'.quicmodel')).net,rank,ck['mix']).eval()
    x=read(folder('valid'),'X');s=read(folder('valid'),'s');ix=read(P/'cache/valid','ix')[:64]
    xx=torch.from_numpy(x[ix].astype('f4'));ss=torch.from_numpy(s[ix].astype('f4'))
    with torch.inference_mode():
        graph=torch.jit.trace(net,(xx,ss),check_trace=False);params={};quant=[]
        for k,t in graph.state_dict().items():
            a=t.numpy().copy()
            if t.ndim>=2 and k.endswith('.weight') and t.is_floating_point():
                scale=np.maximum(abs(a).max(tuple(range(1,a.ndim)),keepdims=True)/127,1.e-12).astype('f4')
                params[k]=(a/scale).round().clip(-127,127).astype('i1');params[k+'__scale']=scale;quant.append(k)
            else:params[k]=a
        for t in graph.state_dict().values():t.zero_()
        graphbuf=BytesIO();torch.jit.save(graph,graphbuf);weights=BytesIO();np.savez(weights,**params)
    fn=D/(basepath+'_'+mode+'.quicmodel')
    with zipfile.ZipFile(fn,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as q:
        q.writestr('model.json',json.dumps(dict(kind=mode,classes=LABELS,quantized=quant,runtime='FP32; per-channel INT8 weight storage')))
        q.writestr('graph.pt',graphbuf.getvalue());q.writestr('weights.npz',weights.getvalue())
    chk=AppClassifier(fn)
    for n in (1,7,64):assert len(chk.predict(xx[:n].numpy(),ss[:n].numpy()))==n
    print('exported',fn.name,fn.stat().st_size,flush=True)

def package_for(name):
    legacy={'old':'distilled','legacy_accurate':'accurate','legacy_compact':'compact'}
    if name in legacy:return PREV/'deploy'/(legacy[name]+'.quicmodel')
    return D/(name+'.quicmodel')

def score(part,name):
    ix,x,s,e=source(part)
    m=AppClassifier(package_for(name));p=np.empty(len(ix),'u1')
    for lo in range(0,len(ix),4096):
        rows=ix[lo:lo+4096];p[lo:lo+len(rows)]=m.predict(x[rows],s[rows])
    return p

if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):
        action,*args=sys.argv[1:]
        if action=='cache':
            for part in args:cache_inputs(part)
        elif action=='tutor':soft_teacher(args[0])
        elif action=='fit':
            for mode in args:fit(mode);export(mode)

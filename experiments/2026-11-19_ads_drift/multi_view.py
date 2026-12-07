"""Calibrate disagreements between pair models on a previously unused packet-group sample."""
from shared import *
from cycle_calibration import B,EDGES,inputs,load_model as load_cycle,solve_np
from graph_scan import scan
from torch import nn
from torch.nn import functional as F
import math
ANCHOR='aligned_mid'
PARENT='cycle_aligned_mid_local'
CONFIG={'canonical':['aligned_frequent4','aligned_supportgold'],
        'canonical10':['aligned_frequent10','aligned_supportgold'],
        'tls':['tls_mid','aligned_frequent4'],
        'mass':['mass_mid','aligned_frequent4'],
        'exposure':['aligned_conditional','aligned_frequent10','mass_mid'],
        'exposure24':['aligned_conditional','aligned_frequent24','aligned_supportgold'],
        'tls_exposure':['aligned_conditional','tls_mid','aligned_frequent10'],
        'tls_shift':['tls_conditional','aligned_conditional','aligned_frequent10'],
        'corr':['aligned_frequent10','aligned_supportgold','mass_mid'],
        'corr24':['aligned_frequent24','aligned_supportgold','mass_mid'],
        'tls_corr':['tls_mid','aligned_frequent10','aligned_supportgold'],
        'tls_corrdeep':['tls_conditional','aligned_frequent10','tls_mid']}

WIRE_MODES=('wire','wireboth','wireemb','wireflags')
DENSE_MODES=('sources','sourcesboth','sourceswire','sourcesemb')
def decision_context(parts):
    return np.column_stack([((a-a.max(1,keepdims=True))/6).clip(-2,0) for a in parts]).astype('f4')
PACKET_MODES=(*DENSE_MODES,'arrival','ranked','both','emb','embboth','cellboth',*WIRE_MODES)
def wire_context(q,events,tls,mode):
    from flights import headers
    public=headers(q,events)
    public=np.log1p(np.maximum(public,0))/4.
    extension=tls.astype('f4').copy()
    extension[:,21:]/=21
    if mode=='wireflags':extension[:,21:]=0
    return np.column_stack([public,extension])
def packet_context(x,s,mode):
    sign=x[:,1];size=x[:,2].astype('f4');r=np.arange(len(x));pos=np.arange(30)[None,:]
    base=[(sign!=0).sum(1)/30,np.log1p(s[:,20].clip(0,1.e6))/8,np.log1p(s[:,0].clip(0,1.e9))/17,np.log1p(s[:,1].clip(0,1.e9))/17]
    for direction in (1,-1):
        for minimum in (95,383):
            use=(sign==direction)&(size>minimum);num=use.sum(1);base.append(num/30)
            for sorted_size in ([False,True] if mode=='both' else [mode=='ranked']):
                order=np.argsort(np.where(use,size if sorted_size else pos,np.inf),axis=1,kind='stable')
                for j in (0,1,2,4,-1,-2):
                    rank=np.minimum(29,np.full(len(x),j) if j>=0 else np.maximum(0,num+j))
                    present=num>j if j>=0 else num>=-j
                    base.append(np.where(present,size[r,order[r,rank]]/1500,-1))
    return np.column_stack(base).astype('f4')
def attach(data,part,rows,mode):
    if mode not in PACKET_MODES:return data
    if mode in DENSE_MODES:
        root=P/'cache'/part;v=decision_context([read(root,k)[rows] for k in ('score','z','v')])
        subtype=mode[7:]
        if subtype:v=np.column_stack([v,attach([],part,rows,subtype)[0].numpy()])
        return [*data,torch.from_numpy(v)]
    if mode in WIRE_MODES:
        root=P/'cache'/part
        q,e,t=[read(root,k) for k in ('header','events','tls_type')]
        wire=wire_context(q[rows],e[rows],t[rows],mode)
        if mode=='wireboth':wire=np.column_stack([wire,attach([],part,rows,'both')[0].numpy()])
        if mode=='wireemb':wire=np.column_stack([wire,attach([],part,rows,'emb')[0].numpy()])
        return [*data,torch.from_numpy(wire)]
    from sequence import source
    if mode in ('emb','embboth'):
        from gate_embedding import take
        codes=take(part,rows)
        if mode=='emb':return [*data,torch.from_numpy(codes)]
    ix,x,s,_=source(part)
    v=[packet_context(x[ix[u]],s[ix[u]],'both' if mode in ('embboth','cellboth') else mode) for u in np.array_split(rows,max(1,(len(rows)+8191)//8192))]
    v=np.concatenate(v)
    return [*data,torch.from_numpy(np.column_stack([codes,v]) if mode=='embboth' else v)]
def packet_width(mode):return {'sources':159,'sourcesboth':215,'sourceswire':260,'sourcesemb':415}[mode] if mode in DENSE_MODES else {'wire':101,'wireflags':101,'wireboth':157,'wireemb':357}[mode] if mode in WIRE_MODES else 256 if mode=='emb' else 312 if mode=='embboth' else 56 if mode in ('both','cellboth') else 32 if mode in PACKET_MODES else 0

class Fuse(nn.Module):
    def __init__(self,n,packet=0):
        super().__init__();self.register_buffer('inc',torch.from_numpy(B));self.register_buffer('edge',torch.tensor(EDGES))
        self.role=nn.Embedding(53,6)
        self.context=nn.Sequential(nn.Linear(packet,18),nn.LayerNorm(18),nn.SiLU()) if packet else None
        self.gate=nn.Sequential(nn.Linear(12+3*n+5+(18 if packet else 0),32),nn.SiLU(),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,n+2))
        nn.init.zeros_(self.gate[-1].weight);nn.init.zeros_(self.gate[-1].bias)
    def forward(self,top,base,prior,views,mode,packet=None):
        a,b=self.edge.T;node=prior-base
        # A change of the additive logit origin must have no effect on any edge.
        da=node[:,a]-node[:,b]
        df=(views[:,a]-views[:,b]);relative=df-da[:,:,None]
        role=self.role(top)
        z=torch.cat([role[:,a],role[:,b],df/5,relative/5,abs(relative)/5,
            torch.stack([base[:,a]/6,base[:,b]/6,da/5,prior[:,a]/6,prior[:,b]/6],2)],2)
        if self.context is not None:z=torch.cat([z,self.context(packet)[:,None,:].expand(-1,6,-1)],2)
        gate=self.gate(z)
        if mode=='constant':gate=self.gate(torch.zeros_like(z))
        w=.9*torch.tanh(gate[:,:,:-2]);d=(w*relative).sum(2)+.65*torch.tanh(gate[:,:,-2])*da+1.2*torch.tanh(gate[:,:,-1])
        return prior+.25*d@self.inc,gate

def tensorize(top,z,initial,other):
    return [torch.from_numpy(top.astype('i8')),torch.from_numpy(z.astype('f4')),torch.from_numpy(initial.astype('f4')),
            torch.from_numpy(np.stack(other,2).astype('f4'))]

def data(part,members,parent=PARENT):
    from motif import adjusted
    top,prior=adjusted(part,parent);root=P/'cache'/part
    base=read(root,'score');mats=[]
    for m in members:
        scan(part,m);mats.append(read(root,'graph_'+m+'_choice'))
    z=np.empty(prior.shape,'f4')
    for lo in range(0,len(base),8192):
        sl=slice(lo,lo+8192);q=np.take_along_axis(base[sl],top[sl],1);z[sl]=q-q[:,:1]
    rr=np.flatnonzero(z[:,1]>-8)
    return rr,tensorize(top[rr],z[rr],prior[rr],[q[rr] for q in mats])

@torch.inference_mode()
def output(net,data,mode):
    net.eval()
    return np.concatenate([net(*xs[:4],mode,*xs[4:])[0].numpy() for xs in zip(*(a.split(4096) for a in data))])

def fit(group,mode):
    path=P/'runs'/('fusion_'+group+'_'+mode);path.mkdir(exist_ok=True)
    if (path/'lock.json').exists():return
    parent='cycle_aligned_conditional_local' if 'corr' in group else PARENT
    anchor=json.loads((P/'runs'/parent/'lock.json').read_text())['anchor']
    if 'wire' in mode and not group.startswith('tls'):raise ValueError('Header modes require an explicitly extended group')
    members=CONFIG[group];rr,x=data('fresh_calibration',members,parent);vr,v=data('valid',members,parent)
    x=attach(x,'fresh_calibration',rr,mode);v=attach(v,'valid',vr,mode)
    fresh=P/'cache/fresh_calibration';y=read(fresh,'y')[rr];top=x[0].numpy();hit=top==y[:,None];ii=np.flatnonzero(hit.any(1));yy=torch.from_numpy(hit.argmax(1))
    sp=json.loads((P/'cache/spare/cohort_ready.json').read_text());natural=np.array(sp['all_eligible'],'f8');natural/=natural.sum()
    counts=np.bincount(read(fresh,'y'),minlength=53).astype('f8');freq=counts/counts.sum()
    tilt=torch.from_numpy(np.log(np.maximum(1.e-8,freq/natural)).astype('f4'))
    if mode=='uncorrected':tilt.zero_()
    tiltgrid=None
    if mode.startswith('cell'):
        from conditional_inclusion import offsets
        tiltgrid=torch.from_numpy(offsets(rr,top,natural,18 if mode=='cell18' else 75))
    ref_count=0
    if mode in ('mixref','missing','allref'):
        ar,ax=data('spare',members,parent);all_y=read(P/'cache/spare','y')
        selection=np.ones(len(all_y),bool)
        if mode=='missing':
            rare=(counts<100)|(freq/natural<.3)
            selection=rare[all_y]|(np.random.default_rng(571997).random(len(all_y))<.17)
        selected=np.flatnonzero(selection[ar]);yy_ref=all_y[ar[selected]]
        ref_ratio=np.bincount(all_y[selection],minlength=53).astype('f8')/selection.sum()/natural
        ref_shift=torch.from_numpy(np.log(np.maximum(1.e-8,ref_ratio)).astype('f4'))
        together=[torch.cat([u,a[selected]],0) for u,a in zip(x,ax)]
        ref_count=len(selected)
        if mode=='allref':
            together=[a[selected] for a in ax];yt=yy_ref;tiltgrid=ref_shift[together[0]]
        else:
            yt=np.r_[y,yy_ref];tiltgrid=torch.cat([tilt[x[0]],ref_shift[ax[0][selected]]],0)
        x=together;hit=x[0].numpy()==yt[:,None];ii=np.flatnonzero(hit.any(1));yy=torch.from_numpy(hit.argmax(1))
    ref=P/'cache/valid';truth=read(ref,'y');pbase=read(ref,'score').argmax(1)
    rng=np.random.default_rng(88712);torch.manual_seed(33852);net=Fuse(len(members),packet_width(mode));op=torch.optim.AdamW(net.parameters(),lr=.0025,weight_decay=.02)
    options=[];best=(-1,-1);winner=None
    for ep in range(15):
        order=rng.permutation(ii);op.param_groups[0]['lr']=.0025*(.15+.85*(1+math.cos(math.pi*ep/15))/2)
        for jj in np.array_split(order,max(1,(len(order)+767)//768)):
            q=[a[jj] for a in x];z,g=net(*q[:4],mode,*q[4:])
            shift=tilt[q[0]] if tiltgrid is None else tiltgrid[jj]
            ce=F.cross_entropy(z+shift,yy[jj])
            # Anchor poorly supported relations at their parent's calibrated odds.
            confidence=torch.minimum(torch.ones_like(z),torch.exp(shift))
            dr=z-q[2];pen=((dr-dr.mean(1,keepdim=True)).square()*(1-confidence)).mean()
            loss=ce+.0008*g.square().mean()+.08*pen
            op.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),3);op.step()
        if ep not in (0,2,5,9,14):continue
        zz=output(net,v,mode);pr=v[2].numpy()
        for mix in (0,.4,.75,1.,1.3):
            p=pbase.copy();p[vr]=v[0].numpy()[np.arange(len(vr)),(pr+mix*(zz-pr)).argmax(1)]
            met=measure(truth,p);q=dict(mix=mix,epoch=ep+1,acc=met['accuracy'],f1=met['macro_f1']);options.append(q)
            if (q['acc'],q['f1'])>best:
                best=(q['acc'],q['f1']);winner=q;torch.save(net.state_dict(),path/'model.pt')
    dump(path/'lock.json',dict(anchor=anchor,parent=parent,members=members,choice=winner,options=options,mode=mode,rows=len(ii),additional_reference_rows=ref_count,fit_group='fresh_calibration' if not ref_count else mode))
    print('fresh multi-view',group,mode,winner,flush=True)

def load(path):
    cfg=json.loads((path/'lock.json').read_text());net=Fuse(len(cfg['members']),packet_width(cfg['mode']))
    net.load_state_dict(torch.load(path/'model.pt',map_location='cpu',weights_only=True));net.eval()
    return cfg,net

def direct(top,z,prior,other,cfg,net,raw=None,stats=None,domain_net=None,headers=None,components=None):
    data=tensorize(top,z,prior,other)
    if cfg['mode'] in PACKET_MODES:
        mode=cfg['mode']
        if mode in DENSE_MODES:
            ctx=decision_context(components)
            if mode=='sourcesboth':ctx=np.column_stack([ctx,packet_context(raw,stats,'both')])
            if mode=='sourceswire':ctx=np.column_stack([ctx,wire_context(*headers,'wire')])
            if mode=='sourcesemb':
                from domain_pair import embedding
                ctx=np.column_stack([ctx,embedding(domain_net,raw).astype('f2').astype('f4')])
        elif mode in WIRE_MODES:
            ctx=wire_context(*headers,mode)
            if mode=='wireboth':ctx=np.column_stack([ctx,packet_context(raw,stats,'both')])
            if mode=='wireemb':
                from domain_pair import embedding
                ctx=np.column_stack([ctx,embedding(domain_net,raw).astype('f2').astype('f4')])
        elif mode in ('emb','embboth'):
            from domain_pair import embedding
            ctx=embedding(domain_net,raw).astype('f2').astype('f4')
            if mode=='embboth':ctx=np.column_stack([ctx,packet_context(raw,stats,'both')])
        else:ctx=packet_context(raw,stats,'both' if mode=='cellboth' else mode)
        data.append(torch.from_numpy(ctx))
    zz=output(net,data,cfg['mode'])
    return top[np.arange(len(top)),(prior+cfg['choice']['mix']*(zz-prior)).argmax(1)]

def apply(part,spec):
    cfg,net=load(P/'runs'/('fusion_'+spec));rr,v=data(part,cfg['members'],cfg['parent'])
    v=attach(v,part,rr,cfg['mode']);p=read(P/'cache'/part,'score').argmax(1);zz=output(net,v,cfg['mode']);pr=v[2].numpy()
    p[rr]=v[0].numpy()[np.arange(len(rr)),(pr+cfg['choice']['mix']*(zz-pr)).argmax(1)];return p
if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):
        for mode in sys.argv[2:]:fit(sys.argv[1],mode)

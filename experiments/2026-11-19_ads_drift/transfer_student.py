"""Distil a calibrated teacher on newly mined flows that its pair models never trained on."""
from student_tune import *
from cycle_calibration import solve_np,load_model
from graph_scan import scan
from complement import adjusted
import fcntl
PART='mine_middle';ANCHOR='aligned_mid';TEACHER='cycle_aligned_mid_local'
def targets():
    root=P/'cache'/PART;flag=root/'distil_cycle_ready.json'
    with (root/'distil_cycle_lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        if flag.exists():return
        scan(PART,ANCHOR,True);path=P/'runs'/TEACHER;cfg=json.loads((path/'lock.json').read_text());net=load_model(path)
        b=read(root,'score');w=read(root,'edge_'+ANCHOR+'_weight');d=read(root,'edge_'+ANCHOR+'_delta');c=read(root,'graph_'+ANCHOR+'_choice')
        out={}
        for lo in range(0,len(b),8192):
            sl=slice(lo,lo+8192);bb=b[sl];top=np.argsort(-bb,axis=1,kind='stable')[:,:4];z=np.take_along_axis(bb,top,1);rel=z-z[:,:1]
            h=np.asarray(c[sl]).copy();rows=np.flatnonzero(w[sl].max(1)>0)
            if len(rows):h[rows]=solve_np(net,cfg['mode'],cfg['choice'],top[rows],rel[rows],d[sl][rows],w[sl][rows],rel[rows]+h[rows])-rel[rows]
            # Preserve total probability of the corrected four-way subset.
            after=z+h;after+=logsumexp(z,1,keepdims=True)-logsumexp(after,1,keepdims=True)
            save_block(out,root,'distil_cycle_top4',lo,(after-z).astype('f4'),len(b))
        out['distil_cycle_top4'].flush();dump(flag,dict(rows=len(b),teacher=TEACHER,inputs=PART))
def soft(root,rows,source):
    z=read(root,'score')[rows].copy()
    if source=='original':return z
    if root.name==PART:
        top=np.argsort(-z,axis=1,kind='stable')[:,:4];v=np.take_along_axis(z,top,1)+read(root,'distil_cycle_top4')[rows];np.put_along_axis(z,top,v,1)
    elif root.name=='trainplus':z=teacher(root,rows,'graph')
    return z
def fit(name,mode,device):
    tag=name+'_transfer_'+mode;dst=D/tag
    if dst.with_suffix('.done.json').exists():return
    rng=np.random.default_rng(331477);torch.manual_seed(71082)
    init=torch.load(D/(name+'_tuned_boundary.pt'),weights_only=True)
    model=start(name);model.load_state_dict(init['state']);model.bias.copy_(-init['choice']['tilt']*init['lp']);model.to(device).eval()
    opt=torch.optim.AdamW([dict(params=model.base.parameters(),lr=.000025),dict(params=model.rank.parameters(),lr=.00027)],weight_decay=.012)
    main=P/'cache'/PART;orig=read(main,'original_row_index');allmine=P/'cache/mined';mx=read(allmine,'X');ms=read(allmine,'s');my=read(main,'y')
    assert np.array_equal(read(allmine,'id')[orig],read(main,'id'))
    tr=P/'cache/trainplus';ii,xx,ss,_=source('trainplus');yy=read(tr,'y')
    arch=P/'cache/old_archive';ax=read(arch,'X');as_=read(arch,'s');ay=read(arch,'y')
    members=[np.flatnonzero(ay==c) for c in range(53)];assert all(len(v) for v in members)
    natural=np.asarray(read(PREV/'cache/adapt','eligible_prior'),'f8')+1;natural/=natural.sum()
    freq=np.bincount(my,minlength=53)/len(my);rates=torch.from_numpy(np.log(np.maximum(freq/natural,1.e-8)).astype('f4')).to(device)
    balanced=torch.from_numpy(-np.log(natural).astype('f4')).to(device)
    vi,vx,vs,_=source('valid');vy=read(P/'cache/valid','y');check=np.sort(rng.choice(len(vi),65000,replace=False));best=-1.;steps=1450;history=[]
    for step in range(1,steps+1):
        size=320;q=None
        if step%6==0:
            cls=rng.integers(53,size=size);ids=np.array([rng.choice(members[c]) for c in cls])
            a,b,y=ax[ids],as_[ids],ay[ids];bias=balanced
        elif step%3==1:
            ids=rng.integers(len(yy),size=size);raw=ii[ids]
            a,b,y=xx[raw],ss[raw],yy[ids];bias=0
            if mode!='hard':q=soft(tr,ids,mode)
        else:
            ids=rng.integers(len(my),size=size);raw=orig[ids]
            a,b,y=mx[raw],ms[raw],my[ids];bias=rates
            if mode!='hard':q=soft(main,ids,mode)
        t=torch.from_numpy(y.astype('i8')).to(device);out=model(torch.from_numpy(a.astype('f4')).to(device),torch.from_numpy(b.astype('f4')).to(device))
        ce=F.cross_entropy(out+bias,t);loss=ce
        if q is not None:
            tq=torch.from_numpy(q).to(device);p=(tq/2).softmax(1);kk=tq.topk(3,1)
            uncertainty=.4+.6*torch.exp(-(kk.values[:,0]-kk.values[:,1]).clip(0,12)/3)
            correct=(kk.indices[:,0]==t).float();trust=uncertainty*(.25+.75*correct)
            edge=-((kk.values/2).softmax(1)*(out.gather(1,kk.indices)/2).log_softmax(1)).sum(1)
            allkl=-(p*(out/2).log_softmax(1)).sum(1)
            loss=.4*ce+2.4*((.7*allkl+.3*edge)*trust).sum()/trust.sum()
        scale=min(1.,step/65)*(.15+.85*(1+math.cos(step*math.pi/steps))/2)
        for group,lr in zip(opt.param_groups,[.000025 if name=='distilled' else .00007,.00027]):group['lr']=lr*scale
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),4);opt.step()
        if step in (250,650,1050,1450):
            z=logits(model,vx,vs,vi[check],device);options=[]
            for tilt in (-.12,-.06,0.,.06,.12):
                pred=(z-tilt*np.log(natural)).argmax(1);v=measure(vy[check],pred)
                options.append(dict(step=step,tilt=tilt,acc=v['accuracy'],f1=v['macro_f1']))
            win=max(options,key=lambda a:a['acc']);history.append(win)
            if win['acc']>best:
                torch.save(dict(state={k:v.detach().cpu() for k,v in model.state_dict().items()},choice=win),dst.with_suffix('.pt'));best=win['acc']
            print('new-flow student',tag,win,flush=True)
    ck=torch.load(dst.with_suffix('.pt'),weights_only=True);m=start(name);m.load_state_dict(ck['state'])
    m.bias.sub_(float(ck['choice']['tilt'])*torch.from_numpy(np.log(natural).astype('f4')))
    pkg=dst.with_suffix('.quicmodel');agree=publish(m,pkg);new=AppClassifier(pkg)
    p=np.concatenate([new.predict(vx[raw],vs[raw]) for raw in np.array_split(vi,60)]);v=measure(vy,p)
    dump(dst.with_suffix('.done.json'),dict(bytes=pkg.stat().st_size,full_dev_accuracy=v['accuracy'],full_dev_macro_f1=v['macro_f1'],
        checks=history,parent=name+'_tuned_boundary',teacher=TEACHER if mode=='calibrated' else mode,unique_mined_pool=len(my),parity97=agree))
    print('new-flow distillation',tag,v['accuracy'],v['macro_f1'],flush=True)
if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):
        if sys.argv[1]=='targets':targets()
        else:
            for spec in sys.argv[2:]:
                n,mode=spec.split('_');fit(n,mode,sys.argv[1])

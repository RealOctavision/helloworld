"""Fresh, matched local CNN training. Calibration/selection only; no test reads."""
import argparse,copy,os,sys
from core import *
from flow_core import FlowClassifier,infer_flow

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--name',required=True);p.add_argument('--arm',choices=['no_ipt','with_ipt'],required=True)
    p.add_argument('--readout',default='linear',choices=['linear','mlp','wide','position','ordered_residual'])
    p.add_argument('--seed',type=int,default=815);p.add_argument('--steps',type=int,default=12000)
    p.add_argument('--batch',type=int,default=128);p.add_argument('--cap',type=int,default=2000)
    p.add_argument('--train-indices');p.add_argument('--lr',type=float,default=1e-4)
    p.add_argument('--eval-every',type=int,default=3000);p.add_argument('--device',default='mps')
    p.add_argument('--sampler-power',type=float,default=0.)
    p.add_argument('--time-aug',type=float,default=0.,help='Probability of random flow scaling (withIPT only)')
    p.add_argument('--time-scale-min',type=float,default=.5);p.add_argument('--time-scale-max',type=float,default=2.)
    p.add_argument('--initial',default='public',choices=['public','scratch'])
    p.add_argument('--bn-mode',default='auto',choices=['auto','frozen','train'])
    p.add_argument('--time-mode',default='raw',choices=['raw','relative'])
    p.add_argument('--source',default='xs',choices=['xs','medium','large'])
    p.add_argument('--architecture',default='cnn',choices=['cnn','packet_mlp','packet_graph','packet_transformer'])
    p.add_argument('--graph-mode',default='directional',choices=['directional','chronological'])
    p.add_argument('--graph-width',type=int,default=192)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--warmstart')
    p.add_argument('--stats-mode',choices=['zero','full'],default='full')
    p.add_argument('--flow-lr',type=float,default=.0005)
    a=p.parse_args();assert 0<=a.time_aug<=1 and 0<a.time_scale_min<=a.time_scale_max
    setup(a.threads);started=time.monotonic();out=HERE/'runs'/a.name
    out.mkdir(parents=True,exist_ok=True);assert not (out/'protocol.json').exists(),'Immutable run name'
    import shutil
    (out/'source').mkdir(exist_ok=True)
    for filename in ['core.py','flow_core.py','flow_train.py']:shutil.copy2(HERE/filename,out/'source'/filename)
    d=load_arrays();manifest=json.loads((DATA/'manifest.json').read_text())
    train_dir=DATA if a.source=='xs' else HERE/a.source
    td=d if a.source=='xs' else {k:np.load(train_dir/f'{k}.npy',mmap_mode='r') for k in ['X','y','id','month','split']}
    indices_path=Path(a.train_indices) if a.train_indices else train_dir/f'train_cap{a.cap}.npy'
    ix=np.load(indices_path);assert np.all(td['split'][ix]==0) and len(np.unique(ix))==len(ix)
    train_stats=np.array(np.load(train_dir/'flowstats37.npy',mmap_mode='r')[ix],dtype='f4')
    val_stats=np.load(DATA/'flowstats37.npy',mmap_mode='r')
    train_x=np.array(td['X'][ix],dtype='f4');train_y=np.array(td['y'][ix],dtype='i8')
    class_rows=[np.flatnonzero(train_y==c) for c in range(C)];assert min(map(len,class_rows))>0
    population=manifest['counts']['train']['support'] if a.source=='xs' else json.loads((train_dir/'manifest.json').read_text())['train_support']
    prior=np.array(population,dtype='f8');prior/=prior.sum()
    sampler=prior**a.sampler_power;sampler/=sampler.sum()
    calix=np.load(DATA/'calibration_probe.npy');valix=np.load(DATA/'selection_probe.npy')
    cal_y=np.array(d['y'][calix]);val_y=np.array(d['y'][valix])
    # The two arms share initial parameters and NumPy batch orders for the same seed/config.
    torch.manual_seed(a.seed);rng=np.random.default_rng(a.seed);aug_rng=np.random.default_rng(a.seed+30000)
    if a.architecture=='cnn':m=FlowClassifier(a.seed,a.arm,a.initial,a.bn_mode,a.stats_mode)
    elif a.architecture=='packet_mlp':m=PacketMLP(a.seed,a.arm,a.initial)
    elif a.architecture=='packet_transformer':m=PacketTransformer(a.seed,a.arm,a.initial,a.graph_width)
    else:m=PacketGraph(a.seed,a.arm,a.initial,a.graph_mode,a.graph_width)
    if a.warmstart:
        ck=torch.load(a.warmstart,map_location='cpu',weights_only=True)
        missing,unexpected=m.load_state_dict(ck['state'],strict=False)
        assert not unexpected and all(k.startswith('flow') for k in missing)
        assert missing
    m=m.to(a.device)
    initial_hash=hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in m.state_dict().values())).hexdigest()
    opt=torch.optim.AdamW([{'params':[v for k,v in m.named_parameters() if not k.startswith('flow')],'multiplier':1.}, {'params':[v for k,v in m.named_parameters() if k.startswith('flow')],'multiplier':a.flow_lr/a.lr}],lr=a.lr,weight_decay=.01)
    protocol=dict(**vars(a),observation='first30 plus entire-flow metadata' if a.stats_mode=='full' else 'first30 only, matched zero metadata control',train_rows=len(ix),train_support=np.bincount(train_y,minlength=C).tolist(),
        train_indices_sha256=sha(indices_path),train_manifest_sha256=sha(train_dir/'manifest.json'),manifest_sha256=sha(DATA/'manifest.json'),public_sha256=sha(PUBLIC) if a.initial=='public' else None,
        warmstart_sha256=sha(a.warmstart) if a.warmstart else None,sample_prior=sampler.tolist(),initial_state_sha256=initial_hash,parameters=sum(v.numel() for v in m.parameters()),
        calibration_rows=len(calix),selection_rows=len(valix),test_accessed=False,selection='calibrated natural53 Macro-F1 on fixed natural selection probe',
        pytorch=torch.__version__,batchnorm='none' if a.architecture!='cnn' else ('frozen running stats; train affine' if a.bn_mode=='frozen' or (a.bn_mode=='auto' and a.initial=='public') else 'training running statistics and affine'),
        learning_rate='linear500-update warmup then cosine to1% of initial LR',
        producer_sha256={f:sha(out/'source'/f) for f in ['core.py','flow_core.py','flow_train.py']})
    dump(out/'protocol.json',protocol);print('START',a.name,len(ix),protocol['parameters'],flush=True)
    best=-1.;history=[];orderhash=hashlib.sha256();train_start=time.monotonic();loss_sum=0
    for step in range(1,a.steps+1):
        m.train();classes=rng.choice(C,a.batch,p=sampler)
        uniform=rng.random(a.batch)
        rows=np.array([class_rows[c][min(int(u*len(class_rows[c])),len(class_rows[c])-1)] for c,u in zip(classes,uniform)])
        orderhash.update(ix[rows].tobytes())
        xx=train_x[rows].copy()
        if a.time_aug and a.arm=='with_ipt':
            active=aug_rng.random(a.batch)<a.time_aug
            scale=np.exp(aug_rng.uniform(np.log(a.time_scale_min),np.log(a.time_scale_max),a.batch));scale[~active]=1
            xx[:,0]=np.clip(xx[:,0]*scale[:,None],0,65000)
        x=torch.as_tensor(xx,device=a.device);y=torch.as_tensor(train_y[rows],device=a.device)
        lr=a.lr*min(1,step/500)*(.01+.99*(1+math.cos(math.pi*step/a.steps))/2)
        for group in opt.param_groups:group['lr']=lr*group['multiplier']
        opt.zero_grad(set_to_none=True);z=m(x,torch.as_tensor(train_stats[rows],device=a.device));loss=F.cross_entropy(z,y)
        loss.backward();norm=nn.utils.clip_grad_norm_(m.parameters(),5.);opt.step()
        if step%100==0:
            lv=float(loss.detach().cpu());assert math.isfinite(lv) and math.isfinite(float(norm.detach().cpu()))
            if step%500==0:print('TRAIN',a.name,step,'loss',round(lv,4),'seconds',round(time.monotonic()-started,1),flush=True)
        if step%a.eval_every==0 or step==a.steps:
            cal=infer_flow(m,d['X'],val_stats,calix,a.device);val=infer_flow(m,d['X'],val_stats,valix,a.device)
            correction=calibration(cal,cal_y,prior,sampler)
            raw=metric(val_y,val.argmax(1));corrected=metric(val_y,(val+np.array(correction['bias'])).argmax(1))
            record=dict(step=step,raw=raw,corrected=corrected,calibration=correction,elapsed=time.monotonic()-started)
            history.append(record);dump(out/'history.json',history)
            state={k:v.detach().cpu() for k,v in m.state_dict().items()}
            torch.save(dict(state=state,step=step,config=vars(a),correction=correction),out/'last.pt')
            if corrected['macro_f1']>best:
                best=corrected['macro_f1'];torch.save(dict(state=state,step=step,config=vars(a),correction=correction),out/'best.pt')
                np.save(out/'calibration_logits.npy',cal);np.save(out/'selection_logits.npy',val)
                dump(out/'best_metrics.json',record)
            print('VALID',a.name,step,'raw',round(raw['macro_f1']*100,3),'corrected',round(corrected['macro_f1']*100,3),'alpha',correction['alpha'],'sec',round(time.monotonic()-started,1),flush=True)
    dump(out/'complete.json',dict(completed_steps=a.steps,elapsed_seconds=time.monotonic()-started,
        batch_order_sha256=orderhash.hexdigest(),best_selection_macro_f1=best,checkpoint_sha256=sha(out/'best.pt'),test_accessed=False))
    print('DONE',a.name,'best',best,'seconds',round(time.monotonic()-started,1),flush=True)

if __name__=='__main__':main()

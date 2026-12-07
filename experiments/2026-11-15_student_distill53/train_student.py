"""Student training: CE only, or CE + distillation from stored teacher logits.

Same data (medium cap30000, 1,307,507 rows), class-balanced sampler, optimizer, schedule
and probe-based decision calibration as the teacher's train.py. Arms with the same seed
share initial weights and batch order, so CE vs KD differ only in the loss.
"""
import argparse
from common import *

p=argparse.ArgumentParser()
p.add_argument('--name',required=True);p.add_argument('--arm',default='no_ipt')
p.add_argument('--channels',default='64,96,128,160');p.add_argument('--hidden',type=int,default=96)
p.add_argument('--kd',type=float,default=0.,help='weight of the distillation term (0 = CE only)')
p.add_argument('--T',type=float,default=2.);p.add_argument('--teacher',default='ensemble',choices=['ensemble','cnn'])
p.add_argument('--steps',type=int,default=48000);p.add_argument('--batch',type=int,default=128)
p.add_argument('--lr',type=float,default=5e-4);p.add_argument('--seed',type=int,default=815)
p.add_argument('--model',default='student',choices=['student','teacher_cnn'],help='teacher_cnn = original 816k CNN+MLP, public init, BN adapting')
p.add_argument('--trunc-aug',type=float,default=0.,help='per-flow probability of keeping only the first n packets, n uniform in 5..30')
p.add_argument('--source',default='medium');p.add_argument('--cap',type=int,default=30000)
p.add_argument('--eval-every',type=int,default=12000);p.add_argument('--device',default='mps');p.add_argument('--threads',type=int,default=3)
a=p.parse_args();setup(a.threads);out=OUT/'runs'/a.name;out.mkdir(parents=True,exist_ok=True)
assert not (out/'protocol.json').exists(),'run name already used'
started=time.monotonic();ch=tuple(int(v) for v in a.channels.split(','))
src=BASE/a.source;ix=np.load(src/f'train_cap{a.cap}.npy');tag='' if a.source=='medium' else f'{a.source}{a.cap}_';split=np.load(src/'split.npy',mmap_mode='r');assert np.all(split[ix]==0)
train_x=np.array(np.load(src/'X.npy',mmap_mode='r')[ix],dtype='f4');train_y=np.array(np.load(src/'y.npy',mmap_mode='r')[ix],dtype='i8')
teacher=None
if a.kd>0:
    members=TEACHERS[a.arm] if a.teacher=='ensemble' else [(TEACHERS[a.arm][0][0],1.)]
    teacher=sum(w*np.load(OUT/'teacher'/f'{tag}{Path(r).name}.npy').astype('f4') for r,w in members);assert len(teacher)==len(ix)
class_rows=[np.flatnonzero(train_y==c) for c in range(C)]
prior=np.array(json.loads((src/'manifest.json').read_text())['train_support'],dtype='f8');prior/=prior.sum();sampler=np.full(C,1/C)
d=core.load_arrays();calix=np.load(DATA/'calibration_probe.npy');valix=np.load(DATA/'selection_probe.npy')
cal_y=np.array(d['y'][calix]);val_y=np.array(d['y'][valix])
torch.manual_seed(a.seed);rng=np.random.default_rng(a.seed);aug=np.random.default_rng(a.seed+30000)
m=(Student(ch,a.hidden,a.seed,a.arm) if a.model=='student' else core.Classifier(a.seed,a.arm,'mlp','public','train')).to(a.device);opt=torch.optim.AdamW(m.parameters(),lr=a.lr,weight_decay=.01)
dump(out/'protocol.json',dict(**vars(a),parameters=count(m),train_rows=len(ix),test_accessed=False,
    loss='(1-kd)*CE + kd*T^2*KL(teacher_T || student_T)',teacher_members=TEACHERS[a.arm] if a.kd>0 and a.teacher=='ensemble' else None))
print('START',a.name,count(m),flush=True);best=-1.;history=[]
for step in range(1,a.steps+1):
    m.train();classes=rng.choice(C,a.batch,p=sampler);u=rng.random(a.batch)
    rows=np.array([class_rows[c][min(int(v*len(class_rows[c])),len(class_rows[c])-1)] for c,v in zip(classes,u)])
    xx=train_x[rows]
    if a.trunc_aug>0:
        keep=np.where(aug.random(a.batch)<a.trunc_aug,aug.integers(5,31,a.batch),30);xx=xx*(np.arange(30)[None,None,:]<keep[:,None,None])
    x=torch.as_tensor(xx,dtype=torch.float32,device=a.device);y=torch.as_tensor(train_y[rows],device=a.device)
    lr=a.lr*min(1,step/500)*(.01+.99*(1+math.cos(math.pi*step/a.steps))/2)
    for g in opt.param_groups:g['lr']=lr
    opt.zero_grad(set_to_none=True);z=m(x);loss=F.cross_entropy(z,y)
    if teacher is not None:
        t=torch.as_tensor(teacher[rows],device=a.device)
        kl=F.kl_div(F.log_softmax(z/a.T,1),F.softmax(t/a.T,1),reduction='batchmean')*a.T*a.T
        loss=(1-a.kd)*loss+a.kd*kl
    loss.backward();nn.utils.clip_grad_norm_(m.parameters(),5.);opt.step()
    if step%2000==0:
        lv=float(loss.detach().cpu());assert math.isfinite(lv);print('TRAIN',a.name,step,round(lv,4),round(time.monotonic()-started),flush=True)
    if step%a.eval_every==0 or step==a.steps:
        cal=infer(m,d['X'],calix,a.device);val=infer(m,d['X'],valix,a.device)
        corr=calibration(cal,cal_y,prior,sampler);raw=metric(val_y,val.argmax(1));fixed=metric(val_y,(val+np.array(corr['bias'])).argmax(1))
        history.append(dict(step=step,raw=raw['macro_f1'],corrected=fixed['macro_f1'],accuracy=fixed['accuracy'],alpha=corr['alpha'],elapsed=time.monotonic()-started));dump(out/'history.json',history)
        if fixed['macro_f1']>best:
            best=fixed['macro_f1'];torch.save(dict(state={k:v.detach().cpu() for k,v in m.state_dict().items()},step=step,config=vars(a),correction=corr),out/'best.pt')
        print('VALID',a.name,step,'raw',round(raw['macro_f1']*100,2),'corrected',round(fixed['macro_f1']*100,2),'sec',round(time.monotonic()-started),flush=True)
dump(out/'complete.json',dict(best_probe_macro_f1=best,elapsed_seconds=time.monotonic()-started,parameters=count(m)))
print('DONE',a.name,best,flush=True)

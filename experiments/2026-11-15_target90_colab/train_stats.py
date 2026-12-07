"""Whole-flow-only diagnostic and validation-only complementary logit blending."""
import argparse
from stats_model import *

def main():
    p=argparse.ArgumentParser();p.add_argument('--arm',required=True);a=p.parse_args();setup(2)
    out=HERE/'stats_runs'/a.arm;out.mkdir(parents=True,exist_ok=True);assert not (out/'protocol.json').exists()
    t=time.monotonic();td=HERE/'large';ix=np.load(td/'train_cap30000.npy')
    s=np.array(np.load(td/'flowstats37.npy',mmap_mode='r')[ix]);y=np.array(np.load(td/'y.npy',mmap_mode='r')[ix],dtype='i8')
    classes=[np.flatnonzero(y==c) for c in range(C)];tx=torch.tensor(s,device='cuda');ty=torch.tensor(y,device='cuda');del s
    d=load_arrays();vs=np.load(DATA/'flowstats37.npy',mmap_mode='r');ci=np.load(DATA/'calibration_probe.npy');vi=np.load(DATA/'selection_probe.npy')
    cy=np.array(d['y'][ci]);vy=np.array(d['y'][vi]);prior=np.array(json.loads((td/'manifest.json').read_text())['train_support'],dtype='f8');prior/=prior.sum()
    steps=20000;batch=256;m=StatsMLP(2815,a.arm).cuda();opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01)
    rng=np.random.default_rng(2815);best=-1;history=[];order=hashlib.sha256()
    dump(out/'protocol.json',dict(architecture='flow_mlp',arm=a.arm,seed=2815,train_rows=len(ix),steps=steps,batch=batch,lr=.001,
        input='whole-flow37 raw fields ->69 features; timing masked for noIPT',train_indices_sha256=sha(td/'train_cap30000.npy'),test_accessed=False))
    for step in range(1,steps+1):
        m.train();cs=rng.integers(0,C,batch);u=rng.random(batch);rows=np.array([classes[c][int(v*len(classes[c]))] for c,v in zip(cs,u)])
        order.update(ix[rows].tobytes());rows=torch.as_tensor(rows,device='cuda')
        lr=.001*min(1,step/500)*(.01+.99*(1+math.cos(math.pi*step/steps))/2)
        for g in opt.param_groups:g['lr']=lr
        loss=F.cross_entropy(m(tx[rows]),ty[rows]);opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),5);opt.step()
        if step%2000==0:print('STATS_TRAIN',a.arm,step,float(loss.detach()),round(time.monotonic()-t,1),flush=True)
        if step%5000==0:
            cal=infer_stats(m,vs,ci);val=infer_stats(m,vs,vi);corr=calibration(cal,cy,prior,np.full(C,1/C))
            met=metric(vy,(val+np.array(corr['bias'])).argmax(1));history.append(dict(step=step,macro_f1=met['macro_f1']))
            if met['macro_f1']>best:
                best=met['macro_f1'];torch.save(dict(state={k:v.detach().cpu() for k,v in m.state_dict().items()},config=dict(seed=2815,arm=a.arm),step=step),out/'best.pt')
                np.save(out/'calibration_logits.npy',cal);np.save(out/'selection_logits.npy',val)
            print('STATS_VALID',a.arm,step,100*met['macro_f1'],flush=True)
    cal=np.load(out/'calibration_logits.npy');val=np.load(out/'selection_logits.npy');blends=[]
    base=HERE/'runs'/f'continue_mlp_30000_{a.arm}_s1815';bc=np.load(base/'calibration_logits.npy');bv=np.load(base/'selection_logits.npy')
    for weight in [0.,.1,.25,.5,1.]:
        cc=(1-weight)*bc+weight*cal;vv=(1-weight)*bv+weight*val;cor=calibration(cc,cy,prior,np.full(C,1/C))
        met=metric(vy,(vv+np.array(cor['bias'])).argmax(1));blends.append(dict(stats_weight=weight,macro_f1=met['macro_f1']))
    dump(out/'complete.json',dict(history=history,best_selection_macro_f1=best,blend_candidates=blends,
        batch_order_sha256=order.hexdigest(),elapsed_seconds=time.monotonic()-t,test_accessed=False))
    print('STATS_DONE',a.arm,'best',100*best,'blends',blends,flush=True)

if __name__=='__main__':main()

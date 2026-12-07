"""Low-capacity learned decision correction. Calibration-only parameter fitting.

80% of calibration fits an affine map; the other20% selects its CE checkpoint
and fits class biases. Selection only chooses the map/bias shrinkage. No test.
"""
from pathlib import Path
import argparse,copy
from core import *
from fit_bias import fit

class Map(nn.Module):
    def __init__(self,kind,bias):
        super().__init__();self.kind=kind
        self.delta=nn.Parameter(torch.zeros(C) if kind=='diagonal' else torch.zeros(C,C))
        self.bias=nn.Parameter(torch.tensor(bias,dtype=torch.float32))
    def forward(self,z):
        z=z-z.mean(1,keepdim=True)
        return z+(z*self.delta if self.kind=='diagonal' else F.linear(z,self.delta))+self.bias

@torch.inference_mode()
def apply(m,z):
    return np.concatenate([m(torch.as_tensor(np.array(z[i:i+8192]),device='cuda')).cpu().numpy() for i in range(0,len(z),8192)])

def main():
    p=argparse.ArgumentParser();p.add_argument('run');a=p.parse_args();setup(2)
    run=Path(a.run);name=run.name;out=HERE/'logit_maps'/name;out.mkdir(parents=True,exist_ok=True)
    assert not (out/'complete.json').exists()
    cal=np.load(HERE/'full_calibration'/name/'logits.npy',mmap_mode='r')
    val=np.load(HERE/'full_selection'/name/'logits.npy',mmap_mode='r')
    d=load_arrays();ci=np.load(DATA/'calibration_indices.npy');vi=np.load(DATA/'selection_indices.npy')
    cy=np.array(d['y'][ci],dtype='i8');vy=np.array(d['y'][vi],dtype='i8')
    # Membership depends only on a fixed source-ID hash, not the labels/scores.
    z=np.array(d['id'][ci],dtype='u8')+np.uint64(1815)
    z=(z^(z>>np.uint64(30)))*np.uint64(0xbf58476d1ce4e5b9)
    z=(z^(z>>np.uint64(27)))*np.uint64(0x94d049bb133111eb);z=z^(z>>np.uint64(31))
    fitix=np.flatnonzero(z%5!=0);biasix=np.flatnonzero(z%5==0)
    start=json.loads((run/'best_metrics.json').read_text())['calibration']['bias']
    xx=torch.as_tensor(np.array(cal[fitix]),device='cuda');yy=torch.as_tensor(cy[fitix],device='cuda')
    hx=torch.as_tensor(np.array(cal[biasix]),device='cuda');hy=torch.as_tensor(cy[biasix],device='cuda')
    results=[]
    for kind,reg in [('diagonal',.01),('matrix',.1),('matrix',.01)]:
        torch.manual_seed(1815);rng=np.random.default_rng(1815);m=Map(kind,start).cuda()
        opt=torch.optim.Adam(m.parameters(),lr=.003);best_loss=float('inf');best=None;history=[]
        for step in range(1501):
            if step%250==0:
                with torch.inference_mode():loss=float(F.cross_entropy(m(hx),hy))
                history.append(dict(step=step,holdout_ce=loss))
                if loss<best_loss:best_loss=loss;best=copy.deepcopy(m.state_dict())
            if step==1500:break
            ix=torch.as_tensor(rng.integers(0,len(xx),8192),device='cuda')
            loss=F.cross_entropy(m(xx[ix]),yy[ix])+reg*m.delta.square().sum()
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        m.load_state_dict(best);m.eval();tc=apply(m,cal[biasix]);tv=apply(m,val)
        bias,trace=fit(tc,cy[biasix],np.zeros(C));candidates=[]
        for shrink in [0.,.25,.5,.75,1.]:
            met=metric(vy,(tv+shrink*bias).argmax(1));candidates.append(dict(shrink=shrink,macro_f1=met['macro_f1']))
        choice=max(candidates,key=lambda r:r['macro_f1']);tag=f'{kind}_reg{reg}'
        torch.save(dict(state=best,kind=kind,reg=reg),out/f'{tag}.pt')
        dump(out/f'{tag}.json',dict(kind=kind,reg=reg,history=history,bias=(choice['shrink']*bias).tolist(),
            candidates=candidates,selected=choice,calibration_fit_rows=len(fitix),bias_fit_rows=len(biasix),test_accessed=False))
        result=dict(tag=tag,**choice);results.append(result)
        print('LOGIT_MAP',name,tag,round(choice['macro_f1']*100,4),flush=True)
    selected=max(results,key=lambda r:r['macro_f1'])
    dump(out/'complete.json',dict(candidates=results,selected=selected,base_checkpoint_sha256=sha(run/'best.pt'),
        data_manifest_sha256=sha(DATA/'manifest.json'),test_accessed=False))

if __name__=='__main__':main()

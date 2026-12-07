"""Serialize only the selected student computation, frozen calibration and class order."""
import json,sys,zipfile
from pathlib import Path
import numpy as np
import torch
from torch import nn
HERE=Path(__file__).resolve().parent
SRC=HERE.parent;sys.path.insert(0,str(SRC))
import support as st
import importlib.util
spec=importlib.util.spec_from_file_location('portable_source_assess',SRC/'assess.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
ds=a.ds

class Student(nn.Module):
    def __init__(self,net,cal,cost):
        super().__init__();self.net=net
        for k in ('mu','sd','w','b'):self.register_buffer(k,torch.from_numpy(cal[k]))
        self.register_buffer('den',torch.from_numpy(cost[0]));self.register_buffer('offset',torch.from_numpy(cost[1]))
    def forward(self,x):
        p=self.net(x).softmax(1);z=p.clamp(1e-8,1.).log()
        adj=z+((z-self.mu)/self.sd)@self.w+self.b
        return p,(adj.softmax(1)-self.offset)/self.den

def main():
    rec=ds.read(SRC/'decision.json')
    assert ds.read(SRC/'lock.json')['selected']=='expanded_KD' and rec['config']=='macro/0.03'
    x=np.zeros((3,30),dtype='f4');x[:,:7]=[[0,18,0,2,1,0,15],[1,-1,-1,1,-1,1,-1],[1200,1200,93,88,106,78,64]]
    (HERE/'example.json').write_text(json.dumps(x.astype('i4').tolist())+'\n')
    (HERE/'classes.json').write_text(json.dumps(ds.TASKS['mixed20']['classes'],indent=2)+'\n')
    xx=[]
    for m in (202407,202411,202503):
        with np.load(st.BASE/f'val_{m}.npz') as z:
            ix=np.random.default_rng(119+m).choice(len(z['id']),1024,replace=False)
            xx.append(z['X'][ix])
    xs=np.concatenate(xx)
    rows=[]
    for seed in (301,302):
        net=st.load(seed);calfile=SRC/f'cal_{seed}_expanded_KD.joblib'
        assert ds.sha(calfile)==rec['files'][calfile.name]
        b=a.joblib.load(calfile);source=Student(net,b['cal']['0.03'],b['cost']['0.03']).eval()
        target=HERE/f'student_{seed}.pt'
        saved=torch.jit.trace(source,(torch.from_numpy(xs[:8]),),check_inputs=[(torch.from_numpy(xs[20:23]),)])
        torch.jit.save(saved,str(target));released=torch.jit.load(str(target),map_location='cpu').eval()
        gain=0;raw_diff=0.;util_diff=0.;raw_dis=cal_dis=0;compared=0
        for batch in (1,17,128,253):
            arr=xs[:30] if batch==1 else xs
            for lo in range(0,len(arr),batch):
                xt=torch.from_numpy(arr[lo:lo+batch])
                reference=net(xt).softmax(1).numpy()
                utility=a.general(reference,b,'macro/0.03')
                r,u=(v.numpy() for v in released(xt))
                raw_dis+=int(np.sum(r.argmax(1)!=reference.argmax(1)));cal_dis+=int(np.sum(u.argmax(1)!=utility.argmax(1)))
                raw_diff=max(raw_diff,float(np.max(abs(r-reference))));util_diff=max(util_diff,float(np.max(abs(u-utility))))
                compared+=len(reference)
        assert raw_dis==cal_dis==0 and raw_diff<1e-5
        rows.append(dict(seed=seed,model_sha=ds.sha(target),file_bytes=target.stat().st_size,params=sum(v.numel() for v in net.parameters()),
                         calibration_scalar_count=sum(v.nbytes//v.itemsize for v in [*b['cost']['0.03'],*(b['cal']['0.03'][k] for k in ('mu','sd','w','b'))]),
                         source_network_sha=ds.sha(SRC/f'expanded_KD_{seed}.pt'),calibration_sha=ds.sha(calfile),
                         unique_development_rows=3072,compared_model_calls_rows=compared,raw_argmax_diff=raw_dis,calibrated_argmax_diff=cal_dis,
                         max_probability_error=raw_diff,max_decision_utility_error=util_diff))
    ds.dump(HERE/'receipt.json',dict(verification=rows,torch=str(torch.__version__),source_lock=ds.sha(SRC/'lock.json'),
        decision_lock=ds.sha(SRC/'decision.json'),classes=ds.sha(HERE/'classes.json'),code=ds.sha(Path(__file__))))
    dest=ds.ROOT/'reports/2026-11-07_야간실험/확장학생_오프라인_시연.zip'
    with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_STORED) as z:
        for name in ('사용법.md','predict.py','example.json','classes.json','receipt.json','student_301.pt','student_302.pt'):z.write(HERE/name,arcname=name)
    print(rows,'ZIP bytes',dest.stat().st_size)
if __name__=='__main__':
    st.setup()
    with torch.inference_mode():main()

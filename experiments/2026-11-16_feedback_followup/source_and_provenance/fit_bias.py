"""Cal-only class-bias fitting; selection chooses shrinkage, never fits biases."""
import argparse
from core import *

def scalar_f1(y,p,fixed_cm=None):
    cm=np.bincount(y.astype('i8')*C+p,minlength=C*C).reshape(C,C)
    if fixed_cm is not None:cm=cm+fixed_cm
    d=cm.sum(0)+cm.sum(1)
    return np.divide(2*cm.diagonal(),d,out=np.zeros(C),where=d>0).mean()

def fit(logits,y,start,fixed_cm=None):
    bias=np.asarray(start,dtype='f4').copy();scores=logits.astype('f4')+bias;trace=[]
    for grid in [[-1.,-.5,0.,.5,1.],[-.5,-.25,0.,.25,.5],[-.25,0.,.25]]:
        gains=0
        # Stable frequent-first order; rare classes optimized after their competitors.
        for c in np.argsort(-np.bincount(y,minlength=C)):
            col=scores[:,c].copy();scores[:,c]=-np.inf
            other=scores.argmax(1);value=scores[np.arange(len(y)),other]
            scores[:,c]=col
            choices=[]
            for delta in grid:
                pred=np.where(col+delta>value,c,other)
                choices.append((float(scalar_f1(y,pred,fixed_cm)),float(delta)))
            score,delta=max(choices,key=lambda s:(s[0],-abs(s[1])))
            if delta: gains+=1;bias[c]+=delta;scores[:,c]+=delta
        trace.append(dict(grid=grid,changed_classes=gains,macro_f1=float(scalar_f1(y,scores.argmax(1),fixed_cm))))
    return bias,trace

def main():
    p=argparse.ArgumentParser();p.add_argument('run');a=p.parse_args();out=Path(a.run)
    assert (out/'complete.json').exists(),'Wait for immutable best model'
    assert not (out/'class_bias.json').exists()
    d=load_arrays();calix=np.load(DATA/'calibration_probe.npy');valix=np.load(DATA/'selection_probe.npy')
    cy=np.array(d['y'][calix]);vy=np.array(d['y'][valix]);start=np.array(json.loads((out/'best_metrics.json').read_text())['calibration']['bias'])
    cal=np.load(out/'calibration_logits.npy');val=np.load(out/'selection_logits.npy');t=time.monotonic()
    bias,trace=fit(cal,cy,start);rows=[]
    for shrink in [0.,.25,.5,.75,1.]:
        b=start+shrink*(bias-start);m=metric(vy,(val+b).argmax(1));rows.append(dict(shrink=shrink,bias=b.tolist(),selection=m))
    best=max(rows,key=lambda r:(r['selection']['macro_f1'],-r['shrink']))
    dump(out/'class_bias.json',dict(method='three fixed coordinate sweeps of additive class biases maximizing calibration Macro-F1; selection-only shrinkage',
        fitted_bias=bias.tolist(),trace=trace,candidates=rows,selected=best,elapsed_seconds=time.monotonic()-t,test_accessed=False))
    print(out.name,'BIAS',best['shrink'],best['selection']['macro_f1'],'seconds',round(time.monotonic()-t,1),flush=True)

if __name__=='__main__':main()

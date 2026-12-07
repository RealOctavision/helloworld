"""Calibration-fitted class-specific two-view weights; selection chooses shrinkage."""
import argparse
from core import *
from fit_bias import fit


def optimize(a,b,y,weight,bias,passes=2):
    w=np.full(53,weight,dtype='f4');z=(1-w)*a+w*b
    adjusted=z+bias;pred=adjusted.argmax(1);score=metric(y,pred)['macro_f1'];trace=[]
    for it in range(passes):
        changed=0
        for c in range(53):
            column=adjusted[:,c].copy();adjusted[:,c]=-np.inf
            other=adjusted.argmax(1);other_score=adjusted[np.arange(len(y)),other]
            adjusted[:,c]=column;best=(score,float(w[c]));best_pred=pred
            for v in sorted(set([.1,.25,.5,.75,.9,float(w[c])]),key=lambda v:abs(v-weight)):
                s=((1-v)*a[:,c]+v*b[:,c])+bias[c]
                pp=np.where((s>other_score)|((s==other_score)&(c<other)),c,other)
                f=metric(y,pp)['macro_f1']
                if f>best[0]+1e-10:best=(f,v);best_pred=pp
            if best[1]!=w[c]:changed+=1
            score,w[c]=best;pred=best_pred
            adjusted[:,c]=((1-w[c])*a[:,c]+w[c]*b[:,c])+bias[c]
        trace.append(dict(pass_index=it+1,calibration_macro_f1=score,changed_classes=changed))
        print('WEIGHTS',trace[-1],flush=True)
    # Recompute using the exact stored float32 representation.
    assert np.array_equal(pred,((1-w)*a+w*b+bias).argmax(1))
    return w,trace


def main():
    p=argparse.ArgumentParser();p.add_argument('base_blend');p.add_argument('--name',required=True);a=p.parse_args();setup(1)
    started=time.monotonic();base=json.loads((HERE/'blend_screens'/a.base_blend/'selection.json').read_text())
    out=HERE/'blend_screens'/a.name;out.mkdir(parents=True,exist_ok=True);assert not (out/'selection.json').exists()
    members=base['members'];names=[m['run'] for m in members]
    cal=[np.load(HERE/'full_calibration'/n/'logits.npy',mmap_mode='r') for n in names]
    val=[np.load(HERE/'full_selection'/n/'logits.npy',mmap_mode='r') for n in names]
    y=np.load(DATA/'y.npy',mmap_mode='r');cy=np.array(y[np.load(DATA/'calibration_indices.npy')]);vy=np.array(y[np.load(DATA/'selection_indices.npy')])
    bw=base['selected']['second_weight'];bias=np.array(base['selected']['bias'])
    w,trace=optimize(cal[0],cal[1],cy,bw,bias);rows=[]
    for shrink in [0.,.25,.5,1.]:
        ww=np.asarray(bw+shrink*(w-bw),dtype='f4')
        cc=(1-ww)*cal[0]+ww*cal[1];vv=(1-ww)*val[0]+ww*val[1]
        fitted,_=fit(cc,cy,bias)
        for bs in [0.,.5,1.]:
            bb=bias+bs*(fitted-bias);r=metric(vy,(vv+bb).argmax(1))
            row=dict(weight_shrink=shrink,bias_shrink=bs,weights=[(1-ww).tolist(),ww.tolist()],
                bias=bb.tolist(),macro_f1=r['macro_f1'],accuracy=r['accuracy']);rows.append(row)
        print('CLASS_BLEND',a.name,shrink,100*max(r['macro_f1'] for r in rows[-3:]),flush=True)
    chosen=max(rows,key=lambda r:(r['macro_f1'],-r['weight_shrink'],-r['bias_shrink']))
    dump(out/'selection.json',dict(members=members,selected=chosen,candidates=rows,base_blend=a.base_blend,
        calibration_trace=trace,calibration_rows=len(cy),selection_rows=len(vy),test_accessed=False,
        data_manifest_sha256=sha(DATA/'manifest.json'),elapsed_seconds=time.monotonic()-started,
        method='Two-view logit weights per class fitted by two coordinate passes on calibration, then static class bias fitted there. Selection chooses weight/bias shrinkage. No input-dependent gate or test adaptation.'))
    print('CLASS_BLEND_SELECTED',a.name,100*chosen['macro_f1'],chosen['weight_shrink'],flush=True)


if __name__=='__main__':main()

"""Screen two frozen classifiers' mean logits using calibration/selection only."""
import argparse
from core import *
from fit_bias import fit

def main():
    p=argparse.ArgumentParser();p.add_argument('first');p.add_argument('second');p.add_argument('--name',required=True)
    a=p.parse_args();setup(2);out=HERE/'blend_screens'/a.name;out.mkdir(parents=True,exist_ok=True)
    assert not (out/'selection.json').exists();t=time.monotonic()
    names=[a.first,a.second];runs=[HERE/'runs'/name for name in names]
    cfg=[json.loads((r/'protocol.json').read_text()) for r in runs]
    cal=[np.load(HERE/'full_calibration'/name/'logits.npy',mmap_mode='r') for name in names]
    val=[np.load(HERE/'full_selection'/name/'logits.npy',mmap_mode='r') for name in names]
    bs=[np.array(json.loads((HERE/'full_selection'/name/'selected_bias.json').read_text())['bias']) for name in names]
    d=load_arrays();cy=np.array(d['y'][np.load(DATA/'calibration_indices.npy')]);vy=np.array(d['y'][np.load(DATA/'selection_indices.npy')])
    rows=[];best=-1
    for weight in [.1,.25,.5,.75,.9]:
        cc=(1-weight)*cal[0]+weight*cal[1];vv=(1-weight)*val[0]+weight*val[1]
        start=(1-weight)*bs[0]+weight*bs[1];fitted,trace=fit(cc,cy,start)
        for shrink in [0.,.5,1.]:
            b=start+shrink*(fitted-start);r=metric(vy,(vv+b).argmax(1))
            row=dict(second_weight=weight,shrink=shrink,bias=b.tolist(),macro_f1=r['macro_f1'],accuracy=r['accuracy'])
            rows.append(row)
            if r['macro_f1']>best:
                best=r['macro_f1'];chosen=row
        print('BLEND',a.name,weight,round(max(r['macro_f1'] for r in rows[-3:])*100,4),flush=True)
    dump(out/'selection.json',dict(members=[dict(run=n,checkpoint_sha256=sha(r/'best.pt'),arm=c['arm']) for n,r,c in zip(names,runs,cfg)],
        selected=chosen,candidates=rows,calibration_rows=len(cy),selection_rows=len(vy),
        data_manifest_sha256=sha(DATA/'manifest.json'),elapsed_seconds=time.monotonic()-t,test_accessed=False,
        method='Weighted raw logits; class biases fitted on calibration; weight and shrink chosen on full selection. No test or batch adaptation.'))
    print('BLEND_SELECTED',a.name,round(best*100,4),chosen['second_weight'],chosen['shrink'],flush=True)

if __name__=='__main__':main()

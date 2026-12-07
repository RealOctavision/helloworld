"""Observation-length-conditional decisions, fitted only on calibration.

Each coordinate objective uses the pooled 53-class confusion, including fixed
predictions outside the group; never optimizes a differently weighted group F1.
"""
import argparse
from fit_bias import fit
from core import *

def export_length_selection(run):
    from evaluate import export,corrected_predictions
    run=Path(run);out=HERE/'full_selection'/run.name;folder=out/'length_results';folder.mkdir(exist_ok=True)
    d=load_arrays();ix=np.load(DATA/'selection_indices.npy');b=json.loads((out/'length_bias.json').read_text())
    pred=corrected_predictions(np.load(out/'logits.npy',mmap_mode='r'),b,d['X'],ix)
    np.save(folder/'predictions.npy',pred.astype('i2'))
    result=export(folder,np.array(d['y'][ix]),pred,np.array(d['month'][ix]),json.loads((DATA/'manifest.json').read_text())['classes'])
    chosen=json.loads((out/'length_selection.json').read_text())['selected']['macro_f1']
    assert abs(result['macro_f1']-chosen)<1e-12
    dump(folder/'evaluation.json',dict(run=run.name,split='selection',bias_file=str(out/'length_bias.json'),
        bias_sha256=sha(out/'length_bias.json'),checkpoint_sha256=sha(run/'best.pt'),test_accessed=False))

def main():
    p=argparse.ArgumentParser();p.add_argument('run');a=p.parse_args();run=Path(a.run);t=time.monotonic()
    out=HERE/'full_selection'/run.name;assert (out/'selection.json').exists();assert not (out/'length_selection.json').exists()
    d=load_arrays();ci=np.load(DATA/'calibration_indices.npy');vi=np.load(DATA/'selection_indices.npy')
    cy=np.array(d['y'][ci]);vy=np.array(d['y'][vi]);bounds=[8,16,29]
    cg=np.searchsorted(bounds,(d['X'][ci,1]!=0).sum(1),side='left');vg=np.searchsorted(bounds,(d['X'][vi,1]!=0).sum(1),side='left')
    cal=np.load(HERE/'full_calibration'/run.name/'logits.npy');val=np.load(out/'logits.npy')
    start=np.array(json.loads((out/'selected_bias.json').read_text())['bias']);assert start.shape==(C,)
    biases=np.tile(start,(4,1));cp=(cal+start).argmax(1);trace=[]
    for group in range(4):
        keep=cg==group;outside=~keep
        fixed=np.bincount(cy[outside].astype('i8')*C+cp[outside],minlength=C*C).reshape(C,C)
        b,history=fit(cal[keep],cy[keep],start,fixed_cm=fixed);biases[group]=b;cp[keep]=(cal[keep]+b).argmax(1)
        trace.append(dict(group=group,rows=int(keep.sum()),supported_classes=int((np.bincount(cy[keep],minlength=C)>0).sum()),history=history))
    rows=[]
    for shrink in [0.,.25,.5,.75,1.]:
        b=start[None]+shrink*(biases-start[None]);pred=(val+b[vg]).argmax(1);m=metric(vy,pred)
        rows.append(dict(shrink=shrink,bias=b.tolist(),macro_f1=m['macro_f1'],accuracy=m['accuracy']))
    selected=max(rows,key=lambda r:(r['macro_f1'],-r['shrink']))
    dump(out/'length_bias.json',dict(bias=selected['bias'],length_boundaries=bounds,method='pooled-F1 calibration biases conditioned on valid packet count within first30',
        shrink=selected['shrink'],fitted_on='full calibration',chosen_on='full selection',checkpoint_sha256=sha(run/'best.pt'),data_manifest_sha256=sha(DATA/'manifest.json')))
    dump(out/'length_selection.json',dict(trace=trace,candidates=rows,selected=selected,elapsed_seconds=time.monotonic()-t,test_accessed=False))
    export_length_selection(run)
    print('LENGTH_BIAS',run.name,selected['shrink'],round(100*selected['macro_f1'],4),'seconds',round(time.monotonic()-t,1),flush=True)

if __name__=='__main__':main()

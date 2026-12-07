"""Refit decision biases on full calibration, rank on full selection. No test."""
import argparse,subprocess,sys
from flow_evaluate import *
from fit_bias import fit

def main():
    p=argparse.ArgumentParser();p.add_argument('run');p.add_argument('--device',default='cpu');p.add_argument('--threads',type=int,default=2)
    a=p.parse_args();setup(a.threads);run=Path(a.run);out=HERE/'full_selection'/run.name;out.mkdir(parents=True,exist_ok=True)
    assert not (out/'selection.json').exists(),'Preserve completed full selection'
    t=time.monotonic()
    for split in ['calibration','selection']:
        subprocess.run([sys.executable,str(HERE/'flow_evaluate.py'),str(run),'--split',split,'--device',a.device,'--threads',str(a.threads)],check=True)
    cal=np.load(HERE/'full_calibration'/run.name/'logits.npy');val=np.load(out/'logits.npy')
    d=load_arrays();cy=np.array(d['y'][np.load(DATA/'calibration_indices.npy')]);vi=np.load(DATA/'selection_indices.npy');vy=np.array(d['y'][vi]);months=np.array(d['month'][vi])
    cfg=json.loads((run/'protocol.json').read_text());meta=json.loads((DATA/'manifest.json').read_text())
    source=cfg.get('source','xs');train_meta=json.loads(((DATA if source=='xs' else HERE/source)/'manifest.json').read_text())
    prior=np.array(train_meta['counts']['train']['support'] if source=='xs' else train_meta['train_support'],dtype='f8');prior/=prior.sum()
    sample=np.array(cfg.get('sample_prior',np.full(C,1/C)))
    globalfit=calibration(cal,cy,prior,sample);start=np.array(globalfit['bias'])
    classbias,trace=fit(cal,cy,start);dump(out/'calibration_fit.json',dict(global_fit=globalfit,class_bias=classbias.tolist(),coordinate_trace=trace))
    old=np.array(json.loads((run/'best_metrics.json').read_text())['calibration']['bias'])
    candidates=[('raw',np.zeros(C)),('probe_prior',old),('full_prior',start)]
    candidates += [(f'full_class_shrink{shrink}',start+shrink*(classbias-start)) for shrink in [.25,.5,.75,1.]]
    rows=[]
    for name,bias in candidates:
        m=metric(vy,(val+bias).argmax(1));rows.append(dict(name=name,bias=bias.tolist(),macro_f1=m['macro_f1'],accuracy=m['accuracy']))
    best=max(rows,key=lambda r:r['macro_f1'])
    dump(out/'selected_bias.json',dict(bias=best['bias'],method=best['name'],fitted_on='full calibration, not selection',
        chosen_on='full selection',checkpoint_sha256=sha(checkpoint(run)),data_manifest_sha256=sha(DATA/'manifest.json')))
    pred=(val+np.array(best['bias'])).argmax(1);np.save(out/'predictions.npy',pred.astype('i2'))
    export(out,vy,pred,months,meta['classes'])
    dump(out/'evaluation.json',dict(run=run.name,split='selection',checkpoint_sha256=sha(checkpoint(run)),
        bias_file=str(out/'selected_bias.json'),bias_sha256=sha(out/'selected_bias.json'),
        data_manifest_sha256=sha(DATA/'manifest.json'),decision_method=best['name'],test_accessed=False))
    dump(out/'selection.json',dict(run=run.name,candidates=rows,selected=best,calibration_rows=len(cy),selection_rows=len(vy),
        elapsed_seconds=time.monotonic()-t,checkpoint_sha256=sha(checkpoint(run)),test_accessed=False))
    print('FULL_SELECTED',run.name,best['name'],round(100*best['macro_f1'],4),'seconds',round(time.monotonic()-t,1),flush=True)

if __name__=='__main__':main()

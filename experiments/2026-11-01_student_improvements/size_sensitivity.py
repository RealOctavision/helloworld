"""Post-hoc mechanistic probe; no fitting or checkpoint/configuration selection."""
from pathlib import Path
import json,hashlib
import numpy as np
import torch
from student_variants import make_model
from evaluate import metrics
HERE=Path(__file__).resolve().parent

def main():
    assert json.loads((HERE/'evaluation/status.json').read_text())['state']=='completed'
    assert torch.backends.mps.is_available()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    p=json.loads((HERE/'protocol.json').read_text());rows=[];indices={}
    for co,c in p['cohorts'].items():
        d=np.load(HERE/'evaluation_inputs'/f'{co}_202501.npz');rng=np.random.default_rng(20261102)
        ix=np.concatenate([rng.permutation(np.flatnonzero(d['y']==i))[:200]for i in range(len(c['classes']))]);ix.sort();x=d['X'][ix].copy();y=d['y'][ix]
        altered=x.copy();valid=x[:,1]!=0;altered[:,2]=np.where(valid,np.clip(np.rint(x[:,2]/32)*32,1,1500),0)
        assert np.max(np.abs(altered[:,2]-x[:,2]))<=16
        indices[co]=dict(n=len(ix),ids=d['id'][ix].tolist(),maximum_size_change_bytes=float(np.max(np.abs(altered[:,2]-x[:,2]))))
        xx=[torch.tensor(a,dtype=torch.float32,device='mps')for a in [x,altered]];dummy=torch.zeros((len(ix),1),device='mps')
        for v in ['baseline','size_embedding']:
            for seed in p['seeds']:
                path=HERE/'recovered'/co/f'{v}_s{seed}'/'best.pt';m=make_model(len(c['classes']),v,seed);m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['model']);m.to('mps').eval();preds=[]
                with torch.inference_mode():
                    for a in xx:preds.append(torch.cat([m(a[i:i+512],dummy[i:i+512]).argmax(1).cpu()for i in range(0,len(a),512)]).numpy())
                ref=np.load(HERE/'evaluation'/co/'202501'/f'{v}_s{seed}'/'predictions.npz')['predicted_label'][ix]
                original=metrics(y,preds[0],len(c['classes']));changed=metrics(y,preds[1],len(c['classes']))
                rows.append(dict(cohort=co,variant=v,seed=seed,n=len(ix),checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),full_evaluation_label_agreement=float((preds[0]==ref).mean()),flip_rate=float((preds[0]!=preds[1]).mean()),original=original,rounded32=changed))
                del m
        del xx,dummy;torch.mps.empty_cache()
    out=dict(completed=True,models=len(rows),input_evaluations=2*len(rows),purpose='Probe learned sensitivity, not extra model selection or independent accuracy validation.',perturbation='Round valid packet sizes to nearest 32B, clip [1,1500], leave IPT/DIR/padding unchanged; maximum perturbation 16B.',sample='January existing nonoverlap evaluation; at most 200 per service, fixed seed20261102, same IDs for all models/seeds.',limitations='Perturbation may make unnatural sequences. Higher flip rate alone is not better; interpret together with clean accuracy and rounded-input degradation. Does not prove one specific motif is causal.',indices=indices,records=rows)
    (HERE/'size_sensitivity.json').write_text(json.dumps(out,ensure_ascii=False,indent=2));print(json.dumps(dict(models=len(rows),input_evaluations=2*len(rows))))
if __name__=='__main__':main()

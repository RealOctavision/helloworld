"""Evaluate one fixed mixed-month test, then slice by month without refitting."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn import functional as F
from run import Classifier,digest,dump,state_digest,configure,HERE


def score(y,pred,nll):
    cm=np.bincount(np.asarray(y,dtype=np.int64)*20+pred.astype(np.int64),minlength=400).reshape(20,20)
    tp=np.diag(cm).astype(float);support=cm.sum(1);predicted=cm.sum(0)
    def ratio(a,b):return np.divide(a,b,out=np.zeros_like(a,dtype=float),where=b>0)
    precision=ratio(tp,predicted);recall=ratio(tp,support);f1=ratio(2*precision*recall,precision+recall)
    return dict(rows=int(cm.sum()),accuracy=float(tp.sum()/cm.sum()),macro_precision=float(precision.mean()),
        macro_recall=float(recall.mean()),macro_f1=float(f1.mean()),ce=float(np.mean(nll)),
        precision=precision.tolist(),recall=recall.tolist(),f1=f1.tolist(),support=support.tolist(),confusion=cm.tolist())


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--training',type=Path,default=HERE/'training')
    parser.add_argument('--tests',type=Path,default=HERE/'tests');parser.add_argument('--output',type=Path,default=HERE/'evaluation');args=parser.parse_args()
    p=json.loads((HERE/'protocol.json').read_text());selection=json.loads((args.training/'selection.json').read_text())
    assert selection['status']=='frozen_before_test_upload' and selection['protocol_sha256']==digest(HERE/'protocol.json')
    for name,sha in p['code_hashes'].items():assert digest(HERE/name)==sha,name
    for name,sha in p['test_artifacts'].items():assert digest(args.tests/name)==sha,name
    assert json.loads((args.training/'results.json').read_text())['status']=='complete'
    for model_name,record in selection['models'].items():assert digest(args.training/model_name/'best.pt')==record['best_sha256']
    env=configure('cuda',p);args.output.mkdir(exist_ok=False);dump(args.output/'environment.json',env)
    dump(args.output/'selection_used.json',selection);results=[];start=time.perf_counter()
    for seed in p['seeds']:
        for arm in p['arms']:
            name=f'{arm}_s{seed}';path=args.training/name/'best.pt'
            model=Classifier(HERE/'bundle/public_checkpoint.pth',seed,arm).cuda().eval()
            payload=torch.load(path,map_location='cpu',weights_only=True);model.load_state_dict(payload['model'])
            before=state_digest(model)
            for month in p['months']['test']:
                with np.load(args.tests/f'test_{month}.npz') as z:test=dict(z)
                x=torch.tensor(test['X'],dtype=torch.float32,device='cuda');y=torch.tensor(test['y'],dtype=torch.long,device='cuda')
                preds=[];losses=[]
                with torch.inference_mode():
                    for i in range(0,len(x),512):
                        logits=model(x[i:i+512]);assert torch.isfinite(logits).all()
                        preds.append(logits.argmax(1).cpu().numpy().astype('int16'))
                        losses.append(F.cross_entropy(logits.double(),y[i:i+512],reduction='none').cpu().numpy())
                        if i and i%(512*200)==0:print(json.dumps(dict(evaluating=name,month=month,rows_done=i)),flush=True)
                pred=np.concatenate(preds);nll=np.concatenate(losses);assert np.isfinite(nll).all()
                np.savez_compressed(args.output/f'{name}_{month}_predictions.npz',id=test['id'],y=test['y'],month=test['month'],pred=pred,nll=nll)
                unseen=test['common_size_dir_unseen']
                r=dict(seed=seed,arm=arm,month=month,model_sha256=digest(path),selected_updates=payload['updates'],
                    full=score(test['y'],pred,nll),common_size_dir_unseen=score(test['y'][unseen],pred[unseen],nll[unseen]))
                results.append(r);dump(args.output/f'{name}_{month}_metrics.json',r)
                print(json.dumps(dict(completed=name,month=month,macro_f1=r['full']['macro_f1'],accuracy=r['full']['accuracy'])),flush=True)
                del x,y,test
            assert state_digest(model)==before and digest(path)==selection['models'][name]['best_sha256']
    dump(args.output/'results.json',dict(status='complete',models_unchanged=True,selection_sha256=digest(args.training/'selection.json'),
        elapsed_seconds=time.perf_counter()-start,results=results))
    print('TEST_EVALUATION_COMPLETE',flush=True)


if __name__=='__main__':main()

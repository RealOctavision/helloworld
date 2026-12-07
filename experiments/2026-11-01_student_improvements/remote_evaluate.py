"""Evaluate every retained January/April/May row on CUDA; no training."""
from pathlib import Path
import json,time,hashlib,zipfile,traceback
import numpy as np
import torch
from student_variants import make_model
HERE=Path(__file__).resolve().parent;OUT=HERE/'results'
def dump(p,x):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(p)
def metrics(y,pred,C):
    cm=np.bincount(y*C+pred,minlength=C*C).reshape(C,C);n=cm.sum(1)
    def f(c):
        den=c.sum(0)+c.sum(1);return np.divide(2*np.diag(c),den,out=np.zeros(C),where=den>0)
    equal=np.divide(cm,n[:,None],out=np.zeros_like(cm,dtype=float),where=n[:,None]>0)
    return dict(n=len(y),accuracy=float(np.mean(y==pred)),macro_f1=float(f(cm).mean()),balanced_accuracy=float(np.diag(equal).mean()),uniform_macro_f1=float(f(equal).mean()),per_class_f1=f(cm).tolist(),recall=np.diag(equal).tolist(),confusion=cm.tolist(),support=n.tolist())
def main():
    assert torch.cuda.is_available();assert json.loads((OUT/'status.json').read_text())['state']=='completed'
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.use_deterministic_algorithms(True)
    for rel,h in json.loads((HERE/'evaluation_hashes.json').read_text()).items():assert hashlib.sha256((HERE/rel).read_bytes()).hexdigest()==h
    p=json.loads((HERE/'protocol.json').read_text());start=time.time();count=0
    ev=HERE/'evaluation';ev.mkdir(exist_ok=False)
    try:
        for co,c in p['cohorts'].items():
            records=[];runs=sorted((OUT/co).glob('*/metrics.json'));assert len(runs)==55
            for mo in ['202501','202504','202505']:
                d=dict(np.load(HERE/'evaluation_inputs'/f'{co}_{mo}.npz'));y=d['y'];C=len(c['classes']);x=torch.tensor(d['X'],dtype=torch.float32,device='cuda');ps=torch.tensor(d['ppi_stats'],device='cuda');fs=torch.tensor(d['full_stats'],device='cuda')
                for path in runs:
                    if time.time()-start>1800:raise TimeoutError('GPU evaluation30minute limit')
                    r=json.loads(path.read_text());run=path.parent.name;dst=ev/co/mo/run;dst.mkdir(parents=True,exist_ok=False)
                    cp=path.parent/'best.pt';assert hashlib.sha256(cp.read_bytes()).hexdigest()==r['best_sha256']
                    m=make_model(C,r['variant'],r['seed']).cuda();payload=torch.load(cp,map_location='cpu',weights_only=True);m.load_state_dict(payload['model']);m.eval()
                    s=ps if r['variant']=='ppi_stats'else (fs-torch.tensor(r['full_mean'],device='cuda'))/torch.tensor(r['full_std'],device='cuda')if r['variant']=='full_stats'else torch.zeros((len(y),1),device='cuda')
                    pred=[];gt=[];begin=time.perf_counter()
                    with torch.inference_mode():
                        for i in range(0,len(y),512):
                            lp=m(x[i:i+512],s[i:i+512]).log_softmax(1).cpu();pred.append(lp.argmax(1).numpy());gt.append(lp[np.arange(len(lp)),y[i:i+512]].numpy())
                    pred=np.concatenate(pred);logp=np.concatenate(gt)
                    # Input IDs/labels remain in the hashed evaluation input, not repeated120times.
                    np.savez_compressed(dst/'predictions.npz',predicted_label=pred.astype('u1'))
                    rec=dict(cohort=co,month=mo,run=run,variant=r['variant'],kd=r['kd'],seed=r['seed'],parameters=r['parameters'],gt_cross_entropy=float(-logp.mean()),elapsed_seconds=time.perf_counter()-begin,**metrics(y,pred,C))
                    mr=[]
                    for j,rule in enumerate(d['motif_names']):
                        for label,service in enumerate(c['classes']):
                            ix=(y==label)&d['motifs'][:,j]
                            if ix.any():mr.append(dict(rule=str(rule),service=service,n=int(ix.sum()),recall=float((pred[ix]==label).mean())))
                    rec['motifs']=mr;dump(dst/'metrics.json',rec);records.append(rec);count+=1
                    dump(ev/'status.json',dict(state='running',completed=count,expected=495,current=f'{co}/{mo}/{run}',elapsed_seconds=time.time()-start))
                del x,ps,fs,d
            dump(ev/co/'summary.json',dict(records=records))
            arc=HERE/'archives'/f'{co}_evaluation.zip';paths=sorted(q for q in (ev/co).rglob('*')if q.is_file());hashes={str(q.relative_to(ev)):hashlib.sha256(q.read_bytes()).hexdigest()for q in paths}
            with zipfile.ZipFile(arc,'w',zipfile.ZIP_DEFLATED)as z:
                for q in paths:z.write(q,str(q.relative_to(ev)))
                z.writestr('file_hashes.json',json.dumps(hashes))
            dump(arc.with_suffix('.zip.json'),dict(bytes=arc.stat().st_size,sha256=hashlib.sha256(arc.read_bytes()).hexdigest()))
        state='completed';reason=None
    except Exception:
        state='failed';reason=traceback.format_exc();print(reason,flush=True)
    dump(ev/'status.json',dict(state=state,reason=reason,completed=count,expected=495,elapsed_seconds=time.time()-start));print('EVALUATION_TERMINAL',json.dumps(json.loads((ev/'status.json').read_text())),flush=True)
if __name__=='__main__':main()

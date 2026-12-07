"""Apple GPU inference on exact previous nonoverlap populations; no fitting."""
from pathlib import Path
import json,sys,time,csv,hashlib
import numpy as np
import torch
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];DIAG=ROOT/'experiments/2026-11-01_flow_diagnosis'
sys.path.insert(0,str(ROOT/'experiments/2026-10-30_midterm_restart'))
from data import canonical
from prepare import ppi_stats,transform_full,STATS_COLUMNS
from student_variants import make_model
sys.path.insert(0,str(DIAG));from ppi_motif_checks import motifs
def dump(p,x):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n');t.replace(p)
def metrics(y,pred,C):
    cm=np.bincount(y*C+pred,minlength=C*C).reshape(C,C);n=cm.sum(1)
    def f(c):
        den=c.sum(0)+c.sum(1);return np.divide(2*np.diag(c),den,out=np.zeros(C),where=den>0)
    equal=np.divide(cm,n[:,None],out=np.zeros_like(cm,dtype=float),where=n[:,None]>0)
    return dict(n=len(y),accuracy=float(np.mean(y==pred)),macro_f1=float(f(cm).mean()),balanced_accuracy=float(np.diag(equal).mean()),uniform_macro_f1=float(f(equal).mean()),per_class_f1=f(cm).tolist(),recall=np.diag(equal).tolist(),confusion=cm.tolist(),support=n.tolist())
def prepare_eval():
    p=json.loads((HERE/'protocol.json').read_text());feat=np.load(DIAG/'features.npy',mmap_mode='r');cache=np.load(DIAG/'cache_rows.npy',mmap_mode='r');raw=np.load(ROOT/'experiments/2026-10-28_data_audit/ppi.npy',mmap_mode='r');out=HERE/'evaluation_inputs';out.mkdir(exist_ok=True);index=[]
    for co,c in p['cohorts'].items():
        for mo in ['202501','202504','202505']:
            source=DIAG/'evaluation_joins'/f'{co}_{mo}.npz';d=np.load(source);x=raw[cache[d['feature_row']]];mask,_,_=motifs(x);x=canonical(x.transpose(0,2,1));a=transform_full(feat[d['feature_row']][:,STATS_COLUMNS])
            np.savez_compressed(out/f'{co}_{mo}.npz',id=d['id'],y=d['y'],X=x,ppi_stats=ppi_stats(x),full_stats=a,motifs=np.column_stack(list(mask.values())),motif_names=np.array(list(mask)))
            index.append(dict(cohort=co,month=mo,n=len(d['y']),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),source=str(source.relative_to(ROOT))))
    dump(out/'index.json',index);print(json.dumps(index))
def main():
    assert torch.backends.mps.is_available(),'Apple GPU unavailable; do not silently fall back to CPU'
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    p=json.loads((HERE/'protocol.json').read_text());out=HERE/'evaluation';out.mkdir(exist_ok=True);records=[];start=time.time()
    dump(out/'environment.json',dict(torch=str(torch.__version__),numpy=str(np.__version__),python=__import__('platform').python_version(),platform=__import__('platform').platform(),device='Apple GPU MPS',cpu_threads=1,started_utc=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat()))
    for co,c in p['cohorts'].items():
        runs=sorted((HERE/'recovered'/co).glob('*/metrics.json'));assert len(runs)==55,(co,len(runs))
        for mo in ['202501','202504','202505']:
            d=dict(np.load(HERE/'evaluation_inputs'/f'{co}_{mo}.npz'));C=len(c['classes']);y=d['y']
            gx=torch.tensor(d['X'],dtype=torch.float32,device='mps')
            for path in runs:
                r=json.loads(path.read_text());run=path.parent.name;dst=out/co/mo/run;dst.mkdir(parents=True,exist_ok=True)
                if (dst/'metrics.json').exists():records.append(json.loads((dst/'metrics.json').read_text()));continue
                cp=path.parent/'best.pt';assert hashlib.sha256(cp.read_bytes()).hexdigest()==r['best_sha256']
                m=make_model(C,r['variant'],r['seed']);payload=torch.load(cp,map_location='cpu',weights_only=True);m.load_state_dict(payload['model']);m.eval()
                stat=d['ppi_stats']if r['variant']=='ppi_stats'else (d['full_stats']-np.array(r['full_mean'],dtype='float32'))/np.array(r['full_std'],dtype='float32')if r['variant']=='full_stats'else np.zeros((len(y),1),dtype='float32')
                # A fresh checkpoint's CPU/MPS comparison is small and inference-only.
                with torch.inference_mode():
                    cpu=m(torch.tensor(d['X'][:32],dtype=torch.float32),torch.tensor(stat[:32]));m.to('mps')
                    apple=m(gx[:32],torch.tensor(stat[:32],device='mps')).cpu()
                error=float((cpu-apple).abs().max());assert error<.002,(run,error)
                gs=torch.tensor(stat,device='mps');labels=[];gt=[];t=time.perf_counter()
                with torch.inference_mode():
                    for i in range(0,len(y),512):
                        logits=m(gx[i:i+512],gs[i:i+512]).cpu();lp=logits.log_softmax(1);labels.append(lp.argmax(1).numpy());gt.append(lp[np.arange(len(lp)),y[i:i+512]].numpy())
                pred=np.concatenate(labels);logp=np.concatenate(gt);seconds=time.perf_counter()-t
                np.savez_compressed(dst/'predictions.npz',predicted_label=pred.astype('u1'))
                rec=dict(cohort=co,month=mo,run=run,variant=r['variant'],kd=r['kd'],seed=r['seed'],parameters=r['parameters'],inference_seconds=seconds,cpu_mps_logit_max_error=error,gt_cross_entropy=float(-logp.mean()),**metrics(y,pred,C))
                mr=[]
                for j,rule in enumerate(d['motif_names']):
                    for label,service in enumerate(c['classes']):
                        ix=(y==label)&d['motifs'][:,j]
                        if ix.any():mr.append(dict(rule=str(rule),service=service,n=int(ix.sum()),recall=float((pred[ix]==label).mean())))
                rec['motifs']=mr;dump(dst/'metrics.json',rec);records.append(rec)
                dump(out/'status.json',dict(state='running',completed=len(records),expected=495,current=f'{co}/{mo}/{run}',elapsed_seconds=time.time()-start))
                print(json.dumps(dict(cohort=co,month=mo,run=run,n=len(y),f1=rec['uniform_macro_f1'],seconds=seconds)),flush=True)
                del m,gs
            del gx
            torch.mps.empty_cache()
    dump(out/'results.json',dict(completed=True,records=records,elapsed_seconds=time.time()-start,device='Apple GPU MPS; small CPU parity checks only'))
    dump(out/'status.json',dict(state='completed',completed=len(records),expected=495,elapsed_seconds=time.time()-start))
if __name__=='__main__':
    if '--prepare' in sys.argv:prepare_eval()
    else:main()

"""CPU single-thread inference cost after all GPU evaluation has finished."""
from pathlib import Path
import json,time,platform,sys
import numpy as np
import torch
from student_variants import make_model
HERE=Path(__file__).resolve().parent
def main():
    assert json.loads((HERE/'evaluation/status.json').read_text())['state']=='completed'
    torch.set_num_threads(1);torch.set_num_interop_threads(1);rows=[]
    for f in sorted((HERE/'recovered').glob('*/*/metrics.json')):
        r=json.loads(f.read_text());d=np.load(HERE/'inputs'/f'{r["cohort"]}_s{r["seed"]}.npz');m=make_model(len(r['classes']),r['variant'],r['seed']);m.load_state_dict(torch.load(f.parent/'best.pt',weights_only=True,map_location='cpu')['model']);m.eval()
        stat=d['ppi_stats']if r['variant']=='ppi_stats'else (d['full_stats']-np.array(r['full_mean'],dtype='float32'))/np.array(r['full_std'],dtype='float32')if r['variant']=='full_stats'else np.zeros((len(d['y']),1),dtype='float32')
        # Frozen pseudo-random examples shared by all architectures in this seed.
        ix=np.random.default_rng(20261101+r['seed']).permutation(len(d['y']))[:128];x=torch.tensor(d['X'][ix],dtype=torch.float32);s=torch.tensor(stat[ix]);result={}
        with torch.inference_mode():
            for batch,repeats in [(1,100),(128,15)]:
                a,b=x[:batch],s[:batch]
                for _ in range(10):m(a,b)
                timings=[]
                for _ in range(2):
                    t=time.perf_counter_ns()
                    for _ in range(repeats):m(a,b)
                    timings.append((time.perf_counter_ns()-t)/repeats/1e6)
                result[f'batch{batch}_ms']=timings;result[f'batch{batch}_median_ms']=float(np.median(timings))
        rows.append(dict(cohort=r['cohort'],variant=r['variant'],kd=r['kd'],seed=r['seed'],parameters=r['parameters'],float32_parameter_bytes=r['parameters']*4,**result))
    out=dict(completed=True,models=len(rows),device='CPU',threads=1,torch=str(torch.__version__),platform=platform.platform(),scope='Resident-model forward only; includes model-internal PPI scaling/engineered branches, excludes precomputed summary extraction, I/O and flow collection; no RSS measurement.',records=rows)
    (HERE/'cpu_benchmark.json').write_text(json.dumps(out,ensure_ascii=False,indent=2));print(json.dumps(dict(models=len(rows),completed=True)))
if __name__=='__main__':main()

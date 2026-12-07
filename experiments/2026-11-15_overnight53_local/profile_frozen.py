"""Local inference timing of the frozen portable bundle, excluding packet capture."""
import argparse
import platform
from bundle_predict import Predictor
from core import *


def main():
    p=argparse.ArgumentParser();p.add_argument('--device',choices=['cpu','mps'],required=True)
    p.add_argument('--threads',type=int,default=2);a=p.parse_args()
    bundle=HERE/'model_bundle';manifest=json.loads((bundle/'bundle.json').read_text())
    ix=np.load(DATA/'selection_probe.npy')[:1024];x=np.array(np.load(DATA/'X.npy',mmap_mode='r')[ix],dtype='f4')
    sync=torch.mps.synchronize if a.device=='mps' else lambda:None
    rows=[]
    for track,rec in manifest['models'].items():
        model=Predictor(bundle,track,a.device,a.threads)
        for size in [1,256]:
            part=x[:size];tensor=torch.as_tensor(part,device=a.device)
            for _ in range(5):model.predict(part)
            sync();elapsed=[];forward=[]
            for _ in range(30):
                sync();t=time.perf_counter();model.predict(part);sync();elapsed.append(time.perf_counter()-t)
            with torch.inference_mode():
                for _ in range(30):
                    sync();t=time.perf_counter();model.model(tensor);sync();forward.append(time.perf_counter()-t)
            rows.append(dict(track=track,run=rec['run'],device=a.device,threads=a.threads,batch_size=size,
                parameters=sum(p.numel() for p in model.model.parameters()),
                checkpoint_bytes=(bundle/rec['checkpoint']).stat().st_size,
                forward_p50_ms=float(np.median(forward)*1000),
                end_to_end_p50_ms=float(np.median(elapsed)*1000),
                end_to_end_p95_ms=float(np.quantile(elapsed,.95)*1000),
                flows_per_second=float(size/np.median(elapsed))))
            print('PROFILE',rows[-1],flush=True)
        del model
        if a.device=='mps':torch.mps.empty_cache()
    dump(HERE/f'profile_{a.device}.json',dict(rows=rows,platform=platform.platform(),machine=platform.machine(),
        repeats=30,warmup=5,inputs='First1024 selection probe rows; no performance fitting',
        scope='End-to-end includes canonicalization, tensor transfer, neural inference, CPU return and saved decision bias; excludes packet capture/first30 waiting, parsing, disk input and model load. Local throughput is not network line-rate certification.'))


if __name__=='__main__':main()

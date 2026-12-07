"""Measure saved architectures on this Mac using February inputs only."""
import fcntl
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import time
import numpy as np
import torch
from campaign import HERE,TRAIN_DEADLINE,build,digest,update
from models import prepare_inputs
from train import write_json,utc


def timings(fn,sync):
    with torch.inference_mode():
        for _ in range(10):
            if time.time()>=TRAIN_DEADLINE:raise TimeoutError('Benchmark cutoff reached')
            fn();sync()
        samples=[]
        for _ in range(100):
            if time.time()>=TRAIN_DEADLINE:raise TimeoutError('Benchmark cutoff reached')
            sync();start=time.perf_counter();fn();sync();samples.append(1000*(time.perf_counter()-start))
    return dict(repetitions=len(samples),median_ms=float(np.median(samples)),p95_ms=float(np.percentile(samples,95)),minimum_ms=min(samples))


def main():
    if (HERE/'frozen_selection.json').exists():raise RuntimeError('No new benchmark after evaluation freeze')
    lock=(HERE/'campaign.lock').open('a+')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise SystemExit('Another GPU worker holds the lock')
    lock.seek(0);lock.truncate();lock.write(str(os.getpid()));lock.flush()
    if not torch.backends.mps.is_available():raise RuntimeError('Real Mac GPU unavailable')
    torch.set_num_threads(2)
    update(status='running',pid=os.getpid(),phase='local_inference_cost',current_stage='benchmark_saved_architectures')
    root=json.loads((HERE/'main_results.json').read_text())['seed42_n1000']
    follow=json.loads((HERE/'followup_results.json').read_text())['seed42_n1000']
    rep=json.loads((HERE/'representation_results.json').read_text())['seed42_n1000']
    selected={arm:(root|follow|rep)[arm] for arm in ['teacher_pretrained','small_CE','width4_CE','residual_CE','embedded_random_CE']}
    source=HERE/'data/seed42_n1000_validation.npz'
    with np.load(source,allow_pickle=False) as a:
        sample_indices=np.concatenate([np.flatnonzero(a['y']==c)[:11] for c in range(6)])[:64]
        raw=a['X'][sample_indices].copy();sample_ids=a['id'][sample_indices].tolist()
    rows=[];pin={};started=time.monotonic()
    hardware={k:subprocess.check_output(['/usr/sbin/sysctl','-n',v],text=True).strip() for k,v in [('cpu','machdep.cpu.brand_string'),('memory_bytes','hw.memsize')]}
    for arm,path in selected.items():
        p=Path(path);m=json.loads((p/'metrics.json').read_text());sha=digest(p/'best.pt')
        if sha!=m['artifacts']['best.pt']:raise ValueError('Selected checkpoint changed')
        pin[arm]=dict(path=path,best_sha256=sha,metrics_sha256=digest(p/'metrics.json'))
        for device_name in ['cpu','mps']:
            device=torch.device(device_name);model=build(m['config'])
            model.load_state_dict(torch.load(p/'best.pt',map_location='cpu',weights_only=True),strict=True);model.to(device).eval()
            sync=torch.mps.synchronize if device_name=='mps' else lambda:None
            weights=sum(t.numel()*t.element_size() for t in model.parameters())
            buffers=sum(t.numel()*t.element_size() for t in model.buffers())
            for batch in [1,64]:
                r=raw[:batch];x=prepare_inputs(r).to(device)
                for scope in ['resident_model','host_to_host_with_preprocessing']:
                    def forward():
                        if scope=='resident_model':return model(x)
                        return model(prepare_inputs(r).to(device)).float().cpu()
                    sample=timings(forward,sync)
                    row=dict(arm=arm,path=path,device=device_name,batch=batch,scope=scope,parameters=m['inference_parameters'],
                        fp32_parameter_bytes=weights,buffer_bytes=buffers,checkpoint_file_bytes=(p/'best.pt').stat().st_size,
                        **sample,median_flows_per_second=1000*batch/sample['median_ms'])
                    rows.append(row);write_json(HERE/'inference_benchmark.json',dict(status='running',rows=rows,hardware=hardware,updated_utc=utc()))
            model.cpu();del model
            if device_name=='mps':torch.mps.empty_cache()
    write_json(HERE/'inference_benchmark.json',dict(status='complete',rows=rows,hardware=hardware,architecture=platform.machine(),
        torch_version=importlib.metadata.version('torch'),cpu_threads=2,source_input_sha256=digest(source),sample_ids=sample_ids,checkpoints=pin,
        benchmark_source_sha256=digest(__file__),seconds=time.monotonic()-started,updated_utc=utc(),
        limitations=['This Mac and exact FP32 implementation; not network-service waiting latency or a device-independent speedup',
            'Teacher GeM uses the validated CPU FP64 path, including CPU/MPS transfers; timing is not a native GPU-only CESNET benchmark',
            'Resident model timing excludes input/output transfer and clipping; host-to-host timing includes them but not traffic parsing or networking',
            'Parameter and buffer bytes are stored tensor sizes, not measured peak process/device memory',
            'Batch64 reports batch latency/throughput; dividing it by64 is not single-flow latency; January-trained weights and February inputs only']))
    write_json(HERE/'inference_benchmark_summary.json',dict(status='development_phase_complete',expected_rows=40,rows=rows,updated_utc=utc()))
    update(status='development_phase_complete',phase='awaiting_next_decision',current_stage=None,finished_phase_utc=utc())


if __name__=='__main__':main()

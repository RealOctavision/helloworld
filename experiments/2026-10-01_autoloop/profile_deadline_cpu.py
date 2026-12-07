"""Diagnose the observed local batch64 convolution slowdown; no model changes."""
import json
from pathlib import Path
import time
import numpy as np
import torch
import runner
import generalization_lab as g
import student_selective_encoding as selective
from benchmark_deadline_current import references,pool_indices,READ
from run_one_second_input import crop
from run_frozen_rejector import read_npz
from benchmark_encoding_fusion import PredictionPolicy


def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    root=Path(__file__).resolve().parent/'current_runtime_results'
    assert READ(root/'deadline_current_cpu_cost/summary.json')['status']=='stage_complete'
    ref=references(root)['plain_student'];run=Path(ref['run_dir'])
    data=read_npz(root/'expanded/validation.npz');indices=pool_indices(data['y'])[:64]
    x=torch.from_numpy(runner.clip(crop(data['X'][indices])[0]))
    with selective.enabled():model,_,_=g.load_run(run.parents[2],run,'cpu')
    model.requires_grad_(False);policy=PredictionPolicy([model],[ref['calibration']['temperature']],ref['calibration']['rejection_threshold']).eval()
    results=[];outputs=[]
    with torch.inference_mode():
        for enabled in [True,False]:
            with torch.backends.nnpack.flags(enabled=enabled):
                for _ in range(2):policy(x)
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
                    outputs.append(policy(x))
                events=profile.key_averages()
                top=sorted(events,key=lambda e:e.self_cpu_time_total,reverse=True)[:10]
                times=[]
                for _ in range(5):
                    start=time.perf_counter_ns();policy(x);times.append((time.perf_counter_ns()-start)/1e6)
            result=dict(nnpack_enabled=enabled,inference_ms=times,top_operators=[dict(name=e.key,self_cpu_us=e.self_cpu_time_total,cpu_total_us=e.cpu_time_total,calls=e.count) for e in top])
            results.append(result);print('CPU_PROFILE',json.dumps(result),flush=True)
    expected=read_npz(run/'validation_predictions.npz')['pred'][indices]
    assert all(np.array_equal(v[0].numpy(),expected) for v in outputs)
    np.testing.assert_allclose(outputs[0][1].numpy(),outputs[1][1].numpy(),rtol=2e-5,atol=2e-6)
    assert torch.equal(outputs[0][2],outputs[1][2])
    record=dict(status='stage_complete',role='plain_student',batch=64,threads=1,checkpoint_sha256=ref['checkpoint_sha256'],
        source_sha256=runner.legacy.digest(__file__),nnpack_available=torch.backends.nnpack.is_available(),results=results,
        parity_rows=64,scope='One operator profile per backend setting; five following unprofiled forwards diagnose the observed cliff, not the final benchmark. Temporary process-only backend flag; checkpoint untouched.')
    runner.atomic_json(root/'deadline_current_cpu_cost/nnpack_diagnostic.json',record)


if __name__=='__main__':main()

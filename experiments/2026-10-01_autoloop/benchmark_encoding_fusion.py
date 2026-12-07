"""Same-CPU calibrated prediction latency: one student versus the fixed pair."""
import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import numpy as np
import torch
import runner
import generalization_lab as g
import student_teacher_encoding as encoding
from run_deadline_encoding_fusion import READ, fuse, local_path


class PredictionPolicy(torch.nn.Module):
    def __init__(self, models, temperatures, threshold):
        super().__init__(); self.models=torch.nn.ModuleList(models)
        self.temperatures=temperatures; self.threshold=threshold

    def forward(self, x):
        probabilities=[(model(x)/t).softmax(1) for model,t in zip(self.models,self.temperatures)]
        probability=probabilities[0] if len(probabilities)==1 else (probabilities[0].double()+probabilities[1].double())/2
        confidence,prediction=probability.max(1)
        return prediction,confidence,confidence>=self.threshold


def child(root,role):
    study=READ(root/'deadline_encoding_fusion/summary.json'); assert study['status']=='stage_complete'
    pair=study['plan']['pairs'][0]; members=pair[:1] if role=='clean' else pair
    threshold=pair[0]['calibration']['rejection_threshold'] if role=='clean' else study['calibrations'][0]['threshold']
    work=root/'deadline_encoding_student/work'; original_loader=g.load_run
    def load_policy(unused_work,unused_run,device='cpu'):
        models=[]
        with encoding.enabled():
            for member in members:
                run=local_path(root,member['run_dir']);model,config,record=original_loader(run.parents[2],run,device)
                assert record['checkpoint_sha256']==member['checkpoint_sha256'];models.append(model.requires_grad_(False))
        policy=PredictionPolicy(models,[m['calibration']['temperature'] for m in members],threshold).eval()
        with np.load(work/'validation.npz',allow_pickle=False) as a:x=torch.from_numpy(runner.clip(a['X'][:64]))
        with torch.inference_mode():
            p=[(model(x)/t).softmax(1).numpy() for model,t in zip(models,policy.temperatures)]
            expected=p[0] if len(p)==1 else fuse(*p);pred,conf,accepted=policy(x)
        assert np.array_equal(pred.numpy(),expected.argmax(1)) and np.array_equal(conf.numpy(),expected.max(1))
        assert np.array_equal(accepted.numpy(),expected.max(1)>=threshold)
        return policy,dict(config,name='calibrated_'+role),dict(checkpoint_sha256=[m['checkpoint_sha256'] for m in members])
    g.load_run=load_policy
    try:
        with tempfile.TemporaryDirectory() as tmp:result=g.benchmark_cpu(work,Path(tmp))
    finally:g.load_run=original_loader
    result.update(role=role,policy_parity_rows=64,threshold=threshold,temperature=[m['calibration']['temperature'] for m in members],
        note='Includes internalencoding, sequentialforward(s), membertemperature/softmax, FP64 fusion whenpaired, maxprobability/rejection. Excludes packetwaiting/capture and applicationoverhead. SameColabCPU, nottargetdevice.')
    print(json.dumps(result),flush=True)


def main(root):
    results=[]
    for repeat in range(3):
        for role in (['clean','fusion'] if repeat%2==0 else ['fusion','clean']):
            output=subprocess.check_output([sys.executable,str(Path(__file__).resolve()),'--root',str(root),'--role',role],
                env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'),text=True)
            result=json.loads(output.strip().splitlines()[-1]); results.append(dict(repeat=repeat,**result))
            print('ENCODING_FUSION_CPU',repeat,role,result['inference'],flush=True)
    medians={role:{k:statistics.median(r['inference'][k] for r in results if r['role']==role) for k in ['p50_ms','p95_ms']} for role in ['clean','fusion']}
    record=dict(results=results,median_inference=medians,ratio={k:medians['fusion'][k]/medians['clean'][k] for k in medians['clean']},
        benchmark_source_sha256=runner.legacy.digest(__file__),evaluation_summary_sha256=runner.legacy.digest(root/'deadline_encoding_fusion/summary.json'),
        protocol='Originalpair0, identicalarchitectures acrossorders; 3freshprocesses perpolicy inalternatingorder, 1thread,batch1,100warmup+500timed, samefirst64croppedFebrows. FP32modelforward; pairprobabilityfusionFP64.')
    runner.atomic_json(root/'deadline_encoding_fusion/cpu_comparison.json',record)
    print('ENCODING_FUSION_CPU_COMPLETE',json.dumps(record),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True);parser.add_argument('--role',choices=['clean','fusion']);args=parser.parse_args()
    if args.role:child(args.root.resolve(),args.role)
    else:main(args.root.resolve())

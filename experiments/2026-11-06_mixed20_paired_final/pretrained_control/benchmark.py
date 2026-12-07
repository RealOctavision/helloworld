"""Interleaved, single-thread batch-one CPU timings of frozen school models."""
import json
import platform
import sys
import time

import numpy as np
import torch

from public_prefix import HERE, ROOT, file_sha, load_prefix_run

SCHOOL=ROOT/"experiments/2026-10-30_midterm_restart"
sys.path.insert(0,str(SCHOOL))
from data import load_config
from models import make_model


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.nnpack.set_flags(False)
    seed=201
    cfg=load_config()
    path=SCHOOL/"main_cpu_benchmark"/"M2_s201_n200"/"inference_weights.pt"
    saved=torch.load(path,weights_only=True,map_location="cpu")
    m2=make_model("M2",20,seed,cfg,load_pretrained=False)
    m2.load_state_dict(saved["model"])
    m2.eval()
    models={"M2":m2,"P_publicCE":load_prefix_run(HERE/"runs"/"P_publicCE_s201")}
    with np.load(SCHOOL/"prepared/google_included20/validation.npz") as d:
        x=torch.from_numpy(d["X"]).float()
    rng=np.random.default_rng(261106)
    chosen=rng.choice(len(x),1024,replace=False)
    batches=[x[j:j+1] for j in chosen]
    for sample in batches[:128]:
        for m in models.values():
            m(sample)
    times={name:[] for name in models}
    for sample in batches:
        for name in rng.permutation(list(models)):
            t=time.perf_counter_ns()
            models[name](sample)
            times[name].append((time.perf_counter_ns()-t)*1e-6)
    output={}
    for name,values in times.items():
        m=models[name]
        output[name]={"p50_ms":float(np.median(values)),"p95_ms":float(np.percentile(values,95)),
                      "mean_ms":float(np.mean(values)),"parameters":sum(p.numel() for p in m.parameters()),
                      "buffer_elements":sum(p.numel() for p in m.buffers()),
                      "tensor_state_bytes":sum(t.numel()*t.element_size() for t in m.state_dict().values())}
    cp=HERE/"runs"/"P_publicCE_s201"/"best.pt"
    details={"settings":"one CPU thread, FP32, NNPACK off, batch 1, inference_mode; 128 warmups per model then 1,024 preallocated disjoint-row calls in interleaved model order. Measures forward only, not observation delay.",
             "seed":seed,"torch":str(torch.__version__),"machine":platform.machine(),
             "platform":platform.platform(),"rows_sha256":str(file_sha(SCHOOL/"prepared/google_included20/validation.npz")),
             "teacher_inference_file_bytes":path.stat().st_size,"student_best_file_bytes":cp.stat().st_size,
             "summaries":output}
    temp=HERE/"benchmark.tmp"
    temp.write_text(json.dumps(details,indent=2)+"\n")
    temp.replace(HERE/"benchmark.json")
    print(json.dumps(output))


if __name__=="__main__":
    main()

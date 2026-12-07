"""Collect comparable CPU latency/RSS for extracted packages, one process at a time."""
import os
import subprocess
import sys
import numpy as np
from data import HERE,CACHE,EXP,FlowSet

def main():
    data=FlowSet('valid')
    rows=np.random.default_rng(24).choice(len(data.y),2048,replace=False)
    sample=CACHE/'benchmark_input.npz'
    np.savez_compressed(sample,**dict(zip(('X','s','header','events','tls_type'),data.batch(rows))))
    launcher=EXP/'2026-11-15_weak8_colab/model_bundle/macos_python.py'
    names=['dense_teacher','teacher','hybrid','g3','g1','single_small','accurate','compact','old']
    for name in names:
        subprocess.run([sys.executable,str(launcher),str(HERE/'benchmark.py'),name,str(sample)],check=True)
if __name__=='__main__':main()

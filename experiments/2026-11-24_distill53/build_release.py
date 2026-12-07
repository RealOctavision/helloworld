"""Build reproducible, standalone ZIPs; embed only inference code from the frozen reranker."""
import ast
import inspect
import json
from pathlib import Path
import textwrap
import zipfile
import numpy as np
import torch
from torch import nn
from data import HERE,CACHE,DOMAIN,EXP,TEACHER,OLD,FlowSet,dump
from network import stats69,input_tensors
from optimized_teacher import OptimizedTeacher
from serve import configure

def rerank_source():
    def definitions(file,names):
        source=file.read_text()
        tree=ast.parse(source)
        blocks={n.name:ast.get_source_segment(source,n) for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
        return '\n\n'.join(blocks[n] for n in names)
    train=definitions(TEACHER/'train.py',['burst25','Inputs','load_experts','corrections','decide'])
    ref=definitions(TEACHER/'reference.py',['views','mem_delta'])
    from teacher_targets import reference
    matrix=textwrap.dedent(inspect.getsource(reference.Memory.matrix)).replace('def matrix(', 'def memory_matrix(',1)
    counts=definitions(HERE/'compact_table.py',['Counts'])
    return (HERE/'portable_rerank.py.in').read_text().replace('# ORIGINAL_INFERENCE_FUNCTIONS','\n\n'.join([counts,train,ref,matrix]))

class Front(nn.Module):
    def __init__(self,t):
        super().__init__();self.nets=nn.ModuleList(t.nets)
        self.register_buffer('bias',torch.as_tensor(t.bias))
        self.register_buffer('bounds',torch.tensor([8,16,29]))
    def forward(self,x,s):
        f=stats69(s)
        z=self.nets[0](x,f).double()
        for m in self.nets[1:]:z=z+m(x,f).double()
        bias=self.bias[torch.bucketize((x[:,1]!=0).sum(1),self.bounds)]
        return (.75/len(self.nets))*z+bias,f

def front():
    t=OptimizedTeacher();net=Front(t).eval()
    sample=FlowSet('valid').batch(np.arange(24));args=input_tensors(*sample)[:2]
    with torch.inference_mode():
        trace=torch.jit.trace(net,tuple(k[:6] for k in args),check_trace=False)
        expected,f=net(*args);got,stats=trace(*args)
        assert torch.allclose(expected,got,atol=1.e-5) and torch.equal(f,stats)
        torch.jit.save(trace,str(CACHE/'teacher.pt'))

def bundle(kind):
    out=HERE/'release';out.mkdir(exist_ok=True)
    dest=out/f'QUIC_{kind}.zip'
    tmp=dest.with_suffix('.partial')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for name in ('serve.py','example.npz'):
            z.write(HERE/name,name)
        schema=json.loads((OLD/'deploy/schema.json').read_text())
        schema.update(header=['QUIC_CLIENT_VERSION','QUIC_VERSION','QUIC_TOKEN_LENGTH','QUIC_ZERO_RTT','ignored','OCCID length','OSCID length','SCID length','RETRY_SCID length'],
            events='First 30 QUIC packet-type masks (CESNET QUIC_PACKETS), zero-padded.',
            tls_type='21 presence flags followed by their 1-based rank among allowed client extensions; zero for absent.',
            tls_allowlist=[5,10,11,13,16,18,23,27,28,34,35,41,42,43,44,45,49,50,51,57,17513])
        z.writestr('schema.json',json.dumps(schema,ensure_ascii=False,indent=2))
        if kind in ('students','single_student'):
            names=['compact','accurate','g1','g3'] if kind=='students' else []
            if (HERE/'single_small.quicmodel').exists():names.append('single_small')
            elif not names:names.append('g1')
            for name in names:
                z.write(HERE/f'{name}.quicmodel',f'{name}.quicmodel',compress_type=zipfile.ZIP_STORED)
            default='single_small' if 'single_small' in names else 'g1'
            usage=f'python serve.py {default}.quicmodel example.npz\n\n포함된 모델: '+', '.join(names)+'. 출력은 입력 순서의 서비스 이름입니다. NumPy와 CPU PyTorch가 필요합니다.'
        else:
            root=TEACHER if kind=='teacher' else TEACHER.parent/'rv2_ensg3'
            for src in sorted((root/'models').glob('*.txt')):z.write(src,'models/'+src.name)
            for name in ('reference/ranker.txt','selected.json'):z.write(root/name,name)
            z.write(HERE/'pattern_counts.npz','pattern_counts.npz',compress_type=zipfile.ZIP_STORED)
            z.writestr('runtime_rerank.py',rerank_source())
            z.write(HERE/'portable_driver.py','ranked.py')
            if kind=='teacher':
                z.write(CACHE/'teacher.pt','teacher.pt')
                z.write(EXP/'2026-11-21_widehead_final/all53/tree.ubj','tree.ubj')
            else:z.write(HERE/'g3.quicmodel','g3.quicmodel',compress_type=zipfile.ZIP_STORED)
            usage='python ranked.py example.npz\n\n출력은 입력 순서의 서비스 이름입니다. NumPy 2.x, SciPy, LightGBM, CPU PyTorch가 필요합니다.'+(' 교사에는 XGBoost도 필요합니다.' if kind=='teacher' else '')
        z.writestr('사용법.txt',usage+'\n\n검증 환경: Python 3.12, NumPy 2.5.3, PyTorch 2.14.0. 재판정기는 LightGBM 4.6.0과 SciPy 1.18.1을, 교사는 XGBoost 3.4.1도 사용합니다.'+'\n\n입력 열은 schema.json을 따릅니다. s는 흐름 종료 통계입니다. 운영체제와 Python 실행환경은 패키지 크기에서 제외합니다. --output predictions.npy 옵션으로 정수 라벨을 저장합니다.\n')
    tmp.replace(dest)
    print(kind,dest.stat().st_size,flush=True)
if __name__=='__main__':
    configure(2);front()
    for k in ('students','single_student','hybrid','teacher'):bundle(k)

"""Self-contained model-state packages, output replay/parity, single-thread paired CPU timing."""
import io
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

from shared import HERE,ROOT,Q1,DATA,replay,save_json,save_csv,n_params,setup
from selection import timestamp
sys.path.insert(0,str(HERE))
from evaluate import baseline_model,COUNTS,checked_lock
from serve_compact import load as compact_load

sys.path.insert(0,str(Q1.parent))
import common as common_q1
import tree as tree_q1
from residual import WithReadout
from lowrank import LowRankPrefix
from tiny import Tiny

DEPLOY=HERE/'deployment'
TREE_KEYS=('root','feature','threshold','left','right','value')


def state_tensors(module):
    return sum(t.nelement()*t.element_size() for t in module.state_dict().values())


def student_spec(m):
    if isinstance(m,Tiny): return dict(kind="tiny",group=m.group)
    if isinstance(m,WithReadout):
        return dict(kind="residual",group=m.group,scale=m.scale,base=student_spec(m.backbone))
    if isinstance(m,LowRankPrefix):
        return dict(kind="rank",ranks=m.ranks,ipt_len=len(m.ipt_bins))
    if isinstance(m,common_q1.Prefix):
        return dict(kind="prefix",depth=len(m.encoder.cnn_ppi))
    if type(m)==common_q1.lib.Student: return dict(kind="cnn33")
    raise TypeError(type(m))


def build_student(conf):
    if conf['kind']=='tiny': return Tiny(conf['group'])
    if conf['kind']=='residual':
        obj=WithReadout(build_student(conf['base']),conf['group'])
        obj.scale=conf['scale']
        return obj
    if conf['kind']=='rank': return LowRankPrefix(conf['ranks'],conf['ipt_len'])
    if conf['kind']=='prefix': return common_q1.Prefix(20,conf['depth'])
    if conf['kind']=='cnn33': return common_q1.lib.Student(20)
    raise ValueError(conf)


def teacher_parts(teacher):
    b=teacher.old.base
    ex=b.extractor
    modules={'pub_backbone':ex.pub.backbone,'deep_backbone':ex.deep.backbone,'prior_head':ex.deep.head,
             'q1_readout':b.head,'multi_readout':teacher.head}
    s={'modules':{k:m.state_dict() for k,m in modules.items()},'coefficients':{'q1_mix':b.mix,
        'tree_mix':teacher.old.alpha,'multi_mix':teacher.alpha},'projection':ex.proj,
        'mean':teacher.mean,'std':teacher.std,
        'tree':{name:torch.from_numpy(a) for name,a in zip(TREE_KEYS,teacher.old.tree.forest.arrays)},
        'classes':common_q1.read(Q1/'data.json')['classes']}
    assert torch.equal(b.state['mean'],teacher.mean) and torch.equal(b.state['std'],teacher.std)
    neural=sum(n_params(v) for v in modules.values())
    bytes_state=sum(state_tensors(v) for v in modules.values())
    const_bytes=sum(t.numel()*t.element_size() for t in [s['mean'],s['std'],*ex.proj.values()])
    trees=s['tree']
    return s,dict(neural_parameters=neural,neural_state_bytes=bytes_state,extra_constant_tensor_bytes=const_bytes,
                  tree_count=len(trees['root']),tree_nodes=len(trees['feature']),
                  tree_array_bytes=sum(t.numel()*t.element_size() for t in trees.values()))


class PackedTeacher:
    def __init__(self,s):
        self.py_runtime=common_q1
        ex=common_q1.TemporalFeatures.__new__(common_q1.TemporalFeatures)
        ex.pub=common_q1.lib.Teacher(20).eval()
        ex.deep=common_q1.lib.Teacher(20).eval()
        ex.pub.backbone.load_state_dict(s['modules']['pub_backbone'])
        # The public random task head was not serialized and is never consulted. Use identity to remove it.
        ex.pub.head=torch.nn.Identity()
        ex.deep.backbone.load_state_dict(s['modules']['deep_backbone'])
        ex.deep.head.load_state_dict(s['modules']['prior_head'])
        ex.proj=s['projection']
        self.ex=ex
        self.mean,self.std=s['mean'],s['std']
        self.heads={k:common_q1.FeatureHead(len(self.mean),20).eval() for k in ('q1_readout','multi_readout')}
        for name,m in self.heads.items(): m.load_state_dict(s['modules'][name])
        self.coeff=s['coefficients']
        self.tree=tree_q1.Forest.__new__(tree_q1.Forest)
        self.tree.c=20
        self.tree.native=tree_q1.phase.old.load_native()
        self.tree.arrays=[s['tree'][k].numpy() for k in TREE_KEYS]

    @torch.inference_mode()
    def prob(self,x):
        qs=[]
        for i in range(0,len(x),256):
            xx=x[i:i+256]
            f,p=self.ex.extract(xx)
            norm=(torch.from_numpy(f)-self.mean)/self.std
            q1=self.heads['q1_readout'](norm).softmax(1).numpy()
            m=self.coeff['q1_mix']
            old=m*q1+(1-m)*p
            tree=common_q1.softmax(self.tree.logits(tree_q1.features(xx)))
            t=self.coeff['tree_mix']
            mixed=((1-t)*old+t*tree).astype('f4')
            a=self.coeff['multi_mix']
            qs.append((1-a)*mixed+a*self.heads['multi_readout'](norm).softmax(1).numpy())
        return np.concatenate(qs)


def load_package(path):
    pack=torch.load(path,weights_only=True,map_location='cpu')
    if pack['kind']=='teacher': return PackedTeacher(pack['state'])
    obj=build_student(pack['spec'])
    obj.load_state_dict(pack['state'])
    return obj.eval()


def raw_prob(m,x):
    if hasattr(m,'prob'): return m.prob(x)
    return m(torch.as_tensor(x,dtype=torch.float32)).softmax(1).detach().numpy()


def export(arm,seed,model):
    if arm=='teacher':
        state,info=teacher_parts(model)
        bundle=dict(kind='teacher',state=state)
    else:
        spec=student_spec(model)
        bundle=dict(kind='student',spec=spec,state=model.state_dict(),classes=common_q1.read(Q1/'data.json')['classes'])
        info=dict(neural_parameters=n_params(model),neural_state_bytes=state_tensors(model),
                  extra_constant_tensor_bytes=0,tree_count=0,tree_nodes=0,tree_array_bytes=0)
    p=DEPLOY/f'{arm}_s{seed}.pt'
    tmp=p.with_suffix('.tmp')
    torch.save(bundle,tmp)
    os.replace(tmp,p)
    info.update(package=str(p.relative_to(HERE)),package_bytes=p.stat().st_size,sha256=replay.sha(p))
    return info,load_package(p)


@torch.inference_mode()
def run():
    lock=checked_lock()
    DEPLOY.mkdir(exist_ok=True)
    with np.load(DATA/'val_202503.npz') as z:
        rng=np.random.default_rng(20261107)
        sel=rng.choice(len(z['id']),256,replace=False)
        x=z['X'][sel].astype('f4')
    all_rows=[]
    for s in (301,302):
        selected=['prefix2_winner','rank139_winner','rank227_winner','representative','tiny_representative']
        names=['teacher','prefix3','cnn33','prefix2_q1',*selected]
        source={k:baseline_model(k,s) if k in COUNTS else compact_load(s,k) for k in names}
        models,inventory={},{}
        for k,m in source.items():
            inventory[k],models[k]=export(k,s,m)
            p=raw_prob(models[k],x)
            q=raw_prob(m,x)
            assert np.isfinite(p).all()
            np.testing.assert_allclose(p,q,rtol=2e-5,atol=2e-6)
            np.testing.assert_array_equal(p.argmax(1),q.argmax(1))
            inventory[k]['probability_replay_max_abs_error']=float(np.abs(p-q).max())
            if k in COUNTS: assert inventory[k]['neural_parameters']==COUNTS[k],(k,inventory[k])
        # Round-robin shuffling prevents a consistently hot/cold model from always measuring first.
        for j in range(32):
            for k in rng.permutation(names): raw_prob(models[k],x[j:j+1])
        times={k:[] for k in names}
        batches={k:[] for k in names}
        for j in range(256):
            for k in rng.permutation(names):
                tic=time.perf_counter_ns()
                raw_prob(models[k],x[j:j+1])
                times[k].append((time.perf_counter_ns()-tic)/1e6)
        for j in range(12):
            for k in rng.permutation(names):
                tic=time.perf_counter_ns()
                raw_prob(models[k],x[:128])
                batches[k].append((time.perf_counter_ns()-tic)/1e6/128)
        for k in names:
            p50,p95=np.quantile(times[k],[.5,.95])
            bmedian=float(np.median(batches[k]))
            inv=inventory[k]
            all_rows.append(dict(arm=k,seed=s,**inv,single_p50_ms=p50,single_p95_ms=p95,
                                 batch128_median_ms_per_flow=bmedian,batch128_flows_per_s=1000/bmedian,
                                 parameter_ratio_to_teacher=inventory['teacher']['neural_parameters']/inv['neural_parameters'],
                                 package_ratio_to_teacher=inventory['teacher']['package_bytes']/inv['package_bytes'],
                                 single_p50_speedup=np.median(times['teacher'])/p50))
        save_json(DEPLOY/f'samples_s{s}.json',dict(ms_after_ppi_ready=times,batch128_ms_per_flow=batches))
    save_csv(DEPLOY/'cost.csv',all_rows)
    save_json(DEPLOY/'receipt.json',dict(utc=timestamp(),lock_sha256=replay.sha(HERE/'confirm_lock.json'),
              cost_sha256=replay.sha(DEPLOY/'cost.csv'),hardware=platform.machine(),platform=platform.platform(),
              torch=torch.__version__,numpy=np.__version__,threads=torch.get_num_threads(),nnpack=bool(torch._C._get_nnpack_enabled()),
              tree_native_loaded=bool(tree_q1.phase.old.load_native()),phase_native_loaded=tree_q1.phase._fast is not None,
              conditions="CPU-local measured from canonical ready PPI float32 through normalized scores. Warm 32, paired interleaved 256 single calls, twelve batches of 128. The model packages contain all inference arrays, fixed projections, normalization and class IDs/names; common Python runtime, model architecture code, PyTorch, numpy, scipy and available native feature/tree libraries are excluded. Model latency excludes network waiting, data collection, device power and cold loading. Shared workstation background activity during trials."))


if __name__=='__main__':
    setup()
    run()

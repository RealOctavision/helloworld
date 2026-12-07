"""Exact seven-CNN teacher with a shared tree and compact pattern counts, using project checkpoints."""
import json
import numpy as np
import torch
import xgboost as xgb
from data import DOMAIN, EXP, TEACHER, LOCK
from network import input_tensors, stats69, ContextClassifier
import core
from compact_table import Counts
from teacher_targets import Teacher, reference, expert

class CompactMemory(reference.Memory):
    def __init__(self):
        self.counts=Counts()
        self.prior=self.counts.prior
        self.tot=self.counts.tot

class OptimizedTeacher(Teacher):
    def __init__(self,threads=2):
        self.experts=expert.load_experts()
        self.memory=CompactMemory()
        self.ranker=reference.lgb.Booster(model_file=str(TEACHER/'reference/ranker.txt'))
        self.tree=xgb.Booster()
        self.tree.load_model(EXP/'2026-11-21_widehead_final/all53/tree.ubj')
        self.tree.set_param({'nthread':threads})
        self.nets=[]
        bias=[]
        cfg=json.loads((DOMAIN/'protocol.json').read_text())['base']
        wide=EXP/'2026-11-21_widehead_final/results'
        runs=[(DOMAIN/'results'/f'g{i}',True) for i in range(815,819)]
        runs.extend((wide/k,False) for k in ['all53','w816','w817'])
        original=core.GROUPS
        try:
            for folder,grouped in runs:
                core.GROUPS=grouped
                lock=json.loads((folder/'frozen.json').read_text())
                m=ContextClassifier(dict(cfg,context_scope='stats',context_seed=lock['seed'],num_class=53),'with_ipt')
                m.load_state_dict(torch.load(folder/'joint.pt',map_location='cpu',weights_only=True))
                self.nets.append(m.eval())
                bias.append(np.array(lock['bias']))
        finally:
            core.GROUPS=original
        self.bias=np.mean(bias,axis=0)
        self.classes=LOCK['labels']

    @torch.inference_mode()
    def predict(self,x,s,h,e,t):
        tx,ts,*_=input_tensors(x,s,h,e,t)
        f=stats69(ts)
        tree=self.tree.inplace_predict(f.numpy(),predict_type='margin')
        n=sum(m(tx,f).numpy().astype('f8') for m in self.nets)/len(self.nets)
        group=np.searchsorted([8,16,29],(x[:,1]!=0).sum(1))
        z=(.75*n+.25*tree+self.bias[group]).astype('f4')
        return super().predict(x,s,h,e,t,z)

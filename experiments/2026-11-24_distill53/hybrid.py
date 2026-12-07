"""High-accuracy option: rerank the three-CNN compressed backbone with the locked v2 rule."""
import json
import numpy as np
import torch
from data import HERE, CACHE, TEACHER, FlowSet, dump
from teacher_targets import expert,reference
from compact_table import Counts
from serve import Classifier
ROOT=TEACHER.parent/'rv2_ensg3'

class SharedMemory(reference.Memory):
    def __init__(self):
        self.counts=Counts()
        self.prior=self.counts.prior
        self.tot=self.counts.tot

class ThreeReranker:
    def __init__(self,root=ROOT):
        self.config=json.loads((root/'selected.json').read_text())
        self.experts=[expert.lgb.Booster(model_file=str(root/'models'/f'{i:02}.txt')) for i in range(53)]
        self.ranker=expert.lgb.Booster(model_file=str(root/'reference/ranker.txt'))
        self.memory=SharedMemory()

    def predict(self,x,s,h,e,t,z):
        source=expert.Inputs(x,s,z,visible=(h,e,t))
        opt=self.config['choice']
        delta=opt['class_weight']*expert.corrections(source,self.experts)
        delta+=opt['reference_weight']*reference.mem_delta(source,self.memory,self.ranker)
        return expert.decide(source,delta,(1.,opt['utility']),self.config['base'])

class Hybrid:
    def __init__(self):
        self.student=Classifier(HERE/'g3.quicmodel')
        self.rerank=ThreeReranker()
        self.classes=self.student.classes

    @torch.inference_mode()
    def predict(self,x,s,h,e,t,batch_size=512):
        if not len(x): return self.student.predict(x,s,h,e,t,batch_size)
        raw=self.student.base_scores(x,s,h,e,t,batch_size)
        return self.rerank.predict(x,s,h,e,t,raw)

def validate():
    r=ThreeReranker();data=FlowSet('valid')
    base=np.load(CACHE/'valid_g3.npy',mmap_mode='r')
    out=[]
    for b in np.array_split(np.arange(len(base)),48):out.append(r.predict(*data.batch(b),base[b]))
    res=expert.metric(data.y,np.concatenate(out))
    dump(HERE/'hybrid_selection.json',dict(rows=len(base),macro_f1=res['macro_f1'],accuracy=res['accuracy']))
    print(res['macro_f1'])
if __name__=='__main__':validate()

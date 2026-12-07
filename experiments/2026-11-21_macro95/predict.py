"""Apply the fitted 53-class model to PPI (N,3,30) and raw flow stats (N,37)."""
import argparse
import json
import sys

import lightgbm as lgb
import numpy as np

from train import EXPERIMENTS, HERE, Inputs, corrections, decide, load_experts
from reference import Memory, ROOT, mem_delta

sys.path.insert(0, str(EXPERIMENTS/'2026-11-19_app_classifier'))
from models import Predictor, setup, teacher_scores


class ServiceClassifier:
    def __init__(self):
        self.lock = json.loads((HERE/'selected.json').read_text())
        self.config = self.lock['choice']
        setup(3)
        self.base = Predictor('whole_flow_with_ipt', version='new')
        self.experts = load_experts() if self.config['class_weight'] else None
        self.memory = Memory() if self.config['reference_weight'] else None
        self.ranker = lgb.Booster(model_file=str(ROOT/'ranker.txt')) if self.memory is not None else None

    def predict(self, ppi, stats):
        if ppi.shape != (len(ppi),3,30) or stats.shape != (len(ppi),37):
            raise ValueError('Expected PPI (N,3,30) and whole-flow statistics (N,37)')
        out = np.empty(len(ppi),'u1')
        for lo in range(0,len(ppi),512):
            sl = slice(lo,lo+512)
            x = np.asarray(ppi[sl], dtype='f4')
            s = np.asarray(stats[sl], dtype='f4')
            if not np.isfinite(x).all() or not np.isfinite(s).all() or np.any(s < 0):
                raise ValueError('Expected finite packet inputs and nonnegative flow statistics')
            if not np.isin(x[:,1], (-1,0,1)).all() or np.any((x[:,2]<0)|(x[:,2]>1500)|(np.floor(x[:,2])!=x[:,2])):
                raise ValueError('Expected canonical packet directions and integer sizes up to 1500 bytes')
            if np.any((x[:,0]<0)|(x[:,0]>65000)):
                raise ValueError('Expected canonical interpacket times in milliseconds, 0 to 65000')
            inputs = Inputs(x,s,teacher_scores(self.base,x,s))
            a = corrections(inputs,self.experts) if self.experts is not None else 0.
            b = mem_delta(inputs,self.memory,self.ranker) if self.memory is not None else 0.
            d = self.config['class_weight']*a + self.config['reference_weight']*b
            out[sl] = decide(inputs,d,(1.,self.config['utility']),self.lock['base'])
        return out


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('ppi','stats','output'):
        parser.add_argument(name)
    args=parser.parse_args()
    y=ServiceClassifier().predict(np.load(args.ppi,mmap_mode='r'),np.load(args.stats,mmap_mode='r'))
    np.save(args.output,y)

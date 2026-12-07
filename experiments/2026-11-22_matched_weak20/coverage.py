"""Measure the correctable errors and a class-wise optimistic upper bound."""
import numpy as np

from common import Data, LABELS, confusion, dump, scores, table
from evaluate import gates, load_json, model_records

def main():
    p=load_json('protocol.json')
    records=model_records()
    rows=[]; summary={}
    for part in ('test','blind'):
        d=Data(part); y=d.y; base=d.top[:,0]
        top=d.top.astype('i2')
        codes=53*np.minimum(top[:,:1],top[:,1:])+np.maximum(top[:,:1],top[:,1:])
        summary[part]={}
        for cohort,weak in p['cohorts'].items():
            edges=[tuple(e) for e in p['edges'][cohort]]
            result={}
            for rank in (2,6):
                gate=gates(codes,edges,records,rank)
                hit=((d.top[:,1:rank]==y[:,None])&gate).any(1)
                sup=np.bincount(y,minlength=53)
                tp_max=np.bincount(y[(base==y)|hit],minlength=53)
                fp_min=np.bincount(base[(base!=y)&~gate.any(1)],minlength=53)
                max_f1=2*tp_max/(sup+tp_max+fp_min)
                result[str(rank)]=dict(reachable=int(hit.sum()),repair_all_macro=float(scores(confusion(y,np.where(hit,y,base))).mean()),
                                       optimistic_upper_macro=float(max_f1.mean()))
                for c in weak:
                    rows.append(dict(split=part,cohort=cohort,candidates=rank,service=LABELS[c],
                                     baseline_missed=int(((base!=y)&(y==c)).sum()),reachable_missed=int(tp_max[c]-((base==y)&(y==c)).sum())))
            summary[part][cohort]=result
    dump('coverage.json',summary);table('coverage_by_target.csv',rows)

if __name__=='__main__':
    main()

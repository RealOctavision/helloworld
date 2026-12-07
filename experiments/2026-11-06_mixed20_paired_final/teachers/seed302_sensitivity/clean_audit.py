"""Secondary sensitivity after predeclared official and common comparisons.

Remove exact canonical PPI or ID overlaps with either expanded teacher's
fitting/selection archive, using the already verified 301 selection sources
(which are also the 302 selection archives).
"""
import csv
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

HERE=Path(__file__).resolve().parent
PRIMARY=HERE.parent.parent
sys.path.insert(0,str(PRIMARY/'review'))
import audit_expanded_exposure as audit


def main():
    expanded_fit = [audit.FIRST/'fit_302.npz',audit.REPLAY/'recent_302.npz']
    expanded_fit += [audit.REPLAY/f'history_{m}.npz' for m in [202406,202408,202410]]
    refs=audit.refs(expanded_fit)
    output=[]
    for month in (202504,202505):
        with np.load(audit.PREP/f'evaluation_{month}.npz') as raw:
            x,y,ids=raw['X'],raw['y'],raw['id']
        with np.load(PRIMARY/'review/heldout_overlap_masks.npz') as audit301:
            assert np.array_equal(ids,audit301[f'full_{month}__id'])
            dirty=audit301[f'full_{month}__teacher_fit']|audit301[f'full_{month}__teacher_select']
        b302=audit.count_overlap('full','teacher302_fit',False,refs,ids,x,y,[],{})
        with np.load(HERE/'evaluation'/f'expanded_full_{month}.npz') as official:
            assert np.array_equal(ids,official['id']) and np.array_equal(y,official['y'])
            common=official['common']
        clean = common & ~(dirty | b302)
        for seed in range(201,206):
            pred_old=np.load(PRIMARY/'evaluation/predictions'/f'B_oldKD_s{seed}_{month}.npy')
            pred_301=np.load(PRIMARY/'evaluation/predictions'/f'B_newKD_s{seed}_{month}.npy')
            pred_302=np.load(HERE/'predictions'/f'B_newKD_s{seed}_{month}.npy')
            values=[100*f1_score(y[clean],a[clean],labels=range(20),average='macro',zero_division=0)
                    for a in [pred_old,pred_301,pred_302]]
            output.append(dict(month=month,seed=seed,full_fit_302_overlap=int(b302.sum()),
                common_n=int(common.sum()),clean_n=int(clean.sum()),old_f1=values[0],teacher301_f1=values[1],
                teacher302_f1=values[2],delta302_old=values[2]-values[0],delta302_301=values[2]-values[1]))
    with (HERE/'clean_scores.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(output[0]));writer.writeheader();writer.writerows(output)
    print('Common rows free of exact fit/selection duplicates in either published teacher',
          [(m,next(r['clean_n'] for r in output if r['month']==m)) for m in (202504,202505)])


if __name__=='__main__':
    main()

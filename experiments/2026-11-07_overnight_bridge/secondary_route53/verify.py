"""Independent scorer for the deployed cutoffs, all month/seed/threshold cells, and random routing budgets."""
import csv
import json
from collections import defaultdict
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from cutoffs import HERE, DATA, SEEDS, BUDGETS, TEACHER, STUDENT, write, sha

def main():
    plan=json.loads((HERE/'cutoffs.json').read_text())
    ev=json.loads((HERE/'evaluation.json').read_text())
    reps=list(csv.DictReader((HERE/'scores.csv').open()))
    assert ev['cutoffs_sha256']==sha(HERE/'cutoffs.json')
    for name,h in ev['outputs'].items(): assert sha(HERE/name)==h
    max_delta=defaultdict(float)
    checked=0
    for seed in SEEDS:
        xy=[]
        for pop in ['val202409','val202411']:
            with np.load(DATA/f'{pop}.npz') as z, np.load(DATA/f'{pop}_{seed}.npz') as q:
                cs=np.sort(q[STUDENT],axis=1); xy.append((cs[:,-1]-cs[:,-2],z['weight']))
        for b in BUDGETS:
            th=plan['cutoffs'][str(seed)][str(b)]
            below=np.mean([np.average(x<th,weights=w) for x,w in xy])
            take=np.mean([np.average(x<=th,weights=w) for x,w in xy])
            assert below < b/100 <= take
        for pop in ('xs_202504','xs_202505','fresh_s_may'):
            with np.load(DATA/f'{pop}.npz') as z, np.load(DATA/f'{pop}_{seed}.npz') as q:
                y=z['y'];w=z['weight'];s=q[STUDENT];t=q[TEACHER]
            wt_uniform=w/np.bincount(y,weights=w)[y]
            diff=np.sort(s,axis=1)[:,-2:]
            for b in (0,*BUDGETS,100):
                ask=diff[:,1]-diff[:,0]<=plan['cutoffs'][str(seed)].get(str(b),-1e9 if b==0 else 1e9)
                guess=np.where(ask,t.argmax(1),s.argmax(1))
                matching=[r for r in reps if r['population']==pop and r['seed']==str(seed) and r['nominal']==str(b)]
                ref=next(r for r in matching if r['policy']=='margin')
                for row in matching:
                    if row['policy'].startswith('count_matched'):assert int(float(row['call_count']))==ask.sum()
                    if row['policy']=='mass_matched_expectation':assert abs(float(row['weighted_call_pct'])-100*np.average(ask,weights=w))<1e-8
                vals={'natural':100*f1_score(y,guess,average='macro',sample_weight=w),'uniform':100*f1_score(y,guess,average='macro',sample_weight=wt_uniform),
                      'accuracy':100*accuracy_score(y,guess,sample_weight=w),'weighted_call_pct':100*np.average(ask,weights=w),
                      'H_FP_per_100k':1e5*w[(y!=15)&(guess==15)].sum()/w.sum()}
                for k,v in vals.items():max_delta[k]=max(max_delta[k],abs(float(ref[k])-v))
                checked+=1
    assert max(max_delta.values()) < 1e-7
    write(HERE/'verification.json',dict(verified=checked,quantile_bracket_all_cells=True,matched_counts_and_mass=True,
          max_abs_differences=max_delta,code=sha(HERE/'verify.py'),frozen=ev['cutoffs_sha256'],evaluation=sha(HERE/'evaluation.json')))

if __name__=='__main__':main()

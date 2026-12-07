"""Rescore, without selecting new models, all protected routes on source-overlap screened rows."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
sys.path.insert(0,str(D/'secondary_route53'))
from assess import score
CELLS = ('val202409','val202411','xs_202504','xs_202505','fresh_s_may')
METRICS = ('natural','uniform','accuracy','H_recall','H_precision')
C=53


def sha(p):
    with p.open('rb') as stream: return hashlib.file_digest(stream,'sha256').hexdigest()


def measure(y, p, w):
    cm = np.bincount(C*y+p,weights=w,minlength=C*C).reshape(1,C,C)
    vals = score(cm)
    out = {k:float(vals[k][0]) for k in METRICS}
    matrix = cm[0]
    true,den = matrix.sum(1),matrix.sum(0)+matrix.sum(1)
    present = true>0
    normalized = np.divide(matrix,true[:,None],out=np.zeros_like(matrix),where=true[:,None]>0)
    out['supported_natural'] = float((200*matrix.diagonal()[present]/den[present]).mean())
    out['supported_uniform'] = float((200*normalized.diagonal()[present]/(1+normalized.sum(0)[present])).mean())
    return out


def main():
    allrows = []
    receipt = json.loads((HERE/'exposure_manifest.json').read_text())
    for pop in CELLS:
        mask_path = HERE/f'{pop}_exposure.npz'
        assert receipt['panels'][pop]['mask_sha']==sha(mask_path)
        with np.load(mask_path) as z:
            ids = z['id']
            common = z['common_keep']
            known = z['known_keep']
            ng = {seed:~z[f'nongoogle13_{seed-200}_known'] for seed in (501,502)}
        for seed in (501,502):
            path = HERE.parent/'predictions'/f'{pop}_{seed}.npz'
            stage = 'dev' if pop.startswith('val') else 'test'
            source = json.loads((HERE.parent/f'bindings_{stage}.json').read_text())
            assert source['panels'][f'{pop}_{seed}']['output'] == sha(path)
            with np.load(path) as p:
                np.testing.assert_array_equal(ids,p['id'])
                y = p['y'].astype('i8')
                weight = p['weight'].astype('f8')
                for role in ('student','teacher'):
                    base = p[f'{role}_base'].astype('i8')
                    for scope in ('google','nongoogle','both'):
                        for mode in ('blend','hard'):
                            q = p[f'{role}__{scope}__{mode}__guard'].astype('i8')
                            np.testing.assert_array_equal(q==15,base==15)
                            splits = {'full':np.ones(len(ids),bool),'all_expert_known':known,
                                      'all_expert_broad':common}
                            if scope=='nongoogle':
                                splits['own_seed_nongoogle_known'] = ng[seed]
                            for mask,keep in splits.items():
                                baseq = measure(y[keep],base[keep],weight[keep])
                                changed = measure(y[keep],q[keep],weight[keep])
                                delta = {f'delta_{k}':changed[k]-baseq[k] for k in changed}
                                valid = all(np.isfinite(delta[f'delta_{k}']) for k in METRICS)
                                passed = (delta['delta_natural']>0 and delta['delta_uniform']>=-.30-1e-9 and delta['delta_H_recall']>=-1e-9 and delta['delta_H_precision']>=-1e-9)
                                allrows.append(dict(pop=pop,seed=seed,role=role,scope=scope,mode=mode,mask=mask,
                                                    remaining=int(keep.sum()),removed=int((~keep).sum()),
                                                    removed_mass_pct=100*(weight[~keep].sum()/weight.sum()),
                                                    **delta,supported=int((np.bincount(y[keep],minlength=C)>0).sum()), cell_gate_ok=bool(passed) if valid else None,
                                                    base_natural=baseq['natural'],base_uniform=baseq['uniform'],
                                                    route_natural=changed['natural'],route_uniform=changed['uniform']))
    out = HERE/'sensitivity.csv'
    with out.open('w',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=allrows[0]);writer.writeheader();writer.writerows(allrows)
    grouped = {}
    for r in allrows:
        if r['pop'].startswith('val'):
            key = '__'.join(r[k] for k in ('role','scope','mode','mask'))
            grouped.setdefault(key,[]).append(r['cell_gate_ok'])
    assert all(len(cells)==4 for cells in grouped.values())
    (HERE/'sensitivity_gate.json').write_text(json.dumps({k:{'passed':sum(x is True for x in v),'failed':sum(x is False for x in v),'undefined':sum(x is None for x in v)} for k,v in grouped.items()},indent=2)+'\n')
    for r in allrows:
        if r['scope']=='nongoogle' and r['role']=='student' and r['mode']=='blend':
            print(r['pop'],r['seed'],r['mask'],r['remaining'],r['delta_natural'],r['delta_uniform'],r['cell_gate_ok'])


if __name__=='__main__':
    main()

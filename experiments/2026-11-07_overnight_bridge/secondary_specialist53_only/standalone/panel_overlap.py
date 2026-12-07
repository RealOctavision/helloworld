"""Post-hoc provenance sensitivity for exactly the preregistered A/B weights and panels."""
import importlib.util
import csv
from train import *

def run():
    prep=ROOT/'experiments/2026-10-30_midterm_restart/data.py'
    spec=importlib.util.spec_from_file_location('source_format',prep)
    fmt=importlib.util.module_from_spec(spec);spec.loader.exec_module(fmt)
    manifest=read(STUDY/'cost/exposure_manifest.json')
    assert sha(prep)==manifest['canonical_source']
    with np.load(HERE/'inputs.npz') as src:
        ids=src['id'];keys=fmt.exact_keys(fmt.canonical(src['X']))
    out=[]
    def f(y,w,h):
        cm=np.bincount(y.astype('i8')*53+h,weights=w,minlength=53**2).reshape(53,53)
        assert np.all(cm.sum(1)>0)
        u=cm/cm.sum(1,keepdims=True)
        return np.array([100*np.mean(2*cm.diagonal()/(cm.sum(0)+cm.sum(1))),100*np.mean(2*u.diagonal()/(u.sum(0)+u.sum(1))),100*cm[15,15]/cm[15].sum()])
    for pop in ('val202409','val202411','xs_202504','xs_202505','fresh_s_may'):
        pf=D/f'errors/hangouts53/data/{pop}.npz';mf=STUDY/f'cost/{pop}_exposure.npz'
        assert sha(pf)==manifest['panels'][pop]['data_sha'] and sha(mf)==manifest['panels'][pop]['mask_sha']
        with np.load(pf) as panel,np.load(mf) as flags:
            np.testing.assert_array_equal(panel['id'],flags['id'])
            pk=fmt.exact_keys(fmt.canonical(panel['X']));pi=panel['id'];w=panel['weight'];y=panel['y']
            overlap_id=np.isin(pi,ids);overlap_p=fmt.contains(pk,keys)
            for seed in (501,502):
                with np.load(HERE/f'predictions/{pop}_{seed}.npz') as r:
                    np.testing.assert_array_equal(r['id'],pi)
                    mask=~(overlap_id|overlap_p|flags[f'nongoogle13_{seed-200}_known'])
                    val=f(y[mask],w[mask],r['special'][mask])-f(y[mask],w[mask],r['self'][mask])
                    out.append(dict(pop=pop,seed=seed,original_n=len(pi),removed_direct_id=int(overlap_id.sum()),
                       removed_direct_ppi=int(overlap_p.sum()),expert_fit_or_select=int(flags[f'nongoogle13_{seed-200}_known'].sum()),
                       excluded_union=int((~mask).sum()),retained=int(mask.sum()),natural_B_minus_A_pp=val[0],uniform_B_minus_A_pp=val[1],
                       H_recall_B_minus_A_pp=val[2],gate_when_dev=bool(val[0]>0 and val[1]>=0 and val[2]>=0) if pop.startswith('val') else ''))
    with (HERE/'panel_overlap.csv').open('w',newline='') as ff:
        g=csv.DictWriter(ff,fieldnames=list(out[0]));g.writeheader();g.writerows(out)
if __name__=='__main__':run()

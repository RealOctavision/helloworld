"""Lock each validation decision before the current study's test predictions."""
import numpy as np
import paired as p

def go():
    lock=p.freeze_design()
    choices={}
    for name in p.NAMES:
        pairs={s:p.core.read(p.HERE/f'{name}_{s}.json') for s in p.SEEDS}
        for row in pairs.values():
            assert row['design']==lock
        options=[]
        comparisons={}
        for arm in ['ce','fusion']:
            diff=[]
            for s,row in pairs.items():
                for m,v in row['arms'][arm]['validation'].items():
                    replay=row['arms']['march']['validation'][m]
                    old=row['arms']['march']['old_replay'][m]['archived']
                    # Pass against both historical and replayed reference scores.
                    diff.append({k:v[k]-max(replay[k],old[k]) for k in ['natural','uniform']})
            dn=min(r['natural'] for r in diff)
            du=min(r['uniform'] for r in diff)
            ok=dn>=-1e-12 and du>=-.003-1e-12
            comparisons[arm]=dict(cells=diff,min_natural=dn,min_uniform=du,passed=ok)
            if ok:options.append((dn,np.mean([r['natural'] for r in diff]),arm))
        selected=max(options)[2] if options else 'archived'
        choices[name]=dict(selected=selected, comparisons=comparisons)
    rec=dict(design=lock,choices=choices,models={f'{n}_{s}':p.core.sha(p.HERE/f'{n}_{s}.json') for n in p.NAMES for s in p.SEEDS},
             code=p.core.sha(__file__))
    p.receipt('selection.json',rec)
    print({k:v['selected'] for k,v in choices.items()},flush=True)

if __name__=='__main__':go()

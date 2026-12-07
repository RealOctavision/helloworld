"""Lock additional matched controls then evaluate their predeclared populations."""
from pathlib import Path
import sys
import numpy as np
import torch
import study
from study import HERE,p,StudentFamily,confirm
from confirm_readout import samples

def select():
    choices={}
    basechoices=p.core.read(p.HERE/'selection.json')['choices']
    for name in p.NAMES:
        choices[name]={}
        best=[]
        for arm in ('stats_KL','ppi_DKD','stats_DKD'):
            dnatural=[];duniform=[]
            for seed in p.SEEDS:
                new=p.core.read(HERE/f'{name}_{seed}.json')[arm]['validation']
                orig=p.core.read(p.HERE/f'{name}_{seed}.json')['arms']
                for m,v in new.items():
                    old=orig['march']['old_replay'][m]['archived']
                    earlier=basechoices[name]['selected']
                    ref=old if earlier=='archived' else orig[earlier]['validation'][m]
                    dnatural.append(v['natural']-max(old['natural'],ref['natural']))
                    duniform.append(v['uniform']-max(old['uniform'],ref['uniform']))
            gate=min(dnatural)>0 and min(duniform)>=-.003-1e-12
            choices[name][arm]=dict(delta_natural=dnatural,delta_uniform=duniform,passed=gate)
            if gate:best.append((min(dnatural),np.mean(dnatural),arm))
        winner=sorted(best,key=lambda t:(-t[0],-t[1],t[2]))[0][2] if best else basechoices[name]['selected']
        choices[name]['selected']=winner
    p.receipt('privileged/selected.json',dict(choices=choices,design=p.core.sha(HERE/'design.json'),
            reports={f'{n}_{s}':p.core.sha(HERE/f'{n}_{s}.json') for n in p.NAMES for s in p.SEEDS},script=p.core.sha(__file__)))

def attach(family,seed):
    name=family.name
    for arm,record in p.core.read(HERE/f'{name}_{seed}.json').items():
        file=HERE/record['file']
        assert p.core.sha(file)==record['sha256']
        state=torch.load(file,map_location='cpu',weights_only=True)
        head=p.original.PatternReadout(name,len(state['mean'])).eval()
        head.load_state_dict(state['model'])
        family.heads[arm]=(head,state['mean'],state['std'])

def evaluate():
    p.core.setup(1)
    select()
    scores=[];services=[]
    pred_dir=HERE/'predictions'
    pred_dir.mkdir(exist_ok=True)
    for pop in ['xs_202504','xs_202505','fresh_s_may']:
        d=samples(pop)
        for seed in p.SEEDS:
            file=pred_dir/f'{pop}_{seed}.npz'
            lock=p.core.sha(HERE/'selected.json')
            if not file.exists():
                values={}
                for name in p.NAMES:
                    family=StudentFamily(name,seed)
                    attach(family,seed)
                    out=family.predict(d['X'],study.ARMS)
                    family.close()
                    for arm,v in out.items():
                        assert np.isfinite(v).all()
                        values[name+'_'+arm]=v.argmax(1).astype('i2')
                temp=file.with_suffix('.tmp')
                with temp.open('wb') as f:np.savez_compressed(f,id=d['id'],lock=lock,**values)
                temp.replace(file)
            with np.load(file) as z:
                assert str(z['lock'])==lock and np.array_equal(z['id'],d['id'])
                for label in z.files:
                    if label in ('lock','id'):continue
                    cell,svc=confirm.metrics(d['y'],z[label],d['weight'])
                    key=dict(population=pop,seed=seed,model=label)
                    scores.append({**key,**cell});services.extend([{**key,**r} for r in svc])
            print('scored',pop,seed,flush=True)
    confirm.write_csv(HERE/'scores.csv',scores)
    confirm.write_csv(HERE/'services.csv',services)
    p.receipt('privileged/complete.json',dict(selection=p.core.sha(HERE/'selected.json'),scored=len(scores),
                scores=p.core.sha(HERE/'scores.csv'),predictions={f.name:p.core.sha(f) for f in pred_dir.glob('*.npz')}))
if __name__=='__main__':evaluate()

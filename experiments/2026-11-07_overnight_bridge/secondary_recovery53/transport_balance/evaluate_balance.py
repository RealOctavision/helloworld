"""Read historical validation before the historical test, recording all states and decisions."""
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import evaluate as base
from decisions import decision

ARMS = ('teacher', *base.ARMS, 'rank_weighted', 'full_weighted')
RULES = ('raw', 'strict', 'relaxed')
H = base.confirm.HANG


def weighted_api():
    spec = base.importlib.util.spec_from_file_location('recovery_weighted_training', HERE/'fit_balance.py')
    mod = base.importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@torch.inference_mode()
def probabilities(net, x):
    net.eval()
    parts = []
    for i in range(0, len(x), 256):
        data = torch.as_tensor(np.ascontiguousarray(x[i:i+256],dtype='f4'))
        parts.append(net(data).softmax(1).cpu().numpy())
    return np.concatenate(parts)


def apply(prob, arm, cfg):
    assert prob.ndim == 2 and prob.shape[1] == 53 and np.all(np.isfinite(prob))
    np.testing.assert_allclose(prob.sum(1), 1, rtol=1e-4,atol=2e-6)
    ref = base.T if arm == 'teacher' else base.S
    res = {arm+'__raw':prob.argmax(1).astype('i2')}
    raw_h = res[arm+'__raw'] == H
    log = np.log(prob.astype('f8').clip(1e-30))
    for rule in RULES[1:]:
        settings=cfg['selection'][ref][rule]
        assert settings['preserve'] and settings['t'] == (.35 if rule == 'relaxed' else (.2 if ref == base.T else .1))
        pred=decision(log, np.asarray(cfg['prior']),settings['t'],True).astype('i2')
        np.testing.assert_array_equal(pred==H, raw_h)
        res[arm+'__'+rule] = pred
    return res


def make_gate(scores):
    raw={(r['population'],r['seed'],r['model']):r for r in scores if r['rule']=='raw'}
    checks=[]
    for arch in ('rank','full'):
        for contrast, origin in [('match_800',arch+'_kd'),('protect_archived','original')]:
            for pop in base.PANELS[:2]:
                for seed in base.SEEDS:
                    a=raw[pop,seed,arch+'_weighted'];b=raw[pop,seed,origin]
                    n=100*(a['natural']-b['natural']);u=100*(a['uniform']-b['uniform'])
                    checks.append(dict(architecture=arch,comparison=contrast,pop=pop,seed=seed,natural_pp=n,uniform_pp=u,
                                       hang_precision_pp=100*(a['hang_precision']-b['hang_precision']),hang_recall_pp=100*(a['hang_recall']-b['hang_recall']),
                                       passed=bool(n>0 and u>=-.3)))
    report = {arch:{kind:all(r['passed'] for r in checks if (r['architecture'],r['comparison'])==(arch,kind))
                    for kind in ('match_800','protect_archived')} for arch in ('rank','full')}
    base.dump(HERE/'development_gate.json', dict(criteria='raw natural delta >0 and uniform delta >= -0.3 pp in each of 2 seeds x 2 development months',
                                                 all_raw_cells=checks,results=report,selection_changed=False))
    print('historical dev gate written',report,flush=True)


def main():
    base.p.core.setup(1)
    parent=base.read(base.HERE/'evaluation.json')
    fit=base.fit_lock()
    assert fit==parent['fit']
    weighted_fit={str(s):base.sha(HERE/f'seed_{s}.json') for s in base.SEEDS}
    api=base.load_model_api();wt=weighted_api()
    cfg_file=base.STUDY/'decision/selection.json';cfg=base.read(cfg_file)
    cfg_sha=base.checked(cfg_file,base.read(base.STUDY/'complete.json')['decision_lock'])
    result=dict(fit=fit,weighted_fit=weighted_fit,panels=base.PANELS,arms=ARMS,decisions=RULES,
                decision_lock=cfg_sha,implementation=base.sha(Path(__file__)),sources={})
    scores=[];services=[]
    out=HERE/'predictions';out.mkdir(exist_ok=True)
    for j,pop in enumerate(base.PANELS):
        if j==2:make_gate(scores)
        d,data_hash=base.inputs(pop)
        for seed in base.SEEDS:
            iddata=d['id'];dfile=base.DATA/f'{pop}_{seed}.npz'
            qsha=base.sha(dfile)
            if pop.startswith('val'):
                assert qsha==base.read(base.ROUTING/'cutoffs.json')['files'][dfile.name]
            else:
                assert qsha==base.read(base.ROUTING/'evaluation.json')['populations'][pop]['scores'][str(seed)]['prob']
            prev=base.HERE/f'predictions/{pop}_{seed}.npz'
            oldsha=base.checked(prev,parent['outcomes'][prev.name]['prediction'])
            bind=dict(fit=weighted_fit[str(seed)],base_fit=fit[str(seed)],source=data_hash,calibration=cfg_sha,parent_pred=oldsha,old_probability=qsha)
            dest=out/prev.name
            if not dest.exists():
                labels={}
                with np.load(dfile) as frozen:
                    np.testing.assert_array_equal(frozen['id'],iddata)
                    for name,old in [('teacher',base.T),('original',base.S)]:
                        labels.update(apply(frozen[old],name,cfg))
                for name in ARMS[2:]:
                    model=wt.load_weighted(seed,name) if name.endswith('_weighted') else api.load_variant(seed,name)
                    labels.update(apply(probabilities(model,d['X']),name,cfg))
                    del model
                tmp=dest.with_suffix('.tmp')
                with tmp.open('wb') as f:np.savez_compressed(f,id=iddata,**bind,**labels)
                tmp.replace(dest)
            with np.load(dest) as z,np.load(prev) as orig:
                np.testing.assert_array_equal(z['id'],iddata);np.testing.assert_array_equal(orig['id'],iddata)
                assert all(str(z[k])==val for k,val in bind.items())
                for name in ('teacher',*base.ARMS):np.testing.assert_array_equal(z[name+'__raw'],orig[name])
                if not pop.startswith('val'):
                    af=base.STUDY/f'predictions/{pop}_{seed}.npz'
                    base.checked(af,base.read(base.STUDY/'complete.json')['predictions'][af.name])
                    with np.load(af) as arc:
                        np.testing.assert_array_equal(arc['id'],iddata)
                        for name,old in [('teacher',base.T),('original',base.S)]:
                            for rule in RULES:np.testing.assert_array_equal(z[name+'__'+rule],arc[old+('' if rule=='raw' else '__'+rule)])
                for name in ARMS:
                    for rule in RULES:
                        pred=z[name+'__'+rule]
                        np.testing.assert_array_equal(pred==H,z[name+'__raw']==H)
                        stats,sv=base.confirm.metrics(d['y'],pred,d['weight'])
                        key=dict(population=pop,seed=seed,model=name,rule=rule)
                        scores.append({**key,**stats});services += [{**key,**r} for r in sv]
            result['sources'][dest.name]={**bind,'labels':base.sha(dest),'rows':len(iddata)}
            print(pop,seed,'verified',len(iddata),'flows x',len(ARMS)*len(RULES),'arms/rules',flush=True)
    base.confirm.write_csv(HERE/'scores.csv',scores)
    base.confirm.write_csv(HERE/'services.csv',services)
    result['outputs']={f:base.sha(HERE/f) for f in ('scores.csv','services.csv','development_gate.json')}
    base.dump(HERE/'evaluation.json',result)


if __name__ == '__main__':
    if '--wait' in sys.argv:
        while not all((HERE/f'seed_{s}.json').is_file() for s in base.SEEDS):
            time.sleep(15)
    main()

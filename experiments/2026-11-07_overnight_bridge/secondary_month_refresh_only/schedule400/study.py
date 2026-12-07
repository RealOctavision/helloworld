"""Order, query and score the three equal-cost timing policies in separate processes."""
from pathlib import Path
import sys
import hashlib
import tables
import numpy as np

HERE = Path(__file__).resolve().parent
PREV = HERE.parent
sys.path.insert(0,str(PREV))
import common as c
from score import decide, point

SALTS=(91103,92207,93313,94421,95527)
POLICIES=('front','weekly','late')
NAMES=c.read(c.ROOT/'side_experiments/2026-11-05_all_services/inventory.json')['classes']
assert NAMES[c.H]=='google-hangouts'


def write(name,obj):
    c.dump(HERE/name,obj)


def csv(name, rows):
    c.csv_write(HERE/name,rows)


def inventory():
    p=c.ROOT/'side_experiments/2026-11-05_all_services/inventory.json'
    inv=c.read(p)
    assert inv['source']==str(c.SOURCE.relative_to(c.ROOT))
    return inv


def order():
    assert not (HERE/'order.json').exists()
    digest=c.sha(c.SOURCE)
    assert digest==inventory()['source_sha256']
    sources={n:c.sha(PREV/n) for n in ('common.py','score.py','completion.json')}
    begin=c.start(202504)
    start=begin.timestamp()
    names=[];rows=[];ids=[];starts=[];ends=[];weekly=[];calendar=[]
    with tables.open_file(c.SOURCE,'r') as h:
        for di in range(-1,30):
            date=begin+c.timedelta(days=di)
            node=getattr(h.root.flows,date.strftime('D%Y%m%d'))
            first=node.read(field='TIME_FIRST');last=node.read(field='TIME_LAST')
            week=np.floor((first-start)/(7*86400)).astype('i4')
            fweek=np.floor((last-start)/(7*86400)).astype('i4')
            good=np.isfinite(first)&np.isfinite(last)&(last>=first)&(week>=0)&(week<4)
            eligible=np.flatnonzero(good&(week==fweek))
            if di in (-1,29):assert not len(eligible)
            calendar.append(dict(node=node.name,on_time=len(eligible),cross_week=int((good&(week!=fweek)).sum())))
            if not len(eligible):continue
            weekly.append(week[eligible]);names.append(np.repeat(int(node.name[1:]),len(eligible)))
            rows.append(eligible);ids.append(node.read(field='ID')[eligible])
            starts.append(first[eligible]);ends.append(last[eligible])
    pool={k:np.concatenate(v) for k,v in [('week',weekly),('node',names),('row',rows),('id',ids),('first',starts),('last',ends)]}
    assert len(pool['id'])==len(np.unique(pool['id']))
    frozen={}
    for salt in SALTS:
        ranking=[]
        for w in range(4):
            ix=np.flatnonzero(pool['week']==w)
            ranking.append(ix[c.order_by_hash(pool['id'][ix],salt)[:400]])
        policies=(ranking[0],np.concatenate([r[:100] for r in ranking]),ranking[3])
        assert len(np.intersect1d(policies[0],policies[1]))==len(np.intersect1d(policies[1],policies[2]))==100
        assert not len(np.intersect1d(policies[0],policies[2]))
        for name,take in zip(POLICIES,policies):
            assert len(take)==len(np.unique(pool['id'][take]))==400
            f=HERE/f'order_{name}_{salt}.npz'
            np.savez_compressed(f,**{k:v[take] for k,v in pool.items()})
            frozen[f.name]=c.sha(f)
    write('order.json',dict(utc=c.stamp(),plan=c.sha(HERE/'PLAN.md'),script=c.sha(Path(__file__)),sources=sources,
                            source=digest,week_population=np.bincount(pool['week'],minlength=4).tolist(),
                            calendar=calendar,accessed=['ID','TIME_FIRST','TIME_LAST'],ordered=frozen))


def reveal():
    locked=c.read(HERE/'order.json')
    assert locked['plan']==c.sha(HERE/'PLAN.md') and locked['script']==c.sha(Path(__file__))
    assert all(v==c.sha(PREV/k) for k,v in locked['sources'].items())
    prior=c.old_prior();items=[];files={};allsets={};allkeys={}
    rare=prior<1/53
    with tables.open_file(c.SOURCE,'r') as h:
        for salt in SALTS:
            for name in POLICIES:
                f=HERE/f'order_{name}_{salt}.npz';assert c.sha(f)==locked['ordered'][f.name]
                with np.load(f) as z:node,row,ids,week=[z[k] for k in ('node','row','id','week')]
                y=np.empty(400,'i8');keys=np.empty(400,'V16')
                for nd in np.unique(node):
                    ix=np.flatnonzero(node==nd);tab=getattr(h.root.flows,'D'+str(nd))
                    np.testing.assert_array_equal(ids[ix],tab.read_coordinates(row[ix],field='ID'))
                    y[ix]=tab.read_coordinates(row[ix],field='APP')
                    keys[ix]=c.ppi_keys(tab.read_coordinates(row[ix],field='PPI'))
                inside=(y>=0)&(y<53);counts=np.bincount(y[inside],minlength=53)
                post=(400*prior+counts)/(400+inside.sum())
                np.testing.assert_allclose(post.sum(),1)
                dest=HERE/f'paid_{name}_{salt}.npz'
                np.savez_compressed(dest,id=ids,week=week,observed=y,ppi_key=keys,counts=counts,posterior=post)
                files[dest.name]=c.sha(dest);allsets[salt,name]=ids;allkeys[salt,name]=keys
                items.append(dict(policy=name,salt=salt,spent=len(y),distinct_ids=len(np.unique(ids)),distinct_ppi=len(np.unique(keys)),
                                  outside_53=int((~inside).sum()),seen=int((counts>0).sum()),unseen=int((counts==0).sum()),
                                  rare_total=int(rare.sum()),rare_unseen=int((rare&(counts==0)).sum()),H_count=int(counts[c.H]),
                                  w1=int((week==0).sum()),w2=int((week==1).sum()),w3=int((week==2).sum()),w4=int((week==3).sum()),
                                  delta_prior_tv=float(abs(post-prior).sum()/2)))
    unique_ids=np.unique(np.concatenate(list(allsets.values())))
    previous_april=[]
    for salt in c.SAMPLES:
        with np.load(PREV/f'order_202504_{salt}.npz') as z:previous_april.extend(z['id'])
    overlap={name:len(np.intersect1d(np.concatenate([allsets[s,name] for s in SALTS]),previous_april)) for name in POLICIES}
    csv('purchases.csv',items)
    write('purchases.json',dict(utc=c.stamp(),order=c.sha(HERE/'order.json'),plan=locked['plan'],files=files,
                                table=c.sha(HERE/'purchases.csv'),within_scenario=400,draws_per_policy=5,
                                month=202504,unique_across_all_15_counterfactuals=len(unique_ids),
                                old_256_april_union_id_overlap_by_policy=overlap))


def prior_data():
    paid=c.read(HERE/'purchases.json')
    assert paid['order']==c.sha(HERE/'order.json') and paid['plan']==c.sha(HERE/'PLAN.md')
    pp={'zero':c.old_prior()};ids=[];keys=[]
    for salt in SALTS:
        for policy in POLICIES:
            f=HERE/f'paid_{policy}_{salt}.npz'
            assert c.sha(f)==paid['files'][f.name]
            with np.load(f) as z:
                pp[f'{policy}_{salt}']=z['posterior'];ids.append(z['id']);keys.append(z['ppi_key'])
    return pp, np.unique(np.concatenate(ids)),np.unique(np.concatenate(keys))


def evaluate():
    assert not (HERE/'scoring.json').exists()
    prior,paidid,paidkeys=prior_data()
    key='xs_202505';source=c.DATA/f'{key}.npz';registry=c.read(c.CERT)['populations'][key]
    prev=c.read(c.EXP/'all53/complete.json')
    assert prev['decision_lock']==c.sha(c.CONFIG)
    assert c.sha(source)==registry['data']
    cfg=c.read(c.CONFIG)['selection']
    with np.load(source) as z:
        ids=z['id']; day=z['day']; weight=z['weight'];y=z['y']
        pk=c.ppi_keys(z['X'])
        idhit=np.isin(ids,paidid);phit=np.isin(pk,paidkeys)
        take=np.flatnonzero(~(idhit|phit));raw_n=len(ids)
    out=dict(id=ids[take],day=day[take],y=y[take],w=weight[take])
    y,w=out['y'],out['w']
    dates=np.array(out['day'],dtype='datetime64[D]').astype('datetime64[M]')
    assert np.all(dates==np.datetime64('2025-05')) and len(np.unique(out['day']))==31
    assert len(np.unique(out['id']))==len(take) and len(np.unique(y))==53
    summaries=[];details=[];probs={}
    for seed in c.MODEL_SEEDS:
        f=c.DATA/f'{key}_{seed}.npz';old=c.EXP/f'all53/predictions/{key}_{seed}.npz'
        assert c.sha(f)==registry['scores'][str(seed)]['prob']
        assert c.sha(old)==prev['predictions'][old.name]
        probs[str(seed)]=dict(prob=c.sha(f),deployed_hard=c.sha(old))
        with np.load(f) as cache,np.load(old) as baseline:
            np.testing.assert_array_equal(cache['id'],ids);np.testing.assert_array_equal(baseline['id'],ids)
            for role in c.MODELS:
                q=cache[role][take];t=cfg[role]['strict']['t']
                assert cfg[role]['strict']['preserve'] and t==(.2 if role==c.MODELS[0] else .1)
                for variant,prior1 in prior.items():
                    pred=decide(q,prior1,t)
                    out[f'{role}_{seed}_{variant}']=pred
                    if variant=='zero':
                        np.testing.assert_array_equal(pred,baseline[role+'__strict'][take])
                        raw=pred;pol='zero';salt=0
                    else:
                        pol,salt=variant.split('_');salt=int(salt)
                    np.testing.assert_array_equal(pred==c.H,raw==c.H)
                    st,svc=point(y,w,pred)
                    delta=pred!=raw
                    ident=dict(policy=pol,salt=salt,model=role,seed=seed)
                    summaries.append(dict(**ident,**st,changed_n=int(delta.sum()),
                                         changed_weight_pct=float(100*w[delta].sum()/w.sum())))
                    details.extend(dict(**ident,service=name,service_index=i,**{k:float(v[i]) for k,v in svc.items()}) for i,name in enumerate(NAMES))
    dest=HERE/'outcome.npz';np.savez_compressed(dest,**out)
    csv('scores.csv',summaries);csv('services.csv',details)
    prior_may=[]
    for salt in c.SAMPLES:
        with np.load(PREV/f'order_202505_{salt}.npz') as z:prior_may.extend(z['id'])
    write('scoring.json',dict(utc=c.stamp(),registered=c.sha(HERE/'PLAN.md'),source=c.sha(source),probabilities=probs,
          paid_hash=c.sha(HERE/'purchases.json'),source_n=raw_n,eligible_n=len(y),days=31,id_hits=int(idhit.sum()),
          ppi_hits=int(phit.sum()),excluded=len(ids)-len(take),old_256_may_seen_id_in_outcome=len(np.intersect1d(out['id'],prior_may)),
          files={f:c.sha(HERE/f) for f in ('outcome.npz','scores.csv','services.csv')}))

if __name__=='__main__':
    {'order':order,'reveal':reveal,'score':evaluate}[sys.argv[1]]()

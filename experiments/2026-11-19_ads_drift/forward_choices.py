"""Select the shared low-budget forward policy on January and quantify daily paired changes."""
from shared import *
from chron_model import FUTURE,OUT
import datetime
D=P/'forward_choices';D.mkdir(exist_ok=True)
def options():
    available=[]
    for enc in ('plain_1973','paired_1973'):
        for policy in ('natural','predicted_quota'):
            name=enc+'_'+policy;f=P/'rolling500'/(name+'.json');j=json.loads(f.read_text())['monthly']['202501']
            for method,val in j.items():
                if method=='frozen' and policy!='natural':continue
                available.append(dict(group='head',encoder=enc,policy=policy,method=method,january_f1=val['f1'],
                    file='rolling500/'+name+'_{mo}_pred.npz',column=method))
        for family,source,key,folder,pattern in [('active',P/'rolling500'/(enc+'_active.json'),'months','rolling500',enc+'_active_{mo}.npz'),
                ('propagation',P/'past_propagation'/(enc+'.json'),None,'past_propagation',enc+'_{mo}.npz')]:
            q=json.loads(source.read_text());j=(q[key] if key else q)['202501']
            for k,val in j.items():
                if k.startswith('predicted_quota_'):policy='predicted_quota';method=k[len(policy)+1:]
                else:policy,method=k.split('_',1)
                available.append(dict(group=family,encoder=enc,policy=policy,method=method,january_f1=val['f1'],file=folder+'/'+pattern,column=k))
    return available
def load_model(c,mo):
    with np.load(P/c['file'].format(mo=mo)) as data:
        return [data[k] for k in ('y','day',c['column'])]
def daily(y,p,day):
    ids,inv=np.unique(day,return_inverse=True);n=len(ids);p=p.astype('i4');y=y.astype('i4')
    rows=[]
    for z in p:
        tp=np.bincount(inv[z==y]*53+y[z==y],minlength=n*53).reshape(n,53)
        d=np.bincount(inv*53+y,minlength=n*53).reshape(n,53)+np.bincount(inv*53+z,minlength=n*53).reshape(n,53)
        rows.append((tp,d))
    return rows
def estimates(y,p,day,weights):
    out=[]
    for tp,d in daily(y,p,day):
        t=weights@tp;b=weights@d;out.append(np.column_stack([2*t.sum(1)/b.sum(1),(2*t/np.maximum(b,1)).mean(1)]))
    return np.mean(out,0)
def run():
    choices=options();best=lambda opts:max(opts,key=lambda a:a['january_f1'])
    selected={'winner':best(choices),'natural':best([c for c in choices if c['policy']=='natural']),
        'simple':best([c for c in choices if c['group']=='head' and c['method'] in ('bias','linear')]),
        'frozen':best([c for c in choices if c['method']=='frozen']),
        'cross_month':best([c for c in choices if c['group']=='active']),
        'propagate':best([c for c in choices if c['group']=='propagation'])}
    dump(D/'january_lock.json',dict(selection='only January macro-F1, per-method settings independently frozen in January',chosen=selected,available=choices))
    reports={}
    for mo in FUTURE:
        y,day,p=load_model(selected['frozen'],mo);n=len(np.unique(day));rng=np.random.default_rng(616514+int(mo));draws=np.vstack([np.ones(n),rng.multinomial(n,np.full(n,1/n),size=1200)])
        res={};dist={}
        for name,c in selected.items():
            yy,dd,pp=load_model(c,mo);assert np.array_equal(y,yy) and np.array_equal(day,dd)
            ss=estimates(y,pp,day,draws);dist[name]=ss;res[name]=dict(accuracy=ss[0,0],macro_f1=ss[0,1])
        for name in res:
            for ref in ['simple','frozen']:
                q=100*(dist[name]-dist[ref]);res[name]['delta_'+ref+'_pp']=q[0];res[name]['interval_'+ref+'_pp']=np.quantile(q[1:],[.025,.975],axis=0).T
        reports[mo]=dict(n=len(y),days=n,classes=len(np.unique(y)),methods=res)
    dump(D/'future.json',reports)
    print('January policy',selected['winner'],[(m,round(r['methods']['winner']['macro_f1'],4)) for m,r in reports.items()],flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=2):run()

"""Lock on February and replay March–May using only older model weights and preceding flows."""
from history_forward_rows import NOW,MONTHS,SEEDS
from server_history import ORIGIN,SPAN,numeric,count_group,adjustments,MODES
from shared import np,json,read,dump,setup,threadpool_limits,measure,sys
from forward_choices import estimates
from itertools import product
def get(seed,mo):
    keys=['host','group','shape','start','end','pool','y'];d={k:read(NOW,mo+'_'+k) for k in keys}
    with np.load(NOW/(seed+'_'+mo+'.npz')) as f:d.update(dict(f))
    return d
def actual_month(times,mo):
    start=np.datetime64(mo[:4]+'-'+mo[4:],'M');end=start+np.timedelta64(1,'M')
    return (times>=start.astype('datetime64[s]').astype('i8'))&(times<end.astype('datetime64[s]').astype('i8'))
def run(seed):
    train={};maps={}
    for mo in MONTHS[2:]:
        test=get(seed,mo);eligible=actual_month(test['start'],mo);initial=~test['pool'];v=initial&eligible;top,z=test['top'][eligible[initial]],test['scores'][eligible[initial]]
        src=[get(seed,m) for m in MONTHS if m<=mo]
        h={k:np.concatenate([d[k][d['pool']] for d in src]) for k in ('host','group','shape','end','pred')}
        et=np.ceil(h['end']+3600).astype('i8')-ORIGIN;qt=np.floor(test['start'][v]).astype('i8')-ORIGIN
        hist=h['pred'].astype('i8');host,th=numeric(h['host'],test['host'][v]);pr,tp=numeric(h['group'],test['group'][v])
        sig,ts=h['shape'],test['shape'][v];day=np.floor(h['end']/86400).astype('i8');idx=np.arange(len(day));r=np.random.default_rng(1713291)
        for dy in np.unique(day):
            rr=np.flatnonzero(day==dy);idx[rr]=r.permutation(rr)
        pairs={'world':(np.zeros(len(hist),'i8'),np.zeros(len(qt),'i8')),'shape':(sig,ts),'host':(host,th),'prefix':(pr,tp),
               'prefix_shape':(pr*72+sig,tp*72+ts),'host_shape':(host*72+sig,th*72+ts),'shuffled_host':(host[idx],th),'shuffled_prefix':(pr[idx],tp),'shuffled_prefix_shape':(pr[idx]*72+sig,tp*72+ts),'shuffled_host_shape':(host[idx]*72+sig,th*72+ts)}
        past=np.concatenate([d['pred'][d['pool']] for d in src[:2]]);prior=np.bincount(past,minlength=53)+1.;prior=(prior/prior.sum())[top]
        base=top[:,0];chosen={'base':base};dev=mo=='202502'
        if dev:labels=test['y'][v];floor=measure(labels,base)['macro_f1'];best={k:dict(accuracy=-1) for k in MODES}
        for w in ([86400,7*86400,28*86400] if dev else sorted({v['window'] for v in train.values()})):
            stats={k:count_group(*ps,et,qt,hist,top,w) for k,ps in pairs.items()}
            for alpha in ([2,12,60] if dev else sorted({v['alpha'] for v in train.values() if v['window']==w})):
                for k,(a,b) in adjustments(stats,prior,alpha).items():
                    if not dev and (train[k]['window'],train[k]['alpha'])!=(w,alpha):continue
                    mixes=([0,.5,1] if k in ('hierarchy','shuffled') else [1]) if dev else [train[k]['mix']]
                    for mix,weight in product(mixes,[0,.25,.55,.9,1.4,2] if dev else [train[k]['weight']]):
                        change=(1-mix)*a+mix*b if k in ('hierarchy','shuffled') else a+b
                        p=top[np.arange(len(top)),(z+weight*change).argmax(1)]
                        if dev:
                            acc=float((p==labels).mean())
                            if acc<best[k]['accuracy']:continue
                            f=measure(labels,p)['macro_f1']
                            if f>=floor and (acc,f)>(best[k]['accuracy'],best[k].get('f1',0)):
                                best[k]=dict(window=w,alpha=alpha,weight=weight,mix=mix,accuracy=acc,f1=f)
                        else:chosen[k]=p
        if dev:
            train=best;dump(NOW/(seed+'_utc_lock.json'),dict(selection_month=mo,methods=train,rows=len(top)))
        else:
            np.savez(NOW/(seed+'_'+mo+'_utc_adapt.npz'),**chosen)
        print('future reconstruction',seed,mo,len(top),flush=True)
def summary():
    res={}
    for mo in MONTHS[3:]:
        use=(~read(NOW,mo+'_pool'))&actual_month(read(NOW,mo+'_start'),mo);y=read(NOW,mo+'_y')[use];day=(read(NOW,mo+'_start')[use]//86400).astype('i4')
        n=len(np.unique(day));draw=np.vstack([np.ones(n),np.random.default_rng(2349+int(mo)).multinomial(n,np.full(n,1/n),size=1500)])
        pred={k:[] for k in ('base',*MODES)}
        for seed in SEEDS:
            with np.load(NOW/(seed+'_'+mo+'_utc_adapt.npz')) as f:
                for k in pred:pred[k].append(f[k])
        metrics={k:estimates(y,np.stack(v),day,draw) for k,v in pred.items()}
        res[mo]=dict(rows=len(y),observed=int(len(np.unique(y))),days=n,metrics={k:dict(acc=v[0,0],f1=v[0,1],gain_pp=100*(v[0]-metrics['base'][0]),day95_pp=np.quantile(100*(v-metrics['base'])[1:],[.025,.975],axis=0).T) for k,v in metrics.items()})
    dump(NOW/'utc_results.json',res)
def service_changes():
    from shared import LABELS
    report={}; ceilings={}
    for mo in MONTHS[3:]:
        mask=(~read(NOW,mo+'_pool'))&actual_month(read(NOW,mo+'_start'),mo)
        y=read(NOW,mo+'_y')[mask]
        support=np.bincount(y,minlength=len(LABELS))
        averages={}
        for mode in ('base','host'):
            scores=[]
            for seed in SEEDS:
                with np.load(NOW/(seed+'_'+mo+'_utc_adapt.npz')) as f:
                    pred=f[mode]
                predicted=np.bincount(pred,minlength=len(LABELS))
                correct=np.bincount(y[y==pred],minlength=len(LABELS))
                f1=2*correct/np.maximum(1,support+predicted)
                scores.append(np.column_stack((correct,predicted,f1)))
            averages[mode]=np.mean(scores,axis=0)
        delta=averages['host']-averages['base']
        in_month=actual_month(read(NOW,mo+'_start'),mo)[~read(NOW,mo+'_pool')]
        rank_counts=[]
        for seed in SEEDS:
            with np.load(NOW/(seed+'_'+mo+'.npz')) as f:
                top=f['top'][in_month]
            assert top.shape==(len(y),4)
            hit=top==y[:,None]
            rank_counts.append(hit.sum(axis=0))
        recall=np.mean(rank_counts,axis=0).cumsum()/len(y)
        ceilings[mo]=dict(rows=len(y),top_k_recall=recall,required_within_top4_for95=.95/recall[-1])
        report[mo]=[dict(service=label,flows=int(support[i]),base_f1=averages['base'][i,2],history_f1=averages['host'][i,2],delta_f1_pp=100*delta[i,2],net_correct=delta[i,0],net_predicted=delta[i,1]) for i,label in enumerate(LABELS)]
        headline=json.loads((NOW/'utc_results.json').read_text())[mo]['metrics']['host']['gain_pp']
        assert np.allclose(headline,[100*delta[:,0].sum()/len(y),100*delta[:,2].mean()])
    dump(NOW/'service_changes.json',report)
    dump(NOW/'candidate_coverage.json',ceilings)
if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):
        if sys.argv[1]=='services':service_changes()
        elif sys.argv[1]=='summary':summary()
        else:run(sys.argv[1])

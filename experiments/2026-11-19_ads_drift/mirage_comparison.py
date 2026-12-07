"""Paired, capture-block estimates for Android package classification."""
from shared import *
D=P/'mirage19'
def summary(cm):
    cm=cm.reshape(-1,cm.shape[-1],cm.shape[-1]);tp=np.diagonal(cm,axis1=1,axis2=2);den=cm.sum(1)+cm.sum(2)
    return np.column_stack([tp.sum(1)/cm.sum((1,2)),2*(tp/np.maximum(1,den)).mean(1)])
def run():
    src=json.loads((D/'source.json').read_text());n=len(src['labels'])
    with np.load(D/'flows.npz') as q:y=q['y'];dev=q['device'];cap=q['capture']
    evaluations={};strong='strong' in sys.argv
    names=('old','old_geometry','old_aligned','paired','plain','packet')
    refs=('old','old_geometry','plain')
    if strong:
        names+=('global_geometry','global_aligned','global_aligned_graph_geometry','global_aligned_graph_aligned')
        refs+=('global_geometry','global_aligned','global_aligned_graph_geometry')
    for group in [*np.unique(dev),'all']:
        use=np.arange(len(y)) if group=='all' else np.flatnonzero(dev==group);dy=y[use]
        ids,inv=np.unique(cap[use],return_inverse=True);m=len(ids);rng=np.random.default_rng(22713+len(use))
        sample=rng.multinomial(m,np.full(m,1/m),size=1200).astype('f4');scores={};preds={}
        for model in names:
            p=np.zeros(len(y),'i4')
            for d in np.unique(dev):p[dev==d]=np.load(D/f'device_{d}_{model}.npy')
            pred=p[use];preds[model]=pred
            hist=np.bincount((inv*n+dy.astype('i8'))*n+pred,minlength=m*n*n).reshape(m,n*n)
            point=summary(hist.sum(0).reshape(1,n,n))[0];boots=summary((sample@hist.astype('f4')).reshape(-1,n,n))
            scores[model]=(point,boots)
        results={}
        for k,(v,draws) in scores.items():
            comps={}
            for ref in refs:
                ref_score,rep=scores[ref];delta=(draws-rep)*100
                comps[ref]=dict(delta_pp=100*(v-ref_score),capture95_pp=np.quantile(delta,[.025,.975],axis=0).T,
                    corrected=int(((preds[ref]!=dy)&(preds[k]==dy)).sum()),broken=int(((preds[ref]==dy)&(preds[k]!=dy)).sum()))
            results[k]=dict(accuracy=v[0],macro_f1=v[1],comparisons=comps)
        evaluations[src['device_models'][group] if group!='all' else 'all']=dict(rows=len(use),captures=m,classes=len(np.unique(dy)),models=results)
    name='strong_paired_capture_results.json' if strong else 'paired_capture_results.json'
    dump(D/name,dict(unit='capture, 1200 paired bootstrap resamples; column order accuracy, macro-F1',results=evaluations))
if __name__=='__main__':
    with threadpool_limits(limits=2):run()

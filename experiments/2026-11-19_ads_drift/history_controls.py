"""Compare the learned correction with direct historical server majority and a tuned override."""
from server_history import D,history,facts,numeric,ORIGIN,SPAN,range_counts
from shared import *
from history_guard import directed
from flow_history import dataset
from itertools import product
def observed(part):
    out=D/(part+'_majority.npz')
    if out.exists():
        with np.load(out) as f:return dict(f)
    h=history('blind','test');q=facts(part);g,at=numeric(h['host'],q['host']);time=np.ceil(h['end']+3600).astype('i8')-ORIGIN
    t=np.floor(q['start']).astype('i8')-ORIGIN;w=28*86400;key=at*SPAN+t
    uniq,rev=np.unique(key,return_inverse=True);gg,dt=np.divmod(uniq,SPAN)
    tab=np.sort((g*53+h['pred'])*SPAN+time);n=np.empty(len(uniq),'i4');peak=np.empty_like(n);winner=np.empty(len(uniq),'u1')
    for lo in range(0,len(uniq),24000):
        sl=slice(lo,lo+24000);tot=range_counts(tab,(gg[sl,None]*53+np.arange(53))*SPAN+dt[sl,None],w)
        n[sl]=tot.sum(1);winner[sl]=tot.argmax(1);peak[sl]=tot.max(1)
    result=dict(n=n[rev],peak=peak[rev],majority=winner[rev]);np.savez(out,**result);return result
def run(part):
    d=dataset(part);v=observed(part);n,peak,maj=v['n'],v['peak'],v['majority'];purity=peak/np.maximum(n,1)
    raw=d['scores'];parent=d['pred'];ss=np.sort(raw,axis=1);gap=ss[:,-1]-ss[:,-2];top=d['top'];within=(top==maj[:,None]).any(1)
    def method(k):return np.where((n>=k['support'])&(purity>=k['purity'])&(gap<=k['gap'])&(within if k['shortlist'] else True),maj,parent)
    cfgfile=D/'majority_lock.json'
    if part=='valid':
        if cfgfile.exists():return
        y=read(P/'cache/valid','y');basef=measure(y,parent)['macro_f1'];opts=[]
        for a,b,c,e in product([1,4,16,64],[.4,.65,.8,.93],[.4,1.3,3,7,100],[0,1]):
            k=dict(support=a,purity=b,gap=c,shortlist=e);p=method(k);m=measure(y,p)
            if m['macro_f1']>=basef:opts.append(dict(**k,accuracy=m['accuracy'],f1=m['macro_f1']))
        with cfgfile.open('x') as f:json.dump(max(opts,key=lambda q:(q['accuracy'],q['f1'])),f,indent=2)
        return
    p=method(json.loads(cfgfile.read_text()));direct=np.where(n>0,maj,parent)
    y=read(D,part+'_y') if part.startswith('fresh') else read(P/'cache'/part,'y');chosen=read(D,part+'_teacher_chosen_pred')
    day=(facts(part)['start']//86400).astype('i4');out={};ev=local_evaluation()
    predictions={'parent':parent,'majority':direct,'tuned_override':p,'guarded':chosen}
    for name,q in predictions.items():
        m=summarize(y,day,q,parent);m.update(ev.number(y,q));out[name]=m
    cuts={'no_earlier_host':n==0,'one_to_four':(n>=1)&(n<=4),'diverse':(n>=5)&(purity<.9),'concentrated':(n>=5)&(purity>=.9)}
    sub={}
    for k,mask in cuts.items():
        if mask.any():sub[k]=dict(rows=int(mask.sum()),**{m:float((z[mask]==y[mask]).mean()) for m,z in predictions.items()},net=int(((chosen==y).astype('i4')-(parent==y))[mask].sum()))
    dump(D/(part+'_majority_results.json'),dict(rows=len(y),metrics=out,strata=sub,guard_vs_tuned=summarize(y,day,chosen,p),guard_vs_unrestricted=summarize(y,day,chosen,read(D,part+'_teacher_unrestricted_pred'))))
if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):run(sys.argv[1])

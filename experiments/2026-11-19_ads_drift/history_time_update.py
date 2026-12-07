"""Combine strictly previous-month 500-label updates with past predicted server use."""
from history_forward_rows import NOW,MONTHS,SEEDS
from history_forward import actual_month
from strong500_runtime import ForwardClassifier,observed,fixed_raw,ft,logits,prior,signature,load as old_data
from server_history import numeric,count_group,ORIGIN,SPAN,smooth,logratio
from shared import *
from forward_choices import estimates
N=NOW/'monthly_update';N.mkdir(exist_ok=True);METHODS=('plain','matched','geometry_only')
def recent_model(mo,seed,method):
    from strong500_runtime import D as fitdir,acquire,fit_special,update
    from types import SimpleNamespace
    if (fitdir/f'{mo}_natural_{seed}.npz').exists():
        return ForwardClassifier(mo,seed,'natural',method)
    # The earlier study used only its first initialization for March selection.
    # Recreate the other seeds from February's 500 draws under that identical rule.
    base=ft.network(seed);pool=old_data(mo-1,'natural',seed);num=9511+SEEDS.index(seed)
    take=acquire(pool,'natural',num+mo);recent={k:v[take] for k,v in pool.items()};archive=old_data(202412,'quota',seed)
    if method=='plain':
        both=ft.support_set(recent,archive,True);fitted=update(base,both,ft.fixed_inputs(base,both),'plain',len(take))
    else:fitted=fit_special(base,recent,archive,method,num)
    lock=fitdir/'ablations/natural_lock.json' if method=='geometry_only' else fitdir/'lock.json'
    q=json.loads(lock.read_text());option=(q if method=='geometry_only' else q['natural'])[method]
    return SimpleNamespace(base=base,fitted=fitted,o=option)
def prepare(seed):
    for mo in MONTHS[3:]:
        r=int(mo);x,s=[read(NOW,mo+'_'+k) for k in ('x','s')];pool=read(NOW,mo+'_pool');eligible=~pool&actual_month(read(NOW,mo+'_start'),mo)
        at=np.flatnonzero(eligible);previous=old_data(r-1,'natural',seed);archive=old_data(202412,'quota',seed)
        known=np.unique(np.concatenate([signature(previous['x']),signature(archive['x'])]));target=signature(x[at]);at=at[~np.isin(target,known)]
        dst=N/(seed+'_'+mo+'.npz')
        if dst.exists():continue
        fit={m:recent_model(r,seed,m) for m in METHODS};base=fit['plain'].base;tree,bias=fixed_raw(seed);out={k:[] for k in METHODS}
        for lo in range(0,len(x),8192):
            sl=slice(lo,lo+8192);q=observed(base,tree,bias,x[sl],s[sl]);v=ft.fixed_inputs(base,q)
            for m,model in fit.items():
                z=logits(model.fitted,v);o=model.o;out[m].append((q['z']+o['mix']*(z-q['z'])-o['tilt']*np.log(prior)).astype('f4'))
        values=dict(targets=at)
        for m,qs in out.items():
            z=np.concatenate(qs);values[m+'_pred']=z.argmax(1).astype('u1');ids=np.argsort(-z[at],axis=1,kind='stable')[:,:4];v=np.take_along_axis(z[at],ids,1);values[m+'_top']=ids.astype('u1');values[m+'_score']=v-v[:,:1]
        np.savez(dst,**values);print('strict month-update source',seed,mo,len(at),flush=True)
def evaluate(seed):
    for m in METHODS:
        choices={};past0=[];h={k:[] for k in ('host','group','end','pred')}
        for mo in MONTHS:
            pool=read(NOW,mo+'_pool');future=mo>=MONTHS[3]
            with np.load((N if future else NOW)/(seed+'_'+mo+'.npz')) as arr:
                prediction=arr[m+'_pred'] if future else arr['pred']
                if future:at=arr['targets'];top=arr[m+'_top'];raw=arr[m+'_score']
            for k in ('host','group','end'):h[k].append(read(NOW,mo+'_'+k)[pool])
            h['pred'].append(prediction[pool]);past0.extend([prediction[pool]] if mo<'202502' else [])
            if not future:continue
            d={k:np.concatenate(v) for k,v in h.items()};qt0=read(NOW,mo+'_start')[at];qt=np.floor(qt0).astype('i8')-ORIGIN;et=np.ceil(d['end']+3600).astype('i8')-ORIGIN
            pairs={'world':(np.zeros(len(et),'i8'),np.zeros(len(qt),'i8'))}
            for k in ('host','group'):pairs[k]=numeric(d[k],read(NOW,mo+'_'+k)[at])
            dist=np.bincount(np.concatenate(past0),minlength=53)+1.;dist=(dist/dist.sum())[top]
            dev=mo==MONTHS[3];trials={k:[] for k in ('uniform','rare')};outputs={'base':top[:,0]}
            if dev:yy=read(NOW,mo+'_y')[at];minimum=float((top[:,0]==yy).mean())
            for w in [7*86400,28*86400]:
                c={k:count_group(*v,et,qt,d['pred'].astype('i8'),top,w) for k,v in pairs.items()};global_p=smooth(c['world'],dist,100)
                for alpha in [2,12]:
                    post=smooth(c['host'],smooth(c['group'],global_p,alpha),alpha);basic=logratio(post,global_p)+.25*logratio(global_p,dist)
                    for name in trials:
                        for thresh in ([0.] if name=='uniform' else [.005,.02,.06]):
                            mag=np.where(basic<0,np.minimum(1,np.sqrt(dist/max(thresh,1.e-10))),1.);shift=basic*mag
                            for strength in [0.,.35,.75,1.25]:
                                conf=dict(window=w,alpha=alpha,threshold=thresh,strength=strength)
                                if not dev and conf!=choices[name]['config']:continue
                                pp=top[np.arange(len(top)),(raw+strength*shift).argmax(1)]
                                if dev:
                                    v=measure(yy,pp)
                                    if v['accuracy']>=minimum-1.e-12:trials[name].append(dict(config=conf,accuracy=v['accuracy'],f1=v['macro_f1']))
                                else:outputs[name]=pp
            if dev:
                choices={k:max(v,key=lambda q:(q['f1'],q['accuracy'])) for k,v in trials.items()};dump(N/(seed+'_'+m+'_march_lock.json'),choices)
            else:
                assert len(outputs)==3;np.savez(N/(seed+'_'+m+'_'+mo+'_test.npz'),targets=at,**outputs)
def summary():
    report={}
    for mo in MONTHS[4:]:
        common=None
        for s in SEEDS:
            with np.load(N/(s+'_plain_'+mo+'_test.npz')) as q:common=q['targets'] if common is None else np.intersect1d(common,q['targets'])
        y=read(NOW,mo+'_y')[common];days=(read(NOW,mo+'_start')[common]//86400).astype('i4');nd=len(np.unique(days));draw=np.vstack([np.ones(nd),np.random.default_rng(74142+int(mo)).multinomial(nd,np.full(nd,1/nd),size=1500)])
        vals={}
        for method in METHODS:
            preds={k:[] for k in ('base','uniform','rare')}
            for s in SEEDS:
                with np.load(N/(s+'_'+method+'_'+mo+'_test.npz')) as q:
                    ids=q['targets'];pos=np.searchsorted(ids,common);assert np.array_equal(ids[pos],common)
                    for k in preds:preds[k].append(q[k][pos])
            for k,ps in preds.items():vals[method+'_'+k]=estimates(y,np.stack(ps),days,draw)
        contrasts={}
        for ref in ('matched_base','matched_uniform','geometry_only_rare'):
            change=100*(vals['matched_rare']-vals[ref])
            contrasts[ref]=dict(gain_pp=change[0],day95_pp=np.quantile(change[1:],[.025,.975],axis=0).T)
        report[mo]=dict(rows=len(y),classes=len(np.unique(y)),days=nd,metrics={k:dict(acc=v[0,0],f1=v[0,1],delta_to_plain_pp=100*(v[0]-vals['plain_base'][0]),day95_pp=np.quantile(100*(v-vals['plain_base'])[1:],[.025,.975],axis=0).T) for k,v in vals.items()},matched_rare_vs=contrasts)
    dump(N/'results.json',report)
if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):
        if sys.argv[1]=='summary':summary()
        else:prepare(sys.argv[1]);evaluate(sys.argv[1])

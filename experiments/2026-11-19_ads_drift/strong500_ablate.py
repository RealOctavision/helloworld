"""Isolate temporal partner choice and the loss on the shared competing services."""
from strong500 import *
A=D/'ablations';A.mkdir(exist_ok=True)
MODES=['paired_without_loss','geometry_only']
def variants(mo,pol,seed):
    path=A/f'{mo}_{pol}_{seed}.npz'
    if path.exists():return dict(np.load(path))
    base=ft.network(seed);nseed=9511+SEEDS.index(seed)
    data=load(mo,'test' if mo==202503 else 'fresh',seed);xx=ft.fixed_inputs(base,data)
    pool=load(mo-1,'natural',seed);ids=acquire(pool,pol,nseed+mo);rec={k:v[ids] for k,v in pool.items()}
    archive=load(202412,'quota',seed);out={name:logits(fit_special(base,rec,archive,name,nseed),xx) for name in MODES}
    existing=D/f'{mo}_{pol}_{seed}.npz'
    if existing.exists():
        with np.load(existing) as ref:assert np.array_equal(ids,ref['selection'])
    np.savez(path,**out,frozen=data['z'],y=data['y'],w=data['w'],selection=ids);return dict(np.load(path))
def fit(pol):
    val=variants(202503,pol,SEEDS[0]);lock={}
    for name in MODES:
        opts=[]
        for tilt in (0,.3,.6):
            for mix in (.7,1.,1.25):
                p=(val['frozen']+mix*(val[name]-val['frozen'])-tilt*np.log(prior)).argmax(1)
                q=score(val['y'],p,val['w']);opts.append(dict(tilt=tilt,mix=mix,acc=q['accuracy'],f1=q['f1']))
        lock[name]=max(opts,key=lambda a:a['f1'])
    (A/(pol+'_lock.json')).write_text(json.dumps(lock,indent=2));other=json.loads((D/'lock.json').read_text())[pol]
    result={}
    for mo in (202504,202505):
        dates=np.load(CACHE/f'{mo}_fresh_days.npy');n=int(dates.max()+1)
        draw=np.random.default_rng(4119+mo).multinomial(n,np.full(n,1/n),size=1000);stats={};samples={}
        for seed in SEEDS:
            d=variants(mo,pol,seed)
            # Reuse the identical selection and original method predictions.
            path=D/f'{mo}_{pol}_{seed}.npz'
            while not path.exists():
                import time;time.sleep(5)
            with np.load(path) as ref:
                assert np.array_equal(ref['selection'],d['selection']) and np.array_equal(ref['y'],d['y'])
                d.update({k:ref[k] for k in ['matched','random_partner','plain','balanced']})
            for k in [*MODES,'matched','random_partner','plain','balanced']:
                op=lock.get(k,other.get(k));pred=(d['frozen']+op['mix']*(d[k]-d['frozen'])-op['tilt']*np.log(prior)).argmax(1)
                met=score(d['y'],pred,d['w']);stats.setdefault(k,[]).append([met['accuracy'],met['f1']])
                h=day_counts(d,pred,dates);samples.setdefault(k,[]).append((200*(draw@h[:,:,0])/np.maximum(1,draw@h[:,:,1])).mean(1))
        result[mo]={k:dict(acc=np.mean(s,0)[0],f1=np.mean(s,0)[1],seeds=s,
             matched_minus_method_f1_day95=np.quantile(np.mean(samples['matched'],0)-np.mean(samples[k],0),[.025,.975]).tolist()) for k,s in stats.items()}
        (A/(pol+'_results.json')).write_text(json.dumps(result,indent=2))
        print('matched ablation',pol,mo,[(k,round(v['f1'],2)) for k,v in result[mo].items()],flush=True)
if __name__=='__main__':
    ft.setup(2)
    with threadpool_limits(limits=2):
        for policy in sys.argv[1:]:fit(policy)

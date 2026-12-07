"""Carry the same held-day bootstrap through all hosting-prefix training seeds."""
from shared import *
from chron_model import HIST,FUTURE,OUT
from forward_choices import estimates
D=P/'hosting_shift'
def run(seeds):
    methods=['plain','month','cross_host','random_host','only_host'];out={}
    tr=np.unique(np.concatenate([read(D,m)[read(D,m)%10<7] for m in HIST]))
    for mo in FUTURE:
        pref=read(D,mo);out[mo]={}
        for name,mask in [('unseen',pref%10>=8),('seen',np.isin(pref,tr))]:
            y=read(OUT/mo,'y')[mask];day=read(OUT/mo,'day')[mask];n=len(np.unique(day));rng=np.random.default_rng(852917+int(mo));draw=np.vstack([np.ones(n),rng.multinomial(n,np.full(n,1/n),size=1300)])
            values={};metrics={}
            for m in methods:
                pred=np.stack([np.load(D/f'{m}_{seed}_{mo}_{name}.npy') for seed in seeds])
                z=estimates(y,pred,day,draw);values[m]=z
                metrics[m]=dict(accuracy=z[0,0],macro_f1=z[0,1],per_seed=[[measure(y,p)['accuracy'],measure(y,p)['macro_f1']] for p in pred])
            for m in methods:
                for ctl in ['plain','month','random_host','only_host']:
                    a=(values[m]-values[ctl])*100
                    metrics[m]['vs_'+ctl]=dict(delta_pp=a[0],day95_pp=np.quantile(a[1:],[.025,.975],axis=0).T)
            out[mo][name]=dict(rows=len(y),classes=len(np.unique(y)),prefixes=len(np.unique(pref[mask])),estimators=metrics)
    choices={m:[json.loads((D/f'{m}_{s}.json').read_text())['choice']['f1'] for s in seeds] for m in methods}
    dump(D/('inference_'+str(len(seeds))+'seeds.json'),dict(seeds=seeds,development_macro_f1=choices,selection=max(choices,key=lambda m:np.mean(choices[m])),months=out))
    print('new-prefix repetition',seeds,[(m,out[m]['unseen']['estimators']['cross_host']['vs_plain']['delta_pp']) for m in FUTURE],flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=2):run([int(v) for v in sys.argv[1:]])

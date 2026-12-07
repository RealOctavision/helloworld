"""Test how much a second, already trained public architecture adds on disputed flows."""
import json
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from learn import measure
from models import HERE,DATA

def data(part):
    d=HERE/'cache'/part; pix=np.load(d/'ix.npy')
    src='test' if part=='test' else 'selection'
    m=json.loads((DATA/'v2/frozen.json').read_text())
    x=np.load(DATA/src/'X.npy',mmap_mode='r')
    lens=np.concatenate([(x[i,1]!=0).sum(1) for i in np.array_split(pix,max(1,len(pix)//8192))])
    v=np.load(DATA/'v2'/f'{src}_logits.npy',mmap_mode='r')[pix]+np.array(m['best']['bias'],dtype='f4')[np.searchsorted(m['bounds'],lens)]
    if src=='test':
        assert np.array_equal(v.argmax(1),np.load(DATA/'v2/test_predictions.npy',mmap_mode='r')[pix])
    z,n,f,y=[np.load(d/(k+'.npy'),mmap_mode='r') for k in ['z','n','bf','y']]
    return z,v,n,f,y

def geometry(d):
    z,v,n,f,y=d
    a=z.argmax(1);b=v.argmax(1);ii=np.flatnonzero(a!=b);aa=a[ii];bb=b[ii]
    columns=[]
    for mat in [z,v,n]:
        top=np.sort(np.partition(mat[ii],-3,axis=1)[:,-3:],axis=1)
        columns.extend([mat[ii,aa]-mat[ii,bb],top[:,-1]-top[:,-2],top[:,-1]-top[:,-3]])
    # Treat app IDs as categories; the two directional size-contrast vectors apply to the same flow.
    return a,b,ii,np.column_stack(columns+[aa,bb,f[ii,256:280]]).astype('f4')

def main(stage):
    train=data('adapt'); test=data(stage)
    a,b,i,x=geometry(train);y=train[-1]; prior=np.load(HERE/'cache/adapt/eligible_prior.npy');pr=prior/(np.bincount(y,minlength=53)+1)
    w=pr[y[i]];w=w/w.mean()
    label=(y[i]==b[i]).astype('f4')-(y[i]==a[i]).astype('f4')
    model=HistGradientBoostingRegressor(max_iter=110,max_leaf_nodes=15,l2_regularization=4,min_samples_leaf=65,
        categorical_features=[9,10],early_stopping=False,random_state=1911)
    checkpoint=HERE/'runs/disagreement_gate.joblib'
    if stage=='valid' or not checkpoint.exists():
        model.fit(x,label,sample_weight=w)
        if stage=='valid':joblib.dump(model,checkpoint)
    else:
        model=joblib.load(checkpoint)
    z,v,_,_,y=test;a,b,i,x=geometry(test);adv=model.predict(x);lp=np.log(prior/prior.sum())
    def prediction(name,mix,alpha):
        if name=='interpolation':return ((1-mix)*z+mix*v-alpha*lp).argmax(1)
        result=a.copy()
        ids=i[adv>mix]; result[ids]=b[ids];return result
    names=['interpolation','disagreement_gate']
    if stage=='valid':
        opts={}
        for name in names:
            choices=[]
            for mix in ([0,.05,.1,.15,.25,.35,.5] if name=='interpolation' else [-.1,0,.05,.1,.2,.3,.4,1.]):
                for alpha in ([-.15,0,.15] if name=='interpolation' else [0]):
                    r=measure(y,prediction(name,mix,alpha));choices.append(dict(mix=mix,alpha=alpha,accuracy=r['accuracy'],macro_f1=r['macro_f1']))
            opts[name]={k:max(choices,key=lambda a:a[k]) for k in ['accuracy','macro_f1']}
        (HERE/'runs/disagreement_lock.json').write_text(json.dumps(opts,indent=2));print(opts,flush=True)
    else:
        opts=json.loads((HERE/'runs/disagreement_lock.json').read_text());out={}
        for name in names:
            out[name]={}
            for metric,choice in opts[name].items():
                pred=prediction(name,choice['mix'],choice['alpha']);out[name][metric]=measure(y,pred)
                np.save(HERE/'runs'/f'{name}_{metric}_test.npy',pred.astype('u1'))
        out['diagnostic']={'disagreements':len(i),'team_only_correct':int(np.sum((y==a)&(y!=b))),'public_only_correct':int(np.sum((y==b)&(y!=a))),
            'either_top1_correct':float(np.mean((y==a)|(y==b)))}
        (HERE/'disagreement_test.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':
    import sys
    with threadpool_limits(limits=3):main(sys.argv[1])

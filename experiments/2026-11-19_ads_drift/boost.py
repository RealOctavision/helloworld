"""Three-way residual experts, evaluated on all 53 classes with a frozen fallback."""
import sys,json,joblib
from pathlib import Path
from shared import *
from flights import geometry,headers,ledger
from metadata import CONF
import lightgbm as lgb
from scipy.special import logsumexp
def arrays(part):
    fold=P/'cache'/part;idx=read(fold,'ix')
    src=CONF if part=='confirm' else folder(part)
    extra=read(fold,'extra') if part=='confirm' else read(src,'extra')
    return idx,read(src,'X'),read(src,'s'),extra,read(fold,'score'),read(src,'y')[idx]
def feats(part,rows,kind):
    fold=P/'cache'/part;ix,x,s,e,zz,y=arrays(part);scores=zz[rows]
    idx=ix[rows];x=x[idx];s=s[idx];e=e[rows if part=='confirm' else idx]
    z=read(fold,'z')[rows];v=read(fold,'v')[rows]
    parts=[scores[:,GROUP]-scores.max(1,keepdims=True),z[:,GROUP]-z.max(1,keepdims=True),v[:,GROUP]-v.max(1,keepdims=True)]
    if kind=='basic':parts.extend([np.log1p(s),e])
    else:parts.append(geometry(x,s,e))
    if kind in ('ledger','ledger_header'):parts.append(ledger(x,s))
    if kind in ('header','ledger_header'):parts.append(headers(read(fold,'header')[rows],read(fold,'events')[rows]))
    return np.column_stack(parts).astype('f4')
def matrix(part,rows,kind):
    return np.concatenate([feats(part,sub,kind) for sub in np.array_split(rows,max(1,(len(rows)+8191)//8192))])
def local(y):return np.argmax(y[:,None]==GROUP,axis=1)
def inference(net,part,kind):
    ix,x,s,e,z,y=arrays(part)
    base=z.argmax(1);use=np.flatnonzero(np.isin(base,GROUP))
    delta=np.concatenate([net.predict(feats(part,sub,kind),raw_score=True,num_threads=3) for sub in np.array_split(use,max(1,(len(use)+8191)//8192))])
    return y,base,use,z[use][:,GROUP],delta
def adjust(b,use,z,delta,mix,cut=99):
    pred=b.copy();score=z+mix*delta
    old=np.sort(z,axis=1);take=old[:,-1]-old[:,-2]<=cut
    pred[use[take]]=GROUP[score[take].argmax(1)];return pred
def fit(kind):
    ix,x,s,e,z,y=arrays('train');use=np.flatnonzero(np.isin(y,GROUP))
    inp=matrix('train',use,kind)
    start=z[use][:,GROUP].astype('f8');start-=start.mean(1,keepdims=True)
    ds=lgb.Dataset(inp,label=local(y[use]),init_score=start,free_raw_data=True)
    net=lgb.train(dict(objective='multiclass',num_class=3,learning_rate=.06,num_leaves=31,min_data_in_leaf=95,
        feature_fraction=.83,bagging_fraction=.85,bagging_freq=1,max_bin=127,verbosity=-1,num_threads=3,
        seed=5531,force_col_wise=True),ds,num_boost_round=260)
    path=P/'runs';path.mkdir(exist_ok=True);net.save_model(str(path/f'boost_{kind}.txt'))
    y,b,use,z,d=inference(net,'valid',kind);opts=[]
    for mix in [0,.3,.6,1,1.4]:
        for cut in [2,5,99]:
            p=adjust(b,use,z,d,mix,cut);opts.append(dict(mix=mix,cut=cut,acc=float((p==y).mean()),net=int((p==y).sum()-(b==y).sum())))
    choice=max(opts,key=lambda v:v['acc']);dump(path/f'boost_{kind}.json',dict(choice=choice,options=opts));print(kind,choice,flush=True)
def apply(part,kind):
    net=lgb.Booster(model_file=str(P/'runs'/f'boost_{kind}.txt'))
    y,b,use,z,d=inference(net,part,kind);choice=json.loads((P/'runs'/f'boost_{kind}.json').read_text())['choice']
    out=adjust(b,use,z,d,choice['mix'],choice['cut']);np.save(P/'cache'/part/f'boost_{kind}_pred.npy',out.astype('u1'))
    return out
if __name__=='__main__':
    with threadpool_limits(limits=3):
        for kind in sys.argv[1:]:fit(kind)

"""Resolve teacher/student disagreements with the student's response to shorter packet observations."""
from shared import *
from motif import adjusted,packets,ANCHOR,PARENT
from complement import portable,STUDENT,logits
from slim import package_for,AppClassifier
from sequence import source
from scipy.special import logsumexp
import lightgbm as lgb
from pathlib import Path
import fcntl

def short_features(b,t,a,c):
    peak=b.max(1,keepdims=True);z=b-peak;row=np.arange(len(b))
    return np.column_stack([z[row,a],z[row,c],z[row,a]-z[row,c],np.log(np.exp(z).sum(1)),
        np.sum(z>z[row,a,None],1),np.sum(z>z[row,c,None],1),t]).astype('f4')

def make(raw,s,base,team,pub,t,z,st,net,mode):
    i=t[np.arange(len(z)),z.argmax(1)];j=st.argmax(1);rr=np.flatnonzero(i!=j)
    if not len(rr):return i,j,rr,None
    a=i[rr].astype('i4');c=j[rr].astype('i4');top=t[rr];b=base[rr];full=b.copy();prior=np.take_along_axis(b,top,1);after=z[rr]
    after=after+(logsumexp(prior,1)-logsumexp(after,1))[:,None]
    np.put_along_axis(full,top,after,1);x=raw[rr];ss=s[rr];r=np.arange(len(rr))
    ff=[a,c,a*53+c]
    for q in (full,st[rr],team[rr],pub[rr]):
        ff.append(short_features(q,np.partition(q,-2,axis=1)[:,-1]-np.partition(q,-2,axis=1)[:,-2],a,c))
    if mode!='score':
        d=x[:,1];nr=(d!=0).sum(1);sz=x[:,2]
        ff.extend([nr,(d>0).sum(1),(d<0).sum(1),(sz<96).sum(1),np.log1p(ss[:,:4]),np.log1p(ss[:,20]),
            np.log1p(sz.sum(1)),np.log1p(np.maximum(0,ss[:,:2].sum(1)-sz.sum(1)))])
    if mode=='probe':
        for keep in (8,16,24):
            xx=x.copy();xx[:,:,keep:]=0;q=logits(net,xx,ss)
            ff.extend([short_features(q,q[r,c]-st[rr,c]-(q[r,a]-st[rr,a]),a,c),q.argmax(1)==a,q.argmax(1)==c])
    return i,j,rr,np.column_stack(ff).astype('f4')

def raw_arrays(part):
    if part=='spare':
        root=P/'cache/spare';return None,read(root,'X'),read(root,'s')
    ix,x,s,e=source(part);return ix,x,s

def cache(part):
    root=P/'cache'/part;path=root/'chooser_views.npz'
    with (root/'chooser.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        if not path.exists():
            t,z=adjusted(part);st=portable(part);base,team,pub=[read(root,k) for k in ('score','z','v')]
            ix,x,s=raw_arrays(part);net=AppClassifier(package_for(STUDENT)).net
            ids=[];teacher=[];student=[];v=[]
            for lo in range(0,len(base),2048):
                sl=slice(lo,lo+2048);raw=sl if ix is None else ix[sl]
                i,j,rr,f=make(x[raw],s[raw],base[sl],team[sl],pub[sl],t[sl],z[sl],st[sl],net,'probe')
                if len(rr):ids.append(rr+lo);v.append(f)
                teacher.append(i.astype('u1'));student.append(j.astype('u1'))
            np.savez(path,rows=np.concatenate(ids),features=np.concatenate(v),teacher=np.concatenate(teacher),student=np.concatenate(student))
    with np.load(path) as a:return dict(a)
# Number of columns added before the three controlled packet-prefix probes.
WIDTH={'score':31,'shape':42}
def fit():
    modes=['score','shape','probe']
    datasets=[cache(p) for p in ('spare','fresh_calibration','valid')]
    labels=[read(P/'cache'/p,'y') for p in ('spare','fresh_calibration','valid')]
    info=json.loads((P/'cache/spare/cohort_ready.json').read_text());natural=np.array(info['all_eligible'],'f8');natural/=natural.sum()
    y=np.concatenate(labels[:2]);weight=(len(y)*natural)/(np.bincount(y,minlength=53)+.1)
    tr=[];target=[];w=[]
    for p,l in zip(datasets[:2],labels[:2]):
        rows=p['rows'];yy=l[rows];tr.append(p['features']);target.append(np.where(p['student'][rows]==yy,1,np.where(p['teacher'][rows]==yy,0,2)));w.append(weight[yy])
    xx=np.concatenate(tr);yy=np.concatenate(target);w=np.concatenate(w);val=datasets[2];rr=val['rows'];vy=labels[2]
    for mode in modes:
        path=P/'runs'/('chooser_'+mode);path.mkdir(exist_ok=True)
        if (path/'lock.json').exists():continue
        end=WIDTH.get(mode,xx.shape[1]);ds=lgb.Dataset(xx[:,:end],label=yy,weight=w/w.mean(),categorical_feature=[0,1,2])
        model=lgb.train(dict(objective='multiclass',num_class=3,num_leaves=19,min_data_in_leaf=110,
            learning_rate=.04,feature_fraction=.83,bagging_fraction=.85,bagging_freq=1,cat_smooth=35,min_data_per_group=40,
            max_bin=71,num_threads=2,force_col_wise=True,seed=281719,verbosity=-1),ds,num_boost_round=230)
        model.save_model(str(path/'model.txt'));opts=[]
        for trees in (40,110,230):
            prob=model.predict(val['features'][:,:end],num_iteration=trees,num_threads=1);gain=prob[:,1]-prob[:,0]
            for cut in (-.12,-.05,0.,.06,.15,.3,2.):
                p=val['teacher'].copy();use=gain>cut;p[rr[use]]=val['student'][rr[use]];v=measure(vy,p)
                opts.append(dict(trees=trees,cut=cut,acc=v['accuracy'],f1=v['macro_f1']))
        o=max(opts,key=lambda a:(a['acc'],a['f1']));dump(path/'lock.json',dict(parent=PARENT,anchor=ANCHOR,student=STUDENT,mode=mode,end=end,choice=o,options=opts,train_disagreements=len(yy),
            observed_upper_if_correct_choice=float(((val['student']==vy)|(val['teacher']==vy)).mean())))
        print('disagreement routing',mode,o,flush=True)
def load(path):
    cfg=json.loads((path/'lock.json').read_text());return cfg,lgb.Booster(model_file=str(path/'model.txt')),AppClassifier(package_for(cfg['student'])).net
def direct(raw,s,base,team,pub,top,z,cfg,model,net):
    st=logits(net,raw,s);i,j,rr,f=make(raw,s,base,team,pub,top,z,st,net,cfg['mode'])
    if len(rr):
        p=model.predict(f[:,:cfg['end']],num_iteration=cfg['choice']['trees'],num_threads=1);r=rr[p[:,1]-p[:,0]>cfg['choice']['cut']];i[r]=j[r]
    return i
def apply(part,mode):
    cfg,net,_=load(P/'runs'/('chooser_'+mode));c=cache(part);r=c['rows']
    pr=net.predict(c['features'][:,:cfg['end']],num_iteration=cfg['choice']['trees'],num_threads=2)
    sel=r[pr[:,1]-pr[:,0]>cfg['choice']['cut']];a=c['teacher'].copy();a[sel]=c['student'][sel];return a
if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):
        if len(sys.argv)>1:
            for p in sys.argv[1:]:cache(p)
        else:fit()

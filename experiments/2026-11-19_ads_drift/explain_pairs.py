"""Test which visible packet landmarks distinguish the actual families behind Ads errors."""
from shared import *
from sequence import source
from measurement import family
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import roc_auc_score
import joblib
D=P/'family_rules';D.mkdir(exist_ok=True)
TASKS={'ads_default':('google-ads','default-background'),'ads_google_bg':('google-ads','google-background'),
       'measurement_analytics':(1,2),'measurement_app_analytics':(1,3),'measurement_ad_quality':(1,4)}
def parts(part):
    rt=P/'cache'/part;ix,x,s,e=source(part);truth=read(rt,'y')
    f=rt/'audit_subtype.npy';sub=np.load(f,mmap_mode='r') if f.is_file() else read(rt,'subtype')
    typ=family(sub,truth);score=read(rt,'score');tops=[]
    for lo in range(0,len(score),8192):
        arr=score[lo:lo+8192];top=np.argsort(-arr,kind='stable')[:,:2];ss=np.take_along_axis(arr,top,1)
        tops.append(np.where((ss[:,0]-ss[:,1])<=5,top.min(1)*53+top.max(1),-1))
    return ix,x,s,truth,typ,np.concatenate(tops)
def select(task,data,quota=None):
    ix,x,s,y,f,pair=data;a,b=TASKS[task]
    if isinstance(a,str):
        ai,bi=map(LABELS.index,[a,b]);either=(y==ai)|(y==bi);keep=either&(pair==min(ai,bi)*53+max(ai,bi));target=y==ai
    else:keep=(f==a)|(f==b);target=f==a
    ii=np.flatnonzero(keep);rng=np.random.default_rng(92800)
    if quota is not None:
        aa=ii[target[ii]];bb=ii[~target[ii]];ii=np.sort(np.r_[rng.choice(aa,min(len(aa),quota),False),rng.choice(bb,min(len(bb),quota),False)])
    return ii,target[ii]

from packet_landmarks import landmarks

def mats(d,ids):
    ix,x,s,_,_,_=d;v=[]
    for lo in range(0,len(ids),8192):
        q=ix[ids[lo:lo+8192]];a,names,count=landmarks(x[q],s[q]);v.append(a)
    return np.concatenate(v),names,count

def rule(tree,names,node):
    t=tree.tree_;parent={int(v):(i,d) for i,(l,r) in enumerate(zip(t.children_left,t.children_right)) for v,d in ((l,'≤'),(r,'>')) if v>=0};conds=[]
    while node:
        src,sign=parent[node];conds.append([names[t.feature[src]],sign,float(t.threshold[src])]);node=src
    return conds[::-1]

def fit():
    cfg={};data=[parts(part) for part in ['train','trainplus']]
    for task in TASKS:
        features=[];ys=[]
        for d in data:
            ids,y=select(task,d,45000);f,names,basic=mats(d,ids);features.append(f);ys.append(y)
        x=np.concatenate(features);y=np.concatenate(ys);cfg[task]={}
        if len(np.unique(y))!=2:continue
        for k,end in [('basic',basic),('landmark',len(names))]:
            net=DecisionTreeClassifier(max_depth=3,min_samples_leaf=max(100,len(y)//110),class_weight='balanced',random_state=52711).fit(x[:,:end],y)
            leaf=net.apply(x[:,:end]);nodes=np.unique(leaf);frac=[]
            for a in nodes:
                pick=leaf==a;pa=(pick&y).sum()/y.sum();pb=(pick&~y).sum()/(~y).sum()
                frac.append(pa/(pa+pb))
            selected=[int(nodes[np.argmax(frac)]),int(nodes[np.argmin(frac)])]
            joblib.dump(net,D/(task+'_'+k+'.joblib'));cfg[task][k]=dict(end=end,n=len(y),trained_per_class=[int(y.sum()),int((~y).sum())],nodes=selected,rules=[rule(net,names,v) for v in selected])
    dump(D/'lock.json',cfg)
def run(part):
    d=parts(part);cfg=json.loads((D/'lock.json').read_text());day=read(folder('test'),'day') if part=='test' else read(P/'cache'/part,'day')
    out={}
    for task in TASKS:
        ids,y=select(task,d);x,names,basic=mats(d,ids);out[task]={};dates=day[ids];n=len(np.unique(dates));di=np.unique(dates,return_inverse=True)[1]
        draw=np.vstack([np.ones(n),np.random.default_rng(44215).multinomial(n,np.full(n,1/n),size=1100)])
        groups=[('all',np.ones(len(y),bool)),('20_29',(x[:,0]>=20)&(x[:,0]<30)),('30',x[:,0]==30)]
        for what,pick in groups:
            yy=y[pick];rr=di[pick];table={};saved={}
            if min(yy.sum(),(~yy).sum())<15:continue
            for m in ('basic','landmark'):
                c=cfg[task][m];net=joblib.load(D/(task+'_'+m+'.joblib'));f=x[pick,:c['end']];p=net.predict(f);v=net.predict_proba(f)[:,1]
                recall=[]
                for side in (True,False):
                    allrows=np.bincount(rr[yy==side],minlength=n);right=np.bincount(rr[(p==yy)&(yy==side)],minlength=n)
                    recall.append((draw@right)/np.maximum(1,draw@allrows))
                bal=np.mean(recall,0);saved[m]=bal;leaf=net.apply(f);summ=[]
                for a in c['nodes']:
                    z=leaf==a;summ.append(dict(n=int(z.sum()),first_label=int((z&yy).sum()),second_label=int((z&~yy).sum())))
                table[m]=dict(auc=roc_auc_score(yy,v),balanced_accuracy=bal[0],recalls=[e[0] for e in recall],leaves=summ)
            delta=100*(saved['landmark']-saved['basic'])
            out[task][what]=dict(first_label=int(yy.sum()),second_label=int((~yy).sum()),methods=table,balanced_gain_pp=delta[0],day95_pp=np.quantile(delta[1:],[.025,.975]))
    dump(D/(part+'.json'),out);print('interpretable family signatures',part,[(k,round(v['all']['balanced_gain_pp'],2)) for k,v in out.items() if 'all' in v],flush=True)
if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):
        if not (D/'lock.json').exists():fit()
        for part in sys.argv[1:]:run(part)

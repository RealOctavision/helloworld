"""Distil a teacher's pairwise margins into small, vectorized depth-two lookup trees."""
from shared import *
from slim import PacketOrder,package_for,AppClassifier,D
from student_tune import publish
from graph_scan import scan
from sequence import source
from torch import nn
from scipy.special import expit,logsumexp
import lightgbm as lgb
import fcntl

TREES=96
@torch.inference_mode()
def prepare(part,base):
    r=P/'cache'/part;flag=r/('portable_'+base+'_ready.json')
    with (r/('portable_'+base+'.lock')).open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        if flag.exists():return
        if part=='spare':x=read(r,'X');s=read(r,'s');ids=np.arange(len(x))
        else:ids,x,s,_=source(part)
        net=AppClassifier(package_for(base)).net;order=PacketOrder();outputs={}
        for lo in range(0,len(ids),512):
            ix=ids[lo:lo+512];xx=torch.from_numpy(x[ix].astype('f4'));ss=torch.from_numpy(s[ix].astype('f4'))
            z=net(xx,ss).numpy();shape=order(xx,ss).half().numpy()
            for k,v in [('logits',z),('order',shape)]:save_block(outputs,r,'portable_'+base+'_'+k,lo,v,len(ids))
        for val in outputs.values():val.flush()
        dump(flag,dict(rows=len(ids)))

def data(part,base):
    r=P/'cache'/part;z=read(r,'portable_'+base+'_logits')
    order=np.argsort(-z,axis=1,kind='stable')[:,:2];a=order.min(1);b=order.max(1);row=np.arange(len(z))
    gap=z[row,a]-z[row,b];return z,read(r,'portable_'+base+'_order'),a*53+b,gap

def flatten(tree):
    features=np.zeros(3,'i2');threshold=np.zeros(3,'f4');leaves=np.zeros(4,'f4')
    def walk(node,index,depth):
        if 'leaf_value' in node:
            start=(index+1)*(2**(2-depth))-4;leaves[start:start+2**(2-depth)]=node['leaf_value'];return
        assert depth<2 and node['decision_type']=='<='
        features[index]=node['split_feature'];threshold[index]=node['threshold'];walk(node['left_child'],index*2+1,depth+1);walk(node['right_child'],index*2+2,depth+1)
    walk(tree,0,0);return features,threshold,leaves

class LookupNet(nn.Module):
    def __init__(self,base,group,features,threshold,leaves,mix):
        super().__init__();self.base=base;self.order=PacketOrder();self.mix=float(mix)
        for n,a in [('group',group),('cols',features),('cut',threshold),('leaf',leaves)]:self.register_buffer(n,torch.from_numpy(a))
    def forward(self,x,s):
        b=self.base(x,s);top=torch.argsort(b,dim=1,descending=True,stable=True)[:,:2]
        left=top.min(1).values;right=top.max(1).values;pair=self.group[(left*53+right)].long()
        gap=b.gather(1,left[:,None])-b.gather(1,right[:,None]);f=torch.cat([gap,self.order(x,s).half().float()],1)
        col=self.cols[pair].long();cut=self.cut[pair];leaf=self.leaf[pair]
        right0=(f.gather(1,col[:,:,0])>cut[:,:,0]).long()
        left1=f.gather(1,col[:,:,1])>cut[:,:,1];right1=f.gather(1,col[:,:,2])>cut[:,:,2]
        step=right0*2+torch.where(right0.bool(),right1,left1).long()
        delta=leaf.gather(2,step[:,:,None]).squeeze(2).sum(1)*self.mix
        return b.scatter_add(1,torch.stack([left,right],1),torch.stack([delta/2,-delta/2],1))

def fit(base,mode):
    tag=base+'_table_'+mode;target=D/tag
    if target.with_suffix('.done.json').exists():return
    for part in ['spare','valid']:prepare(part,base)
    r=P/'cache/spare';scan('spare','aligned_mid');z,f,keys,gap=data('spare',base);truth=read(r,'y')
    vz,vf,vkeys,vgap=data('valid',base);vy=read(P/'cache/valid','y')
    pop=json.loads((r/'cohort_ready.json').read_text());rate=np.array(pop['all_eligible'])/pop['support'];w=rate[truth]
    wrong=(z.argmax(1)!=truth)&(np.abs(gap)<9)
    a=keys//53;b=keys%53;onpair=(a==truth)|(b==truth)
    counts=np.bincount(keys[wrong&onpair],weights=w[wrong&onpair],minlength=53*53);opts=np.argsort(-counts,kind='stable')[:96]
    tq=read(r,'score').copy();top=np.argsort(-tq,axis=1,kind='stable')[:,:4];old=np.take_along_axis(tq,top,1);lifted=old+read(r,'graph_aligned_mid_choice')
    lifted+=logsumexp(old,1,keepdims=True)-logsumexp(lifted,1,keepdims=True);np.put_along_axis(tq,top,lifted,axis=1)
    group=np.zeros(53*53,'i2');cols=np.zeros((97,TREES,3),'i2');cuts=np.zeros((97,TREES,3),'f4');values=np.zeros((97,TREES,4),'f4');delta=np.zeros(len(vy),'f4')
    count=0;student_prior=0
    for k in opts:
        i,j=divmod(int(k),53);ix=np.flatnonzero((keys==k)&onpair&(np.abs(gap)<10));y=truth[ix]==i
        if min(y.sum(),(~y).sum())<25:continue
        teacher=expit(tq[ix,i]-tq[ix,j]);lab=y if mode=='gold' else teacher if mode=='soft' else .5*y+.5*teacher
        x=np.column_stack([gap[ix],f[ix].astype('f4')]);wt=w[ix];ds=lgb.Dataset(x,label=lab.astype('f4'),weight=wt/wt.mean(),init_score=gap[ix].astype('f8'))
        tree=lgb.train(dict(objective='cross_entropy',learning_rate=.085,num_leaves=4,max_depth=2,min_data_in_leaf=max(12,min(90,len(ix)//120)),
            max_bin=63,feature_fraction=.72,bagging_fraction=.9,bagging_freq=1,num_threads=1,verbosity=-1,force_col_wise=True,seed=13470),ds,num_boost_round=TREES)
        nodes=[flatten(t['tree_structure']) for t in tree.dump_model()['tree_info']]
        count+=1;group[k]=count
        for col,buf in zip(zip(*nodes),(cols,cuts,values)):buf[count,:len(nodes)]=np.stack(col)
        val=np.flatnonzero(vkeys==k)
        if len(val):
            h=np.column_stack([vgap[val],vf[val].astype('f4')]);pred=tree.predict(h,raw_score=True,num_threads=1)
            # Reproduce sklearn/LightGBM feature thresholds using the actual
            # stored buffers. Inputs are finite and all splits are numerical.
            cc=cols[count];ct=cuts[count];lf=values[count]
            first=h[:,cc[:,0]]>ct[:,0];child=np.where(first,h[:,cc[:,2]]>ct[:,2],h[:,cc[:,1]]>ct[:,1]);idx=first.astype('i4')*2+child.astype('i4')
            check=lf[np.arange(TREES)[None,:],idx].sum(1);assert np.max(abs(pred-check))<.06
            delta[val]=check
    opts=[];ii=vkeys//53;jj=vkeys%53
    for mix in (0,.35,.65,1.,1.3,1.65):
        pred=np.where(vgap+mix*delta>=0,ii,jj);m=measure(vy,pred);opts.append(dict(mix=mix,acc=m['accuracy'],f1=m['macro_f1']))
    best=max(opts,key=lambda a:a['acc'])
    model=LookupNet(AppClassifier(package_for(base)).net,group,cols[:count+1],cuts[:count+1],values[:count+1],best['mix']).eval()
    path=target.with_suffix('.quicmodel');agree=publish(model,path);pp=AppClassifier(path);ix,x,s,_=source('valid')
    actual=np.concatenate([pp.predict(x[a],s[a]) for a in np.array_split(ix,60)]);m=measure(vy,actual)
    dump(target.with_suffix('.done.json'),dict(choice=best,full_dev_accuracy=m['accuracy'],full_dev_macro_f1=m['macro_f1'],bytes=path.stat().st_size,
        parity97=agree,edges=count,trees=TREES,source='verified gold or out-of-fit four-candidate teacher on 338001 reserved training examples',
        old_package=base,mode=mode,options=opts))
    print('portable pair table',tag,best,m['accuracy'],m['macro_f1'],path.stat().st_size,flush=True)
if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):
        for mode in sys.argv[2:]:
            with fit_slot():fit(sys.argv[1],mode)

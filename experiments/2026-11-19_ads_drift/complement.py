"""Recover a teacher's out-of-shortlist mistakes with a separately trained portable student."""
from shared import *
from slim import AppClassifier, package_for
from graph_scan import scan
from sequence import source
import fcntl,hashlib

STUDENT='distilled_tuned_boundary'
WEIGHTS=(0.,.12,.25,.42,.65,1.)
BINS=np.array([.4,1.,2.2,4.8],'f4')

@torch.inference_mode()
def logits(net,x,s):
    return net(torch.from_numpy(np.ascontiguousarray(x,dtype='f4')),torch.from_numpy(np.ascontiguousarray(s,dtype='f4'))).numpy()

def portable(part):
    root=P/'cache'/part;name='companion_'+STUDENT;flag=root/(name+'_ready.json')
    other=root/('portable_'+STUDENT+'_ready.json')
    if other.exists():return read(root,'portable_'+STUDENT+'_logits')
    with (root/(name+'.lock')).open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        if not flag.exists():
            if part=='spare':
                x=read(root,'X');s=read(root,'s');ix=np.arange(len(x))
            else:ix,x,s,_=source(part)
            net=AppClassifier(package_for(STUDENT)).net;store={}
            for lo in range(0,len(ix),512):
                rows=ix[lo:lo+512];save_block(store,root,name,lo,logits(net,x[rows],s[rows]),len(ix))
            store[name].flush();dump(flag,dict(rows=len(ix),student=STUDENT,sha256=hashlib.sha256(package_for(STUDENT).read_bytes()).hexdigest()))
        return read(root,name)

def adjusted(base,delta):
    top=np.argsort(-base,axis=1,kind='stable')[:,:4];scores=base-base.max(1,keepdims=True)
    result=np.take_along_axis(scores,top,1)+delta
    np.put_along_axis(scores,top,result-result.max(1,keepdims=True),1)
    return scores

def compare(teacher,student,weight):
    best=teacher.argmax(1);student=student-student.max(1,keepdims=True)
    candidate=(teacher+weight*student).argmax(1);r=np.arange(len(best))
    tgap=teacher[r,best]-teacher[r,candidate];sgap=student[r,candidate]-student[r,best]
    cell=np.searchsorted(BINS,tgap)*5+np.searchsorted(BINS,sgap)
    return best,candidate,cell

def array(parts,anchor):
    root=P/'cache'/parts;scan(parts,anchor)
    return read(root,'score'),read(root,'graph_'+anchor+'_choice'),portable(parts)

def keys(a,b,c):
    return np.asarray((a*53+b)*25+c,'i4')

def tables(a,b,c,w,y):
    changes=a!=b;a,b,c,w,y=[v[changes] for v in (a,b,c,w,y)]
    # Global confidence cells regularize each ordered service pair toward
    # the population risk of the same margin configuration.
    yy=(b==y).astype('f8')-(a==y).astype('f8')
    w=w/w.mean() if len(w) else w
    bg=np.bincount(c,weights=w*yy,minlength=25)/(np.bincount(c,weights=w,minlength=25)+12)
    key=keys(a,b,c);n=np.bincount(key,weights=w,minlength=53*53*25)
    v=np.bincount(key,weights=w*yy,minlength=len(n))
    sq=np.bincount(key,weights=w*w,minlength=len(n))
    eff=n*n/np.maximum(sq,1.e-10)
    mean=v/np.maximum(n,1.e-10)
    return ((mean*eff+20*np.tile(bg,53*53))/(eff+20)).reshape(53,53,25).astype('f4')

def pairs(arr,weight):
    base,delta,student=arr;lst=[[],[],[]]
    for lo in range(0,len(base),8192):
        sl=slice(lo,lo+8192);r=compare(adjusted(base[sl],delta[sl]),student[sl],weight)
        for bucket,val in zip(lst,r):bucket.append(val)
    return [np.concatenate(v) for v in lst]

def fit(anchor):
    name='complement_'+anchor;dst=P/'runs'/name;dst.mkdir(exist_ok=True)
    if (dst/'lock.json').exists():return
    va=array('valid',anchor);tr=array('spare',anchor)
    y=read(P/'cache/valid','y');t=read(P/'cache/spare','y')
    sampling=json.loads((P/'cache/spare/cohort_ready.json').read_text())
    w=(np.array(sampling['all_eligible'])/sampling['support'])[t]
    opts=[];lookup=[]
    for i,gain in enumerate(WEIGHTS):
        a,b,c=pairs(va,gain)
        met=measure(y,b);opts.append(dict(weight=gain,mode='uniform',index=i,acc=met['accuracy'],f1=met['macro_f1']))
        if gain==0:lookup.append(np.zeros((53,53,25),'f4'));continue
        ta,tb,tc=pairs(tr,gain);tab=tables(ta,tb,tc,w,t);lookup.append(tab)
        for cut in (-.025,0.,.035):
            out=np.where(tab[a,b,c]>=cut,b,a);m=measure(y,out)
            opts.append(dict(weight=gain,mode='conditional',index=i,cut=cut,acc=m['accuracy'],f1=m['macro_f1']))
    np.savez_compressed(dst/'risk.npz',tables=np.stack(lookup))
    uniform=max((o for o in opts if o['mode']=='uniform'),key=lambda o:(o['acc'],o['f1']))
    opt=max(opts,key=lambda o:(o['acc'],o['f1']))
    cfg=dict(student=STUDENT,anchor=anchor,choice=opt,uniform=uniform,options=opts)
    dump(dst/'lock.json',cfg)
    ctrl=P/'runs'/('complement_'+anchor+'_uniform');ctrl.mkdir(exist_ok=True)
    dump(ctrl/'lock.json',dict(student=STUDENT,anchor=anchor,choice=uniform,options=[z for z in opts if z['mode']=='uniform']))
    print('student complement',anchor,opt,uniform,flush=True)

def load(path):
    cfg=json.loads((path/'lock.json').read_text());opt=cfg['choice']
    table=None
    if opt['mode']=='conditional':
        with np.load(path/'risk.npz') as f:table=f['tables'][opt['index']]
    return cfg,opt,table

def select(base,delta,student,opt,table):
    a,b,c=compare(adjusted(base,delta),student,opt['weight'])
    return b if table is None else np.where(table[a,b,c]>=opt['cut'],b,a)

def apply(part,name):
    cfg,opt,table=load(P/'runs'/('complement_'+name));raw=array(part,cfg['anchor']);pred=np.empty(len(raw[0]),'u1')
    for lo in range(0,len(pred),8192):
        sl=slice(lo,lo+8192);pred[sl]=select(*[a[sl] for a in raw],opt,table)
    return pred
if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):
        if sys.argv[1]=='cache':
            for part in sys.argv[2:]:portable(part)
        else:
            for anchor in sys.argv[1:]:fit(anchor)

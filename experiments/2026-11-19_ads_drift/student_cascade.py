"""Two quantized students in a single archive, with per-flow conditional execution."""
from shared import *
from slim import AppClassifier, package_for, D
from complement import portable,STUDENT
from io import BytesIO
from sequence import source
import zipfile
from torch import nn

LIGHT='compact_tuned_boundary'

class ConditionalStudent(nn.Module):
    def __init__(self,light,heavy,threshold:float,weight:float):
        super().__init__()
        self.light=light
        self.heavy=heavy
        self.threshold=threshold
        self.weight=weight

    def forward(self,x:torch.Tensor,s:torch.Tensor)->torch.Tensor:
        light=self.light(x,s)
        values=torch.topk(light,2,dim=1).values
        take=(values[:,0]-values[:,1])<self.threshold
        rows=torch.nonzero(take).flatten()
        if rows.numel()>0:
            heavier=self.heavy(torch.index_select(x,0,rows),torch.index_select(s,0,rows))
            both=heavier+self.weight*torch.index_select(light,0,rows)
            return torch.index_copy(light,0,rows,both)
        return light

def package(light,heavy,opt,out):
    names={'light':light,'heavy':heavy}
    actual=[AppClassifier(package_for(v)).net for v in names.values()]
    wrapper=torch.jit.script(ConditionalStudent(*actual,float(opt['threshold']),float(opt['weight'])).eval())
    tensors={};quant=[]
    for prefix,path in names.items():
        with zipfile.ZipFile(package_for(path)) as archive:
            info=json.loads(archive.read('model.json'))
            quant.extend(prefix+'.'+k for k in info['quantized'])
            with np.load(BytesIO(archive.read('weights.npz')),allow_pickle=False) as weights:
                tensors.update({prefix+'.'+k:weights[k] for k in weights.files})
    state=wrapper.state_dict()
    assert all(k in tensors for k in state)
    with torch.no_grad():
        for t in state.values():t.zero_()
    graph=BytesIO();torch.jit.save(wrapper,graph)
    arrays=BytesIO();np.savez(arrays,**tensors)
    with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        archive.writestr('model.json',json.dumps(dict(kind='conditional distilled students',classes=LABELS,quantized=quant,
            light=light,heavy=heavy,threshold=opt['threshold'],weight=opt['weight'],runtime='conditional FP32 CPU, INT8 weight storage')))
        archive.writestr('graph.pt',graph.getvalue());archive.writestr('weights.npz',arrays.getvalue())

@torch.inference_mode()
def light_logits(part):
    r=P/'cache'/part
    if (r/('portable_'+LIGHT+'_ready.json')).exists():return read(r,'portable_'+LIGHT+'_logits')
    file=r/('cascade_'+LIGHT+'.npy')
    if file.exists():return np.load(file,mmap_mode='r')
    ix,x,s,_=source(part);m=AppClassifier(package_for(LIGHT)).net
    out=[]
    for lo in range(0,len(ix),512):
        at=ix[lo:lo+512];out.append(m(torch.from_numpy(x[at].astype('f4')),torch.from_numpy(s[at].astype('f4'))).numpy())
    temp=file.with_suffix('.tmp.npy');np.save(temp,np.concatenate(out));temp.replace(file)
    return np.load(file,mmap_mode='r')

def fit():
    part='valid';root=P/'cache'/part;y=read(root,'y');compact=light_logits(part);heavy=portable(part)
    top=np.partition(compact,-2,axis=1)[:,-2:];margin=top[:,1]-top[:,0];early=compact.argmax(1)
    options=[];allpred={}
    for weight in (0.,.08,.16,.27,.42,.65):
        full=(heavy+weight*compact).argmax(1)
        for threshold in (2.,4.,6.,8.,10.,14.,1.e6):
            take=margin<threshold;pred=np.where(take,full,early);r=measure(y,pred)
            opt=dict(weight=weight,threshold=threshold,promoted=float(take.mean()),acc=r['accuracy'],f1=r['macro_f1'])
            options.append(opt);allpred[(weight,threshold)]=pred
    best=max(options,key=lambda a:(a['acc'],a['f1'],-a['promoted']))
    fast=min([opt for opt in options if opt['acc']>=best['acc']-.001 and opt['f1']>=best['f1']-.002],key=lambda a:(a['promoted'],-a['acc']))
    for name,opt in [('cascade_accuracy',best),('cascade_fast',fast)]:
        path=package_for(name);package(LIGHT,STUDENT,opt,path)
        net=AppClassifier(path);ix,x,s,_=source(part);out=np.concatenate([net.predict(x[at],s[at]) for at in np.array_split(ix,60)])
        p=allpred[opt['weight'],opt['threshold']];d=int((out!=p).sum());assert d<12,d
        # Exercise the empty-promotion and all-promotion single-flow branches.
        for row in (int(np.argmin(margin)),int(np.argmax(margin))):
            at=ix[row:row+1];assert net.predict(x[at],s[at])[0]==out[row]
        r=measure(y,out)
        dump(D/(name+'.done.json'),dict(choice=opt,options=options,bytes=path.stat().st_size,full_dev_accuracy=r['accuracy'],
            full_dev_macro_f1=r['macro_f1'],checked=len(out),runtime_mismatches=d,
            components=[LIGHT,STUDENT],source='both frozen packages; thresholds on development only'))
        print('portable conditional',name,opt,path.stat().st_size,flush=True)
if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):fit()

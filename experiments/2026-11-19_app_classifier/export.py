"""Export runnable TorchScript topology and packed, per-output-channel weights."""
from io import BytesIO
import json,zipfile
from torch.nn import functional as F
from models import *
from forest import ForestStudent
from finetune import Compact,original
from learn import Residual
from predict import AppClassifier
from rank_student import StudentHead,student_features

def stats(s):
    s=s.clamp_min(0)
    parts=[s[:,:4].log1p()/10]
    for j in (4,12):
        a=s[:,j:j+8];parts+= [a/a.sum(1,keepdim=True).clamp_min(1),a.log1p()/10]
    parts.append(s[:,20:21].log1p()/10)
    for j in (21,29):
        a=s[:,j:j+8];parts+=[a/a.sum(1,keepdim=True).clamp_min(1),a.log1p()/10]
    return torch.cat(parts,1)
def tail(x,s):
    parts=[];size=x[:,2];direction=x[:,1]
    bins=torch.bucketize(size.contiguous(),torch.tensor([16,32,64,128,256,512,1025],device=x.device,dtype=x.dtype),right=True)
    for j,sign in enumerate((1,-1)):
        active=direction==sign;count=active.sum(1);packets=s[:,2+j];unseen=(packets-count).clamp_min(0)
        contrast=(s[:,j]-(size*active).sum(1)).clamp_min(0)
        hist=torch.stack([((bins==i)&active).sum(1) for i in range(8)],1)
        diff=s[:,4+8*j:12+8*j]-hist
        parts.extend([(unseen.log1p()/8)[:,None],(count/packets.clamp_min(1))[:,None],
            (contrast.log1p()/14)[:,None],((contrast/(1+unseen)).log1p()/10)[:,None],torch.sign(diff)*diff.abs().log1p()/8])
    return torch.cat(parts,1)

class Serve(nn.Module):
    def __init__(self,kind,metric):
        super().__init__();self.kind=kind
        if kind.startswith('rank_student_'):
            self.base=Serve("forest_bins","macro_f1")
            record=torch.load(HERE/"runs"/(kind+".pt"),weights_only=True,map_location="cpu")
            self.rank_head=StudentHead();self.rank_head.load_state_dict(record["state"])
            self.register_buffer('lp',record["lp"])
            self.mix=record['arms'][metric]['mix'];self.alpha=record['arms'][metric]['alpha']
        elif kind=='forest_bins':
            rec=torch.load(HERE/'runs/forest_bins.pt',weights_only=True,map_location='cpu')
            self.cnn=original();self.forest=ForestStudent(True);self.forest.load_state_dict(rec['state'])
            self.register_buffer('knots',rec['knots'].contiguous());self.register_buffer('lp',rec['lp'])
            manifest=json.loads((BUNDLE/'manifest.json').read_text())['models']['whole_flow_with_ipt']
            b=json.loads((BUNDLE/manifest['bias_file']).read_text())
            self.register_buffer('bias',torch.tensor(b['bias'],dtype=torch.float32))
            self.register_buffer('bounds',torch.tensor(b['length_boundaries']))
            self.alpha=rec['arms'][metric]['alpha'];self.mix=rec['arms'][metric]['mix']
        elif kind=='student_basic_kd':
            rec=torch.load(HERE/'runs/student_basic_kd_811.pt',weights_only=True,map_location='cpu')
            self.cnn=old_student();self.add=Residual(rec['width'],rec['mode']);self.add.load_state_dict(rec['weights'])
            self.register_buffer('scale',rec['scale']);self.register_buffer('bias',rec['bias']);self.register_buffer('lp',rec['lp'])
            self.alpha=rec['arms'][metric]['alpha']
        else:
            rec=torch.load(HERE/'runs'/f'{kind}_{metric}.pt',weights_only=True,map_location='cpu')
            self.cnn=Compact() if kind.startswith('small') else original();self.cnn.load_state_dict(rec['state'])
            self.register_buffer('lp',rec['lp']);self.alpha=rec['record']['alpha']
    def forward(self,x,s):
        f=stats(s)
        if self.kind.startswith('rank_student_'):
            base=self.base(x,s)
            return base+self.mix*self.rank_head(student_features(x,f,base))-self.alpha*self.lp
        if self.kind=='forest_bins':
            base=self.cnn(x,f)
            code=torch.searchsorted(self.knots,f.T.contiguous(),right=True).T
            tree=self.forest(f,code)
            bias=self.bias[torch.bucketize((x[:,1]!=0).sum(1),self.bounds)]
            return base+.25*self.mix*(tree-base)+bias-self.alpha*self.lp
        if self.kind=='student_basic_kd':
            h=self.cnn.features(x);b=self.cnn.head(h)
            z=self.add(b,torch.cat([h,f,x[:,0].clamp_min(0).log1p()/10],1))
            return z*self.scale+self.bias-self.alpha*self.lp
        if self.kind.startswith('small'):f=torch.cat([f,x[:,0].clamp_min(0).log1p()/10,tail(x,s)],1)
        return self.cnn(x,f)-self.alpha*self.lp

def pack(kind,metric,name):
    setup(2);m=Serve(kind,metric).eval()
    folder=DATA/'calibration';xx=np.load(folder/'X.npy',mmap_mode='r')[:48].astype('f4');ss=np.load(folder/'s.npy',mmap_mode='r')[:48].copy()
    x=torch.from_numpy(xx);s=torch.from_numpy(ss)
    with torch.no_grad():
        ref=m(x,s);traced=torch.jit.trace(m,(x[:7],s[:7]),check_trace=False)
        assert torch.allclose(ref,traced(x,s),rtol=.0001,atol=.0001)
        sd=traced.state_dict();packaged={};quantized=[]
        for key,t in sd.items():
            a=t.detach().cpu().numpy()
            if t.ndim>=2 and key.endswith('.weight') and t.is_floating_point():
                axes=tuple(range(1,a.ndim));scale=np.maximum(np.max(np.abs(a),axis=axes,keepdims=True)/127,1e-12).astype('f4')
                packaged[key]=np.rint(a/scale).clip(-127,127).astype('i1');packaged[key+'__scale']=scale;quantized.append(key)
            else:packaged[key]=a.copy()
        for t in sd.values():t.zero_()
        graph=BytesIO();torch.jit.save(traced,graph);ps=BytesIO();np.savez(ps,**packaged)
    labels=json.loads((BUNDLE/'manifest.json').read_text())['classes']
    manifest=dict(kind=kind,metric=metric,classes=labels,quantized=quantized,parameters=sum(p.numel() for p in m.parameters()),runtime='FP32 CPU; int8 per-output-channel stored weights')
    path=HERE/'deploy'/name;path.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        z.writestr('model.json',json.dumps(manifest));z.writestr('graph.pt',graph.getvalue());z.writestr('weights.npz',ps.getvalue())
    loaded=AppClassifier(path);pred=loaded.predict(xx,ss)
    assert len(pred)==len(xx) and (pred==ref.argmax(1).numpy()).mean()>=.96
    print(kind,path.stat().st_size,flush=True)
if __name__=='__main__':pack(*sys.argv[1:])

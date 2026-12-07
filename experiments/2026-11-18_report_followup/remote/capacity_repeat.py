"""R08 same-capacity control of independently fine-tuned mixed-month seeds."""
from pathlib import Path
import sys,json,time,hashlib,math,gc,os,argparse
import numpy as np,torch,xgboost as xgb
from torch.nn import functional as F
H=Path('/content/revision53');sys.path.insert(0,str(H))
from core import setup,calibration
from context_model import ContextClassifier
from features import packet_features,stats69
from fit_bias import fit
from temporal_matched import load,metric,dump
D=H/'matched';O=H/'capacity';O.mkdir(exist_ok=True)
def digest(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def root(seed):return D/('results' if seed==9511 else f'results_s{seed}')/'mixed'
def create(seed,control=False):
    folder=O/str(seed) if control else root(seed)/'whole';ck=torch.load(folder/'model.pt',map_location='cpu',weights_only=True);m=ContextClassifier(ck['config'],'with_ipt').cuda();m.load_state_dict(ck['state']);m.eval();projection=ck.get('projection');projection=projection.numpy() if projection is not None else None
    tree=xgb.Booster();tree.load_model(root(seed)/'whole/tree.ubj');tree.set_param({'device':'cuda','nthread':2});bias=np.array(json.loads((folder/'frozen.json').read_text())['selected']['bias']);return m,projection,tree,bias
@torch.inference_mode()
def logits(m,projection,tree,d):
    out=np.empty((len(d['y']),53),'f4');m.eval()
    for lo in range(0,len(out),8192):
        xx=np.array(d['X'][lo:lo+8192],dtype='f4');ss=np.array(d['s'][lo:lo+8192],dtype='f4');parts=[]
        for j in range(0,len(xx),2048):
            f=stats69(ss[j:j+2048],'with_ipt') if projection is None else packet_features(xx[j:j+2048],'with_ipt')@projection
            parts.append(m(torch.as_tensor(xx[j:j+2048],device='cuda'),torch.as_tensor(f,device='cuda')).cpu().numpy())
        t=tree.predict(xgb.DMatrix(stats69(ss,'with_ipt'),nthread=2),output_margin=True);out[lo:lo+len(xx)]=.75*np.concatenate(parts)+.25*t
    assert np.isfinite(out).all();return out
def train(seed):
    setup(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    o=O/str(seed);o.mkdir(exist_ok=True)
    if (o/'result.json').exists():return
    started=time.monotonic();source=root(seed);ck=torch.load(source/'first30/model.pt',map_location='cpu',weights_only=True);config=dict(seed=seed,readout='position',bn_mode='train',context_scope='stats',context_seed=seed)
    m=ContextClassifier(config,'with_ipt').cuda();m.base.load_state_dict(ck['state']);initial=hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in m.state_dict().values())).hexdigest();joint=json.loads((source/'whole/protocol.json').read_text());assert initial==joint['initial_state_sha256']
    td=load('train_mixed');x=np.asarray(td['X'],dtype='f4');y=np.array(td['y'],dtype='i8');width=packet_features(x[:1],'with_ipt').shape[1];assert width==265
    projection=np.random.default_rng(20261116).normal(size=(width,69)).astype('f4')/math.sqrt(width);f=np.empty((len(y),69),'f4')
    for lo in range(0,len(y),32768):f[lo:lo+32768]=packet_features(x[lo:lo+32768],'with_ipt')@projection
    ready=json.loads((D/'ready.json').read_text());q=np.array(ready['common_sample_prior']);buckets=[np.flatnonzero(y==c) for c in range(53)];lrs=[5e-5,5e-4]
    opt=torch.optim.AdamW([dict(params=m.base.parameters(),lr=lrs[0]),dict(params=[p for n,p in m.named_parameters() if not n.startswith('base.')],lr=lrs[1])],weight_decay=.01)
    rng=np.random.default_rng(seed);torch.manual_seed(seed);order=hashlib.sha256();label_order=hashlib.sha256();parameters=sum(p.numel() for p in m.parameters());assert parameters==joint['parameters']
    dump(o/'protocol.json',dict(seed=seed,kind='capacity',initial_state_sha256=initial,parameters=parameters,train_rows=len(y),steps=16000,batch=128,lrs=lrs,projection_seed=20261116,projection_width=width,tree_sha256=digest(source/'whole/tree.ubj'),source_sha256=digest(__file__),fresh_opened=False))
    for step in range(1,16001):
        labels=np.minimum(np.searchsorted(np.cumsum(q),rng.random(128)),52);u=rng.random(128);j=np.array([buckets[c][min(int(v*len(buckets[c])),len(buckets[c])-1)] for c,v in zip(labels,u)]);order.update(j.tobytes());label_order.update(labels.tobytes());m.train();rate=min(1,step/500)*(.01+.99*(1+math.cos(math.pi*step/16000))/2)
        for pg,lr in zip(opt.param_groups,lrs):pg['lr']=lr*rate
        loss=F.cross_entropy(m(torch.as_tensor(x[j],device='cuda'),torch.as_tensor(f[j],device='cuda')),torch.as_tensor(y[j],device='cuda'));opt.zero_grad(set_to_none=True);loss.backward();norm=torch.nn.utils.clip_grad_norm_(m.parameters(),5);opt.step()
        if step%1000==0:assert torch.isfinite(loss) and torch.isfinite(norm);print('CAPACITY_TRAIN',seed,step,round(time.monotonic()-started,1),flush=True)
    jr=json.loads((source/'whole/result.json').read_text());assert order.hexdigest()==jr['batch_index_order_sha256'] and label_order.hexdigest()==jr['class_order_sha256']
    torch.save(dict(state={k:v.detach().cpu() for k,v in m.state_dict().items()},config=config,projection=torch.as_tensor(projection)),o/'model.pt');del x,f,opt;gc.collect()
    tree=xgb.Booster();tree.load_model(source/'whole/tree.ubj');tree.set_param({'device':'cuda','nthread':2});cal=load('calibration');val=load('selection');cz=logits(m,projection,tree,cal);vz=logits(m,projection,tree,val)
    prior=np.bincount(cal['y'],minlength=53).astype('f8');prior/=prior.sum();init=calibration(cz,cal['y'],prior,q);bb,_=fit(cz,cal['y'],init['bias']);options=[]
    for strength in [0,.5,1]:
        b=np.array(init['bias'])+strength*(bb-np.array(init['bias']));options.append(dict(strength=strength,bias=b.tolist(),selection_f1=metric(val['y'],(vz+b).argmax(1))['macro_f1']))
    chosen=max(options,key=lambda r:(r['selection_f1'],-r['strength']));dump(o/'frozen.json',dict(selected=chosen,candidates=options,test_opened=False,fresh_opened=False));test=load('test');z=logits(m,projection,tree,test);pred=(z+np.array(chosen['bias'])).argmax(1);np.save(o/'predictions.npy',pred.astype('i2'));result=dict(evaluation=metric(test['y'],pred),joint_f1=jr['evaluation']['macro_f1'],initial_state_sha256=initial,batch_index_order_sha256=order.hexdigest(),class_order_sha256=label_order.hexdigest(),parameters=parameters,elapsed=time.monotonic()-started)
    dump(o/'result.json',result);print('CAPACITY_COMPLETE',seed,result['evaluation']['macro_f1'],flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--seed',type=int,required=True);train(a.parse_args().seed)

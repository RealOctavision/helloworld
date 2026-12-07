"""Cal-only class-specific evidence weights; selection chooses common shrinkage."""
import argparse,subprocess,sys
from hybrid_core import *
from fit_bias import scalar_f1

def main():
 p=argparse.ArgumentParser();p.add_argument('--arm',required=True);a=p.parse_args();setup(2)
 parent=HERE/'runs'/f'blend_fresh_mlp_100000_{a.arm}_s815_stats25';ck=torch.load(parent/'best.pt',map_location='cpu',weights_only=True);cfg=json.loads((parent/'protocol.json').read_text());base=f'fresh_mlp_100000_{a.arm}_s815'
 d=load_arrays();z={};y={};indices={}
 for split in ['calibration','selection']:
  indices[split]=np.load(DATA/f'{split}_indices.npy');y[split]=np.array(d['y'][indices[split]])
  cnn=np.load(HERE/f'full_{split}'/base/'logits.npy');stats=np.load(HERE/'stats_full'/a.arm/f'{split}.npy')
  z[split]=(cnn-cnn.mean(1,keepdims=True),stats-stats.mean(1,keepdims=True))
 bias=np.array(json.loads((HERE/'full_selection'/parent.name/'selected_bias.json').read_text())['bias'])
 cnn,stats=z['calibration'];weights=np.full(C,.25,'f4');scores=.75*cnn+.25*stats+bias;trace=[];idx=np.arange(len(cnn));yy=y['calibration']
 for _ in range(2):
  for c in np.argsort(-np.bincount(yy,minlength=C)):
   col=scores[:,c].copy();scores[:,c]=-np.inf;other=scores.argmax(1);value=scores[idx,other];scores[:,c]=col;choices=[]
   for w in [0.,.125,.25,.375,.5]:
    new=(1-w)*cnn[:,c]+w*stats[:,c]+bias[c];pred=np.where((new>value)|((new==value)&(c<other)),c,other)
    choices.append((float(scalar_f1(yy,pred)),w))
   _,best=max(choices,key=lambda v:(v[0],-abs(v[1]-.25)));weights[c]=best;scores[:,c]=(1-best)*cnn[:,c]+best*stats[:,c]+bias[c]
  trace.append(dict(weights=weights.tolist(),calibration_macro_f1=float(scalar_f1(yy,scores.argmax(1)))))
 dump(HERE/'gates'/f'{a.arm}.json',dict(trace=trace,fit_split='calibration only',center_logits=True,grid=[0,.125,.25,.375,.5],test_accessed=False))
 prior=np.array(json.loads((HERE/'large/manifest.json').read_text())['train_support'],dtype='f8');prior/=prior.sum()
 for shrink in [.25,.5,1.]:
  ww=(.25+shrink*(weights-.25)).astype('f4');name=f'gate_{a.arm}_shrink{int(shrink*100)}';out=HERE/'runs'/name;out.mkdir(parents=True,exist_ok=True);assert not (out/'protocol.json').exists()
  conf={**ck['config'],'stats_weight':ww.tolist(),'class_specific_expert_gates':True};m=StatsBlend(conf['cnn_config'],conf['stats_config'],conf['stats_weight'])
  state={k:v for k,v in ck['state'].items() if k!='stats_weight'};missing,unexpected=m.load_state_dict(state,strict=False);assert missing==['stats_weight'] and not unexpected
  torch.save(dict(config=conf,state=m.state_dict(),step=ck['step']),out/'best.pt');zz={}
  for split in ['calibration','selection']:
   aa,bb=z[split];zz[split]=(1-ww)*aa+ww*bb;dd=HERE/f'full_{split}'/name;dd.mkdir(parents=True,exist_ok=True);np.save(dd/'logits.npy',zz[split]);dump(dd/'cache.json',dict(checkpoint_sha256=sha(out/'best.pt'),indices_sha256=sha(DATA/f'{split}_indices.npy'),rows=len(zz[split]),device='centered CUDA expert logits'))
  ii=indices['calibration'][:1024];m.cuda().eval();ss=np.load(DATA/'flowstats37.npy',mmap_mode='r')
  with torch.inference_mode():actual=m(torch.as_tensor(np.array(d['X'][ii],dtype='f4'),device='cuda'),torch.as_tensor(np.array(ss[ii],dtype='f4'),device='cuda')).cpu().numpy()
  assert np.allclose(actual,zz['calibration'][:1024],atol=2e-4,rtol=2e-5);del m
  corr=calibration(zz['calibration'],y['calibration'],prior,np.full(C,1/C));met=metric(y['selection'],(zz['selection']+np.array(corr['bias'])).argmax(1))
  dump(out/'protocol.json',{**cfg,**conf,'name':name,'gate_shrink':shrink,'gate_fit':'calibration only,2coordinate sweeps,53 weights; common shrinkage selected on selection','test_accessed':False})
  dump(out/'best_metrics.json',dict(calibration=corr,corrected=met));dump(out/'complete.json',dict(completed=True,test_accessed=False))
  subprocess.run([sys.executable,'-u',str(HERE/'flow_calibrate_full.py'),str(out),'--device','cuda','--threads','2'],check=True)
  subprocess.run([sys.executable,'-u',str(HERE/'fit_length_bias.py'),str(out)],check=True)
 print('GATES_DONE',a.arm,flush=True)
if __name__=='__main__':main()

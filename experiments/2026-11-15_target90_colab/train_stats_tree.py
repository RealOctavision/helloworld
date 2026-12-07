"""Independent full-flow tree, complementary evidence rather than train-error fitting."""
import argparse,sys,subprocess,gc
from residual_tree import *

def features(s,arm):return np.ascontiguousarray(flow_features(torch.as_tensor(np.array(s,dtype='f4')),arm,'full').numpy())

def main():
 p=argparse.ArgumentParser();p.add_argument('--arm',required=True);a=p.parse_args();setup(2);sr=HERE/'stats_tree_runs'/a.arm;sr.mkdir(parents=True,exist_ok=True)
 assert not (sr/'protocol.json').exists();start=time.monotonic();ix=np.load(HERE/'large/train_cap30000.npy')
 st=np.load(HERE/'large/flowstats37.npy',mmap_mode='r');y=np.array(np.load(HERE/'large/y.npy',mmap_mode='r')[ix],dtype='i8')
 support=np.bincount(y,minlength=C);w=(len(y)/(C*support))[y].astype('f4')
 tr=xgb.QuantileDMatrix(features(st[ix],a.arm),label=y,weight=w,max_bin=128,nthread=2)
 d=load_arrays();ss=np.load(DATA/'flowstats37.npy',mmap_mode='r');probe={};ys={}
 for split in ['calibration','selection']:
  idx=np.load(DATA/f'{split}_probe.npy');probe[split]=xgb.DMatrix(features(ss[idx],a.arm),nthread=2);ys[split]=np.array(d['y'][idx])
 params=dict(objective='multi:softprob',num_class=C,device='cuda',tree_method='hist',max_depth=7,max_bin=128,eta=.05,subsample=.8,colsample_bytree=.8,min_child_weight=10,reg_lambda=5,seed=4815,nthread=2)
 dump(sr/'protocol.json',dict(arm=a.arm,train_rows=len(ix),cap=30000,rounds=400,params=params,train_indices_sha256=sha(HERE/'large/train_cap30000.npy'),test_accessed=False))
 model=xgb.Booster(params,[tr]);prior=np.array(json.loads((HERE/'large/manifest.json').read_text())['train_support'],dtype='f8');prior/=prior.sum();best=-1;history=[]
 for i in range(400):
  model.update(tr,i)
  if (i+1)%20==0:print('STATSTREE_TRAIN',a.arm,i+1,round(time.monotonic()-start,1),flush=True)
  if (i+1)%100==0:
   cal=model.predict(probe['calibration'],output_margin=True);val=model.predict(probe['selection'],output_margin=True);cor=calibration(cal,ys['calibration'],prior,np.full(C,1/C));met=metric(ys['selection'],(val+np.array(cor['bias'])).argmax(1))
   history.append(dict(round=i+1,macro_f1=met['macro_f1']));print('STATSTREE_VALID',a.arm,i+1,100*met['macro_f1'],flush=True)
   if met['macro_f1']>best:
    best=met['macro_f1'];torch.save(dict(tree_bytes=torch.from_numpy(np.frombuffer(model.save_raw(raw_format='ubj'),dtype='u1').copy()),config=dict(arm=a.arm,params=params),step=i+1),sr/'best.pt')
 del tr,model,probe;gc.collect();ck=torch.load(sr/'best.pt',map_location='cpu',weights_only=True);model=xgb.Booster();model.load_model(bytearray(ck['tree_bytes'].numpy().tobytes()));model.set_param({'device':'cuda','nthread':2})
 arrays={};labels={};indices={}
 for split in ['calibration','selection']:
  idx=np.load(DATA/f'{split}_indices.npy');indices[split]=idx;labels[split]=np.array(d['y'][idx]);z=np.lib.format.open_memmap(sr/f'{split}.npy',mode='w+',dtype='f4',shape=(len(idx),C))
  for lo in range(0,len(idx),32768):z[lo:lo+32768]=model.predict(xgb.DMatrix(features(ss[idx[lo:lo+32768]],a.arm),nthread=2),output_margin=True)
  z.flush();arrays[split]=z
 dump(sr/'complete.json',dict(best_probe_macro_f1=best,history=history,elapsed_seconds=time.monotonic()-start,test_accessed=False))
 for basename in [f'continue_mlp_30000_{a.arm}_s1815',f'fresh_mlp_100000_{a.arm}_s815']:
  base=HERE/'runs'/basename;bc=torch.load(base/'best.pt',weights_only=True,map_location='cpu');cfg=json.loads((base/'protocol.json').read_text())
  for weight in [.25,.5]:
   name=f'blend_{basename}_statstree{int(100*weight)}';out=HERE/'runs'/name;out.mkdir(parents=True,exist_ok=True)
   conf={**bc['config'],'architecture':'stats_tree_blend','cnn_config':bc['config'],'stats_mode':'full','stats_weight':weight,'scope':'whole_flow','tree_params':params,'selected_tree_rounds':ck['step']}
   torch.save(dict(config=conf,state=bc['state'],tree_bytes=ck['tree_bytes'],step=bc['step']),out/'best.pt')
   zz={}
   for split in ['calibration','selection']:
    bcache=HERE/f'full_{split}'/basename;assert json.loads((bcache/'cache.json').read_text())['checkpoint_sha256']==sha(base/'best.pt')
    zz[split]=(1-weight)*np.load(bcache/'logits.npy')+weight*arrays[split]
    dest=HERE/f'full_{split}'/name;dest.mkdir(parents=True,exist_ok=True);np.save(dest/'logits.npy',zz[split]);dump(dest/'cache.json',dict(checkpoint_sha256=sha(out/'best.pt'),indices_sha256=sha(DATA/f'{split}_indices.npy'),rows=len(zz[split]),device='cached CUDA composition'))
   m=TreeResidual(torch.load(out/'best.pt',weights_only=True,map_location='cpu'),'cuda').eval();ii=indices['calibration'][:1024]
   actual=m(torch.as_tensor(np.array(d['X'][ii],dtype='f4'),device='cuda'),torch.as_tensor(np.array(ss[ii],dtype='f4'),device='cuda')).numpy()
   assert np.allclose(actual,zz['calibration'][:1024],atol=2e-4,rtol=2e-5)
   del m
   corr=calibration(zz['calibration'],labels['calibration'],prior,np.full(C,1/C));met=metric(labels['selection'],(zz['selection']+np.array(corr['bias'])).argmax(1))
   dump(out/'protocol.json',{**cfg,**conf,'name':name,'stats_training_rounds':400,'stats_train_cap':30000,'stats_training_rows':len(ix),'stats_checkpoint_sha256':sha(sr/'best.pt'),
       'budget_note':'independent400round whole-flow tree on nested30k rows plus existing CNN; additional optimization, same union of labeled train rows as CNN','test_accessed':False})
   dump(out/'best_metrics.json',dict(calibration=corr,corrected=met));dump(out/'complete.json',dict(completed=True,test_accessed=False))
   subprocess.run([sys.executable,'-u',str(HERE/'flow_calibrate_full.py'),str(out),'--device','cuda','--threads','2'],check=True)
   subprocess.run([sys.executable,'-u',str(HERE/'fit_length_bias.py'),str(out)],check=True)
 print('STATSTREE_DONE',a.arm,flush=True)
if __name__=='__main__':main()

"""Matched first30/whole-flow residual learners, same rows and tree budget."""
import argparse,subprocess,sys,gc
from residual_tree import *

def main():
    p=argparse.ArgumentParser();p.add_argument('--arm',required=True);p.add_argument('--scope',required=True,choices=['first30','whole_flow']);a=p.parse_args();setup(2)
    name=f'tree_residual_{a.scope}_30000_{a.arm}_s3815';out=HERE/'runs'/name
    out.mkdir(parents=True,exist_ok=True);assert not (out/'protocol.json').exists();start=time.monotonic()
    base=HERE/'runs'/f'continue_mlp_30000_{a.arm}_s1815';bc=torch.load(base/'best.pt',map_location='cpu',weights_only=True)
    cfg=json.loads((base/'protocol.json').read_text());ix=np.load(HERE/'large/train_cap30000.npy')
    td={k:np.load(HERE/'large'/f'{k}.npy',mmap_mode='r') for k in ['X','y','flowstats37']}
    cache=HERE/'tree_cache'/a.arm;cache.mkdir(parents=True,exist_ok=True)
    if not (cache/'train_logits.npy').exists():
        m=build_neural(bc['config']).cuda();m.load_state_dict(bc['state']);m.eval()
        z=infer(m,td['X'],ix,'cuda');np.save(cache/'train_logits.npy',z)
        dump(cache/'train_cache.json',dict(checkpoint_sha256=sha(base/'best.pt'),indices_sha256=sha(HERE/'large/train_cap30000.npy')))
        del m;torch.cuda.empty_cache()
    cm=json.loads((cache/'train_cache.json').read_text());assert cm['checkpoint_sha256']==sha(base/'best.pt') and cm['indices_sha256']==sha(HERE/'large/train_cap30000.npy')
    z=np.load(cache/'train_logits.npy');y=np.array(td['y'][ix],dtype='i8')
    f=tree_features(td['X'][ix],td['flowstats37'][ix],z,a.arm,a.scope)
    support=np.bincount(y,minlength=C);weights=(len(y)/(C*support))[y].astype('f4')
    tr=xgb.QuantileDMatrix(f,label=y,weight=weights,base_margin=z,max_bin=128,nthread=2);del f,z;gc.collect()
    d=load_arrays();st=np.load(DATA/'flowstats37.npy',mmap_mode='r');datasets={};ys={};probes={}
    for split in ['calibration','selection']:
        idx=np.load(DATA/f'{split}_probe.npy');fullidx=np.load(DATA/f'{split}_indices.npy');pos=np.searchsorted(fullidx,idx);assert np.array_equal(fullidx[pos],idx)
        zz=np.load(HERE/f'full_{split}'/base.name/'logits.npy',mmap_mode='r')[pos]
        ff=tree_features(d['X'][idx],st[idx],zz,a.arm,a.scope)
        datasets[split]=xgb.DMatrix(ff,base_margin=zz,nthread=2);ys[split]=np.array(d['y'][idx]);probes[split]=idx
    params=dict(objective='multi:softprob',num_class=C,device='cuda',tree_method='hist',max_depth=5,max_bin=128,
        eta=.05,subsample=.8,colsample_bytree=.8,min_child_weight=20,reg_lambda=10,seed=3815,nthread=2)
    rounds=300;config={**bc['config'],'architecture':'tree_residual','cnn_config':bc['config'],'scope':a.scope,'arm':a.arm,
        'stats_mode':'full' if a.scope=='whole_flow' else 'zero','tree_params':params,'tree_rounds':rounds}
    dump(out/'protocol.json',{**cfg,**config,'name':name,'tree_training_rounds':rounds,'tree_training_rows':len(y),
        'tree_train_indices_sha256':sha(HERE/'large/train_cap30000.npy'),'base_checkpoint_sha256':sha(base/'best.pt'),
        'budget_note':'same CNN checkpoint and additional300 boosting rounds for first30/full-flow input control; more optimization than CNN alone',
        'test_accessed':False})
    model=xgb.Booster(params,[tr]);best=-1;history=[];prior=np.array(json.loads((HERE/'large/manifest.json').read_text())['train_support'],dtype='f8');prior/=prior.sum()
    for i in range(rounds):
        model.update(tr,i)
        if (i+1)%10==0:print('TREE_TRAIN',name,i+1,round(time.monotonic()-start,1),flush=True)
        if (i+1)%100==0:
            cal=model.predict(datasets['calibration'],output_margin=True);val=model.predict(datasets['selection'],output_margin=True)
            corr=calibration(cal,ys['calibration'],prior,np.full(C,1/C));met=metric(ys['selection'],(val+np.array(corr['bias'])).argmax(1))
            history.append(dict(round=i+1,macro_f1=met['macro_f1']));print('TREE_VALID',name,i+1,100*met['macro_f1'],flush=True)
            if met['macro_f1']>best:
                best=met['macro_f1'];torch.save(dict(config={**config,'selected_tree_rounds':i+1},state=bc['state'],tree_bytes=torch.from_numpy(np.frombuffer(model.save_raw(raw_format='ubj'),dtype='u1').copy()),step=bc['step']),out/'best.pt')
                dump(out/'best_metrics.json',dict(calibration=corr,corrected=met))
    del model,tr,datasets;gc.collect();torch.cuda.empty_cache()
    dump(out/'complete.json',dict(completed=True,history=history,best_selection_macro_f1=best,elapsed_seconds=time.monotonic()-start,test_accessed=False))
    ck=torch.load(out/'best.pt',map_location='cpu',weights_only=True);m=TreeResidual(ck,'cuda').eval()
    for split in ['calibration','selection']:
        idx=np.load(DATA/f'{split}_indices.npy');dd=HERE/f'full_{split}'/name;dd.mkdir(parents=True,exist_ok=True)
        zz=np.lib.format.open_memmap(dd/'logits.npy',mode='w+',dtype='f4',shape=(len(idx),C))
        for lo in range(0,len(idx),8192):
            ii=idx[lo:lo+8192]
            zz[lo:lo+len(ii)]=m(torch.as_tensor(np.array(d['X'][ii],dtype='f4'),device='cuda'),torch.as_tensor(np.array(st[ii],dtype='f4'),device='cuda')).numpy()
        zz.flush();dump(dd/'cache.json',dict(checkpoint_sha256=sha(out/'best.pt'),indices_sha256=sha(DATA/f'{split}_indices.npy'),rows=len(idx),device='cuda'))
    del m
    subprocess.run([sys.executable,'-u',str(HERE/'flow_calibrate_full.py'),str(out),'--device','cuda','--threads','2'],check=True)
    subprocess.run([sys.executable,'-u',str(HERE/'fit_length_bias.py'),str(out)],check=True)
    print('TREE_DONE',name,flush=True)
if __name__=='__main__':main()

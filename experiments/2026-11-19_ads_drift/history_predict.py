"""Classify raw flows with an extracted teacher or student and earlier predictions."""
from pathlib import Path
import argparse,json,sys
import numpy as np
from history_runtime import classify,correction
ROOT=Path(__file__).resolve().parent
def candidate_scores(data,key,weights,config):
    import torch
    x=np.asarray(data['X']);s=np.asarray(data['s']);n=len(x)
    if x.shape!=(n,3,30) or s.shape!=(n,37) or not np.isfinite(x).all() or not np.isfinite(s).all() or (s<0).any() or not np.isin(x[:,1],[-1,0,1]).all() or (x[:,0]<0).any() or (x[:,0]>65000).any() or (x[:,2]<0).any() or (x[:,2]>1500).any() or not np.equal(x[:,2],np.floor(x[:,2])).all():raise ValueError('Invalid packet or flow-statistic input')
    if key=='teacher':
        sys.path.insert(0,str(weights/'experiments/2026-11-19_ads_drift'))
        from classifier import FlowClassifier,shape_features,target_scores,setup
        setup(2);m=FlowClassifier(config['network']);seen=[]
        for field,width in [('extra',6),('header',9),('events',30),('tls_type',42)]:
            if data[field].shape!=(n,width) or not np.isfinite(data[field]).all():raise ValueError('Invalid field '+field)
        def capture(module,args,out):
            p=args[2];seen.append((args[0].detach().cpu().numpy(),(p+m.fusion[1]['choice']['mix']*(out[0]-p)).detach().cpu().numpy()))
        handle=m.fusion[2].register_forward_hook(capture)
    else:
        import importlib.util
        sys.path.insert(0,str(weights));spec=importlib.util.spec_from_file_location('installed_flow_student',weights/'predict.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        mod.configure_cpu();m=mod.AppClassifier(weights/(key+'.quicmodel'))
    ids=[];scores=[]
    with torch.inference_mode():
        for lo in range(0,n,512):
            sl=slice(lo,lo+512);xx=np.array(x[sl],dtype='f4');ss=np.array(s[sl],dtype='f4')
            if key=='teacher':
                e=data['extra'][sl].astype('f4');team,pub,n0=m.original.components(xx,ss,e);_,b=target_scores(team,pub,n0,shape_features(xx,ss,e),m.original)
                seen.clear();p=m.batch(xx,ss,e,data['header'][sl],data['events'][sl],data['tls_type'][sl],(team,pub,b))
            else:b=m.net(torch.from_numpy(xx),torch.from_numpy(ss)).numpy()
            a=np.argsort(-b,axis=1,kind='stable')[:,:4];z=np.take_along_axis(b,a,1);z-=z[:,:1].copy()
            if key=='teacher':
                rows=np.flatnonzero(z[:,1]>-8)
                if len(rows):
                    if not np.array_equal(a[rows],np.concatenate([i for i,_ in seen])):raise ValueError('Incompatible teacher classes or weights')
                    z[rows]=np.concatenate([q for _,q in seen])
                if not np.array_equal(p,a[np.arange(len(a)),z.argmax(1)]):raise ValueError('Teacher score mismatch')
            ids.append(a.astype('u1'));scores.append(z)
    if key=='teacher':handle.remove()
    return (np.concatenate(ids),np.concatenate(scores)) if n else (np.empty((0,4),'u1'),np.empty((0,4),'f4'))
def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['record','predict']);parser.add_argument('input',type=Path);parser.add_argument('output',type=Path);parser.add_argument('--weights',required=True,type=Path)
    parser.add_argument('--model',choices=['teacher','student','compact'],default='teacher');parser.add_argument('--history',type=Path);parser.add_argument('--history-state',type=Path);parser.add_argument('--mode',choices=['recommended','learned','unrestricted','protected','head','bounded'],default='recommended');args=parser.parse_args()
    cfg=json.loads((ROOT/(args.model+'.json')).read_text())
    with np.load(args.input,allow_pickle=False) as z:d=dict(z)
    top,s=candidate_scores(d,args.model,args.weights.resolve(),cfg);n=len(top);raw=top[np.arange(n),s.argmax(1)];now={**d,'top':top,'scores':s}
    if args.action=='record':
        if any(np.shape(d[k])!=(n,) for k in ('end','group','host')):raise ValueError('Missing or mismatched history metadata')
        np.savez(args.output,end=d['end'],group=d['group'],host=d['host'],pred=raw,model=np.array(args.model))
    else:
        if bool(args.history)==bool(args.history_state):parser.error('Provide precisely one of --history and --history-state')
        if args.history_state and args.mode!='bounded':parser.error('Use --mode bounded with --history-state')
        h={}
        if args.history:
            with np.load(args.history,allow_pickle=False) as z:h=dict(z)
        if 'model' in h and str(h['model'])!=args.model:raise ValueError('History was recorded by a different model')
        if args.history and 'pred' not in h:h['pred']=h['pred_'+args.model]
        mode=('learned' if args.model=='teacher' else 'head') if args.mode=='recommended' else args.mode
        if mode in ('head','bounded'):
            if args.model=='teacher':raise ValueError('A compact head requires student or compact weights')
            from history_tiny_runtime import adjusted,packet_inputs
            if mode=='bounded':
                if args.model!='compact' or 'bounded' not in cfg:raise ValueError('Fixed counter mode requires the compact model')
                v=cfg['bounded']
                if args.history_state:
                    from daily_history import load
                    delta=load(args.history_state,cfg).offsets(now,cfg['prior'],cfg['alpha'])
                else:
                    from bounded_history import replay
                    delta=replay(h,now,cfg['prior'],v['width'],v['half_life'],cfg['alpha'],v['precision'])[0] if len(h['end']) and len(top) else np.zeros_like(s)
                z=s+v['weight']*delta
            else:z=correction(h,now,cfg)
            g=packet_inputs(d['X'],d['s']).astype('f2').astype('f4')
            with np.load(ROOT/(args.model+'_head.npz'),allow_pickle=False) as st:state={k:st[k].astype('f4') for k in st}
            p=[]
            for lo in range(0,len(top),8192):
                sl=slice(lo,lo+8192);q=adjusted(top[sl],s[sl],z[sl],g[sl],state);p.append(top[sl][np.arange(len(q)),q.argmax(1)])
            answer=np.concatenate(p) if p else np.empty(0,'u1')
        else:answer=classify(h,now,cfg,mode)
        np.save(args.output,answer)
if __name__=='__main__':main()

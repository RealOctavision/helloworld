from core import *
from evaluate import build_neural,corrected_predictions
setup(2);d=load_arrays();stats=np.load(DATA/'flowstats37.npy',mmap_mode='r');report=[]
for prefix in ['continue_mlp_30000','fresh_mlp_100000']:
 for arm in ['no_ipt','with_ipt']:
  name=f'{prefix}_{arm}_s'+('1815' if prefix.startswith('continue') else '815');run=HERE/'runs'/name
  ck=torch.load(run/'best.pt',weights_only=True,map_location='cpu');m=build_neural(ck['config']).cuda();m.load_state_dict(ck['state']);m.eval()
  for split in ['calibration','selection']:
   out=HERE/f'full_{split}'/name;ix=np.load(DATA/f'{split}_indices.npy');z=infer(m,d['X'],ix,'cuda');np.save(out/'logits.npy',z)
   dump(out/'cache.json',dict(checkpoint_sha256=sha(run/'best.pt'),indices_sha256=sha(DATA/f'{split}_indices.npy'),rows=len(ix),device='cuda',restored_incarnation=2))
   if split=='selection':
    pred=corrected_predictions(z,json.loads((out/'length_bias.json').read_text()),d['X'],ix);old=np.load(out/'length_results/predictions.npy');score=metric(d['y'][ix],pred)['macro_f1'];expected=json.loads((out/'length_selection.json').read_text())['selected']['macro_f1']
    v=dict(model=name,prediction_agreement=float((pred==old).mean()),macro_f1_delta=score-expected);assert v['prediction_agreement']>=.9999 and abs(v['macro_f1_delta'])<.0001,v;report.append(v);print('CACHE_RESTORED',v,flush=True)
  del m;torch.cuda.empty_cache()
dump(HERE/'cache_recovery_parity.json',report)

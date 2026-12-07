from core import *
from evaluate import build_neural,corrected_predictions
from stats_model import StatsMLP,infer_stats
setup(2);d=load_arrays();stats=np.load(DATA/'flowstats37.npy',mmap_mode='r');report=[]
for arm in ['no_ipt','with_ipt']:
    name=f'fresh_mlp_100000_{arm}_s815';run=HERE/'runs'/name
    ck=torch.load(run/'best.pt',weights_only=True,map_location='cpu');m=build_neural(ck['config']).cuda();m.load_state_dict(ck['state']);m.eval()
    sc=torch.load(HERE/'stats_runs'/arm/'best.pt',weights_only=True,map_location='cpu');sm=StatsMLP(**sc['config']).cuda();sm.load_state_dict(sc['state']);sm.eval()
    for split in ['calibration','selection']:
        out=HERE/f'full_{split}'/name;out.mkdir(parents=True,exist_ok=True);ix=np.load(DATA/f'{split}_indices.npy');z=infer(m,d['X'],ix,'cuda');np.save(out/'logits.npy',z)
        dump(out/'cache.json',dict(checkpoint_sha256=sha(run/'best.pt'),indices_sha256=sha(DATA/f'{split}_indices.npy'),rows=len(ix),device='cuda',restored_incarnation=3))
        if split=='selection':
            pred=corrected_predictions(z,json.loads((out/'length_bias.json').read_text()),d['X'],ix);old=np.load(out/'length_results/predictions.npy');assert np.array_equal(pred,old)
            report.append(dict(model=name,prediction_agreement=1.0,rows=len(old)));print('CACHE_RESTORED',report[-1],flush=True)
        sf=HERE/'stats_full'/arm;sf.mkdir(parents=True,exist_ok=True);np.save(sf/f'{split}.npy',infer_stats(sm,stats,ix))
    del m,sm;torch.cuda.empty_cache()
dump(HERE/'cache_recovery3_parity.json',report)

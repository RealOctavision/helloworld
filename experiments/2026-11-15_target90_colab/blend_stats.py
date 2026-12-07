"""Create independently trained CNN/statistics candidates using validation only."""
import argparse,subprocess,sys,shutil
from core import *
from stats_model import StatsMLP,infer_stats
from hybrid_core import StatsBlend

def main():
    p=argparse.ArgumentParser();p.add_argument('base');p.add_argument('--weights',type=float,nargs='+',default=[.1,.25,.5]);a=p.parse_args();setup(2)
    base=Path(a.base);cfg=json.loads((base/'protocol.json').read_text());arm=cfg['arm']
    sr=HERE/'stats_runs'/arm;assert (sr/'complete.json').exists()
    sc=torch.load(sr/'best.pt',map_location='cpu',weights_only=True);sm=StatsMLP(**sc['config']).cuda();sm.load_state_dict(sc['state']);sm.eval()
    bc=torch.load(base/'best.pt',map_location='cpu',weights_only=True)
    d=load_arrays();stats=np.load(DATA/'flowstats37.npy',mmap_mode='r');prior=np.array(json.loads((HERE/'large/manifest.json').read_text())['train_support'],dtype='f8');prior/=prior.sum()
    sf=HERE/'stats_full'/arm;sf.mkdir(parents=True,exist_ok=True);arrays={};labels={};indices={}
    for split in ['calibration','selection']:
        ix=np.load(DATA/f'{split}_indices.npy');indices[split]=ix;labels[split]=np.array(d['y'][ix])
        if not (sf/f'{split}.npy').exists():
            z=infer_stats(sm,stats,ix);np.save(sf/f'{split}.npy',z)
            dump(sf/f'{split}_cache.json',dict(checkpoint_sha256=sha(sr/'best.pt'),indices_sha256=sha(DATA/f'{split}_indices.npy')))
        cache=json.loads((sf/f'{split}_cache.json').read_text());assert cache['checkpoint_sha256']==sha(sr/'best.pt')
        arrays[split]=(np.load(HERE/f'full_{split}'/base.name/'logits.npy'),np.load(sf/f'{split}.npy'))
        cm=json.loads((HERE/f'full_{split}'/base.name/'cache.json').read_text());assert cm['checkpoint_sha256']==sha(base/'best.pt')
    for weight in a.weights:
        name=f'blend_{base.name}_stats{int(100*weight):02d}';out=HERE/'runs'/name
        if (HERE/'full_selection'/name/'length_selection.json').exists():continue
        out.mkdir(parents=True,exist_ok=True);assert not (out/'protocol.json').exists()
        conf={**bc['config'],'architecture':'stats_blend','stats_mode':'full','cnn_config':bc['config'],'stats_config':sc['config'],'stats_weight':weight}
        m=StatsBlend(bc['config'],sc['config'],weight);m.cnn.load_state_dict(bc['state']);m.stats.load_state_dict(sc['state']);m.eval()
        torch.save(dict(config=conf,state=m.state_dict(),step=bc['step']),out/'best.pt')
        cal=(1-weight)*arrays['calibration'][0]+weight*arrays['calibration'][1]
        val=(1-weight)*arrays['selection'][0]+weight*arrays['selection'][1]
        correction=calibration(cal,labels['calibration'],prior,np.full(C,1/C));score=metric(labels['selection'],(val+np.array(correction['bias'])).argmax(1))
        # Verify cached algebra matches the exported executable on actual held-out inputs.
        # Match CNN cache batch1024: different GPU batch shapes can pick
        # different float32 convolution kernels (128 differed by0.0018).
        ci=indices['calibration'][:1024];m.cuda()
        with torch.inference_mode():
            actual=m(torch.as_tensor(np.array(d['X'][ci],dtype='f4'),device='cuda'),torch.as_tensor(np.array(stats[ci]),device='cuda')).cpu().numpy()
        assert np.allclose(actual,cal[:1024],atol=2e-4,rtol=2e-5),float(np.max(np.abs(actual-cal[:1024])))
        parameters=sum(v.numel() for v in m.parameters());del m
        protocol={**cfg,**conf,'name':name,'train_rows':cfg['train_rows'],'parameters':parameters,
            'base_checkpoint_sha256':sha(base/'best.pt'),'stats_checkpoint_sha256':sha(sr/'best.pt'),'stats_training_updates':20000,'stats_batch':256,'stats_train_cap':30000,
            'observation':'first30 CNN plus independently trained whole-flow statistics MLP',
            'budget_note':'statistics uses nested30k source cohort; CNN uses cap recorded in protocol; extra20k statistics updates, not equal total optimization budget to CNN alone','test_accessed':False}
        dump(out/'protocol.json',protocol);dump(out/'best_metrics.json',dict(calibration=correction,corrected=score))
        dump(out/'complete.json',dict(completed=True,best_selection_macro_f1=score['macro_f1'],test_accessed=False))
        for split,z in [('calibration',cal),('selection',val)]:
            dd=HERE/f'full_{split}'/name;dd.mkdir(parents=True,exist_ok=True);np.save(dd/'logits.npy',z)
            dump(dd/'cache.json',dict(checkpoint_sha256=sha(out/'best.pt'),indices_sha256=sha(DATA/f'{split}_indices.npy'),rows=len(z),device='algebraic blend of verified CUDA logits'))
        subprocess.run([sys.executable,'-u',str(HERE/'flow_calibrate_full.py'),str(out),'--device','cuda','--threads','2'],check=True)
        subprocess.run([sys.executable,'-u',str(HERE/'fit_length_bias.py'),str(out)],check=True)

if __name__=='__main__':main()

"""Fixed-model synthetic IPT stress. No fitting or checkpoint selection here."""
import argparse,csv
from evaluate import *

CONDITIONS=['clean','scale0.25','scale0.5','scale2','scale4','flow_lognormal0.5','packet_lognormal0.5','packet_lognormal1']
MEASUREMENT_CONDITIONS=['clean','scale0.25_roundms','scale4_roundms','additive_ms0.5','additive_ms2','additive_ms10']

def ignores_ipt(model):
    if isinstance(model,LogitEnsemble):return all(ignores_ipt(m) for m in model.models)
    return isinstance(model,(Classifier,PacketGraph,PacketMLP,PacketTransformer)) and model.arm=='no_ipt'

def perturb(x,condition,rng):
    x=np.array(x,dtype='f4',copy=True)
    round_ms=condition.endswith('_roundms') or condition.startswith('additive_ms')
    condition=condition.removesuffix('_roundms')
    if condition.startswith('scale'):x[:,0]*=float(condition[5:])
    elif condition.startswith('flow_lognormal'):
        sigma=float(condition.removeprefix('flow_lognormal'))
        x[:,0]*=np.exp(rng.normal(-.5*sigma*sigma,sigma,(len(x),1)))
    elif condition.startswith('packet_lognormal'):
        sigma=float(condition.removeprefix('packet_lognormal'))
        x[:,0]*=np.exp(rng.normal(-.5*sigma*sigma,sigma,(len(x),30)))
    elif condition.startswith('additive_ms'):
        sigma=float(condition.removeprefix('additive_ms'))
        # Measurement/path timing perturbation can move an observed zero interval.
        # First IPT is a convention, not a measured inter-packet interval.
        x[:,0,1:]+=rng.normal(0,sigma,(len(x),29))
    elif condition!='clean':raise ValueError(condition)
    x[:,0]=np.clip(x[:,0],0,65000)*(x[:,1]!=0)
    if round_ms:x[:,0]=np.rint(x[:,0])
    return x

def main():
    p=argparse.ArgumentParser();p.add_argument('run');p.add_argument('--bias-file',required=True)
    p.add_argument('--split',default='selection_probe',choices=['selection_probe','test'])
    p.add_argument('--device',default='cpu');p.add_argument('--threads',type=int,default=2)
    p.add_argument('--suite',default='base',choices=['base','measurement'])
    p.add_argument('--conditions',nargs='+')
    p.add_argument('--verify-invariant-no-ipt',action='store_true')
    p.add_argument('--freeze');a=p.parse_args();setup(a.threads);run=Path(a.run)
    assert (run/'complete.json').exists();bias_file=Path(a.bias_file)
    if a.split=='test':
        assert a.freeze
        frozen=json.loads(Path(a.freeze).read_text());rec=next(r for r in frozen['candidates'] if r['run']==run.name)
        assert rec['checkpoint_sha256']==sha(checkpoint(run)) and rec['bias_sha256']==sha(bias_file)
        assert rec['data_manifest_sha256']==sha(DATA/'manifest.json')
    ixfile=DATA/('selection_probe.npy' if a.split=='selection_probe' else 'test_indices.npy')
    ix=np.load(ixfile);d=load_arrays();y=np.array(d['y'][ix]);month=np.array(d['month'][ix])
    classes=json.loads((DATA/'manifest.json').read_text())['classes'];bias=json.loads(bias_file.read_text())
    model,cfg,kind=load_model(run,a.device);assert kind=='neural';model.eval()
    suffix='' if a.suite=='base' else '_measurement'
    out=HERE/f'stress_{a.split}{suffix}'/run.name;out.mkdir(parents=True,exist_ok=True)
    assert not (out/'summary.json').exists(),'Preserve completed stress run'
    results=[];started=time.monotonic()
    clean_reused_from=None
    catalogue=CONDITIONS if a.suite=='base' else MEASUREMENT_CONDITIONS
    conditions=catalogue
    if a.conditions:
        assert a.conditions[0]=='clean' and set(a.conditions)<=set(conditions)
        assert len(set(a.conditions))==len(a.conditions)
        conditions=a.conditions
    invariant=a.verify_invariant_no_ipt and ignores_ipt(model)
    invariant_checks=[]
    if invariant:
        assert a.split=='test','Invariant reuse requires a frozen full-test clean result'
        # These supported architectures ignore channel0 in every ensemble member.
        # The only input-dependent decision correction uses unchanged direction.
        assert np.asarray(bias['bias']).ndim in (1,2)
        check_pos=np.random.default_rng(73261115).choice(len(ix),min(4096,len(ix)),replace=False)
        check_x=np.array(d['X'][ix[check_pos]],dtype='f4')
        original=infer(model,check_x,np.arange(len(check_x)),a.device)
    for condition in conditions:
        j=catalogue.index(condition)
        rng=np.random.default_rng(31815+j);pred=[]
        cached=HERE/'full_test'/run.name
        if a.split=='test' and condition=='clean' and (cached/'evaluation.json').exists():
            ev=json.loads((cached/'evaluation.json').read_text());cache=json.loads((cached/'cache.json').read_text())
            assert ev['checkpoint_sha256']==sha(checkpoint(run)) and ev['bias_sha256']==sha(bias_file)
            assert cache['indices_sha256']==sha(ixfile) and cache['device']==a.device
            pp=np.load(cached/'predictions.npy');assert len(pp)==len(ix)
            clean_reused_from=str(cached/'predictions.npy')
        elif invariant and condition!='clean':
            # Validate perturbation preserves all consumed features on every row.
            for i in range(0,len(ix),8192):
                raw=np.array(d['X'][ix[i:i+8192]],dtype='f4');changed=perturb(raw,condition,rng)
                assert np.array_equal(raw[:,1:],changed[:,1:])
            changed=perturb(check_x,condition,np.random.default_rng(31815+j))
            zz=infer(model,changed,np.arange(len(changed)),a.device)
            assert np.array_equal(original,zz),'IPT-free inference unexpectedly changed'
            pp=clean.copy()
            invariant_checks.append(dict(condition=condition,unchanged_consumed_input_rows=len(ix),
                actual_forward_rows=len(check_x),bitwise_equal_logits=True))
        else:
            with torch.inference_mode():
                for i in range(0,len(ix),1024):
                    ids=ix[i:i+1024];x=perturb(d['X'][ids],condition,rng)
                    z=model(torch.as_tensor(x,device=a.device)).cpu().numpy()
                    pred.append(corrected_predictions(z,bias,x,np.arange(len(x))))
            pp=np.concatenate(pred)
        folder=out/condition;folder.mkdir(exist_ok=True)
        r=export(folder,y,pp,month,classes);np.save(folder/'predictions.npy',pp.astype('i2'))
        if condition=='clean':clean=pp;baseline=r['macro_f1']
        row=dict(condition=condition,macro_f1=r['macro_f1'],delta_pp=100*(r['macro_f1']-baseline),
            accuracy=r['accuracy'],changed_predictions=int((pp!=clean).sum()))
        results.append(row);print('STRESS',run.name,condition,row,flush=True)
    dump(out/'summary.json',dict(run=run.name,split=a.split,suite=a.suite,rows=len(ix),results=results,
        device=a.device,threads=a.threads,producer_sha256=sha(HERE/'stress.py'),
        clean_reused_from=clean_reused_from,
        invariant_reuse=invariant,invariant_checks=invariant_checks,
        checkpoint_sha256=sha(checkpoint(run)),bias_sha256=sha(bias_file),indices_sha256=sha(ixfile),
        seed=31815,elapsed_seconds=time.monotonic()-started,
        method=('Multiply IPT only, keep zero/padding, clip0..65000ms, no rounding or retraining.' if a.suite=='base' else
                'IPT scale with nearest-ms rounding; or additive zero-mean Gaussian ms noise on positions2..30, clip and nearest-ms rounding. Observed zero intervals may change; padding and first-IPT convention stay fixed.')+
               ' Synthetic sensitivity, not external-network proof.'))

if __name__=='__main__':main()

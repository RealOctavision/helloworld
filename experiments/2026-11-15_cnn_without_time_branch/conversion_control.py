"""Separate deletion itself from the numerical trajectory of matched retraining.

Deterministically slice the already fitted baseline, preserve its decision bias,
then evaluate the frozen conversion. No new fitting or test-based choices.
"""
from datetime import datetime, timezone
import copy
from core import *
from evaluate import corrected_predictions, export


def main():
    setup(4);out=HERE/'converted';out.mkdir(exist_ok=True)
    experiment=json.loads((HERE/'PROTOCOL.json').read_text());baseline=Path(experiment['baseline_run'])
    parent=baseline.parent.parent
    old_record=next(r for r in json.loads((parent/'frozen_selection.json').read_text())['candidates'] if r['run']==baseline.name)
    assert sha(baseline/'best.pt')==old_record['checkpoint_sha256']==experiment['baseline_checkpoint_sha256']
    original=torch.load(baseline/'best.pt',map_location='cpu',weights_only=True)
    m=Classifier(initial='scratch');state={}
    for key in m.state_dict():
        value=original['state'][key]
        if key in ['backbone.cnn_ppi.0.conv1.weight','backbone.cnn_ppi.0.downsample.1.weight']:value=value[:,10:].clone()
        state[key]=value
    assert torch.count_nonzero(original['state']['backbone.packet_ipt_nn_embedding.weight'][0])==0
    m.load_state_dict(state,strict=True)
    # Verify the fitted, not merely initial, model on calibration rows before test.
    ref=ReferenceClassifier(815,'no_ipt','mlp','scratch','train');ref.load_state_dict(original['state'],strict=True)
    ref.eval();m.eval();d=load_arrays();probe=np.load(DATA/'calibration_probe.npy')[:2048]
    x=torch.tensor(np.array(d['X'][probe],dtype='f4'))
    with torch.inference_mode():a=ref(x);b=m(x[:,1:])
    error=float((a-b).abs().max());assert error<2e-4
    bias=json.loads(Path(old_record['bias_file']).read_text())
    pa=corrected_predictions(a.numpy(),bias,d['X'],probe);pb=corrected_predictions(b.numpy(),bias,d['X'],probe)
    assert np.array_equal(pa,pb)
    torch.save({'state':state,'config':original['config'],'source_checkpoint_sha256':old_record['checkpoint_sha256'],
                'operation':'Delete zero-only IPT embedding/bins and unused first-block weight columns; no training'},out/'best.pt')
    dump(out/'bias.json',bias)
    record={'created_utc':datetime.now(timezone.utc).isoformat(),'run':'converted_baseline','run_path':str(out),
            'checkpoint_sha256':sha(out/'best.pt'),'bias_file':str(out/'bias.json'),'bias_sha256':sha(out/'bias.json'),
            'data_manifest_sha256':sha(DATA/'manifest.json'),'source_checkpoint_sha256':old_record['checkpoint_sha256'],
            'new_training_updates':0,'inherited_training_updates':48000,'calibration_max_logit_error':error,
            'calibration_decisions_agree':True,'rule':'Deterministic deletion, retain original bias; no test-dependent choice'}
    dump(out/'frozen_selection.json',{'candidates':[record]})
    del ref,x,a,b,state,original
    m.to('mps').eval();ix=np.load(DATA/'test_indices.npy');old_pred=np.load(parent/'full_test'/baseline.name/'predictions.npy')
    old_logits=np.load(parent/'full_test'/baseline.name/'logits.npy',mmap_mode='r')
    predictions=[];maximum_error=0.;started=time.monotonic()
    with torch.inference_mode():
        for start in range(0,len(ix),1024):
            take=ix[start:start+1024];values=np.array(d['X'][take,1:3],dtype='f4')
            logits=m(torch.as_tensor(values,device='mps')).cpu().numpy()
            maximum_error=max(maximum_error,float(np.max(np.abs(logits-old_logits[start:start+len(take)]))))
            predictions.append(corrected_predictions(logits,bias,d['X'],take))
    pred=np.concatenate(predictions).astype('i2');np.save(out/'predictions.npy',pred)
    metrics=export(out,np.array(d['y'][ix]),pred,np.array(d['month'][ix]),json.loads((DATA/'manifest.json').read_text())['classes'])
    result={'operation':record['rule'],'new_training_updates':0,'rows':len(ix),
            'prediction_disagreements_vs_baseline':int((pred!=old_pred).sum()),'max_logit_difference_vs_cached_baseline':maximum_error,
            'macro_f1_pct':100*metrics['macro_f1'],'accuracy_pct':100*metrics['accuracy'],
            'elapsed_seconds':time.monotonic()-started,'checkpoint_sha256':record['checkpoint_sha256'],
            'frozen_before_test':True}
    dump(out/'comparison.json',result);print('CONVERSION',json.dumps(result),flush=True)


if __name__=='__main__':main()

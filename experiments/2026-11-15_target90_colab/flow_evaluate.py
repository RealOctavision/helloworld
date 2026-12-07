"""Full natural split scoring. Test requires a prior, hash-bound frozen selection."""
import argparse,csv
from core import *
from flow_core import FlowClassifier,infer_flow
from hybrid_core import StatsBlend

def build_neural(c):
    if c.get('architecture')=='stats_blend':return StatsBlend(c['cnn_config'],c['stats_config'],c['stats_weight'])
    if 'stats_mode' in c:return FlowClassifier(c['seed'],c['arm'],'scratch',c['bn_mode'],c['stats_mode'])
    if c.get('architecture')=='ensemble':
        return LogitEnsemble([build_neural(m['config']) for m in c['members']],c['weights'])
    if 'bins' in c:
        from train_tabm import PacketTabM
        m=PacketTabM(c['arm'],[torch.tensor(b,dtype=torch.float32) for b in c['bins']],c['keep'],c['k'],c['width'])
    elif c.get('architecture')=='packet_mlp':m=PacketMLP(c['seed'],c['arm'],'scratch')
    elif c.get('architecture')=='packet_graph':m=PacketGraph(c['seed'],c['arm'],'scratch',c['graph_mode'],c['graph_width'])
    elif c.get('architecture')=='packet_transformer':m=PacketTransformer(c['seed'],c['arm'],'scratch',c['graph_width'])
    else:m=Classifier(c['seed'],c['arm'],c['readout'],'scratch',time_mode=c.get('time_mode','raw'))
    return m

def load_model(run,device):
    run=Path(run);cfg=json.loads((run/'protocol.json').read_text())
    if (run/'best.txt').exists():
        import lightgbm as lgb
        return lgb.Booster(model_file=str(run/'best.txt')),cfg,'tree'
    ck=torch.load(run/'best.pt',map_location='cpu',weights_only=True);m=build_neural(ck['config'])
    m.load_state_dict(ck['state'],strict=True);m.to(device).eval();return m,cfg,'neural'

def checkpoint(run):return Path(run)/('best.txt' if (Path(run)/'best.txt').exists() else 'best.pt')

def corrected_predictions(logits,bias_config,x,indices):
    b=bias_config;bias=np.array(b['calibration']['bias'] if 'calibration' in b else b['bias'])
    if bias.ndim==2:
        groups=np.searchsorted(b['length_boundaries'],(x[indices,1]!=0).sum(1),side='left')
        bias=bias[groups]
    return (logits+bias).argmax(1)

def export(out,y,pred,months,classes):
    total=metric(y,pred);bymonth={str(m):metric(y[months==m],pred[months==m]) for m in np.unique(months)}
    dump(out/'metrics.json',dict(overall=total,by_month=bymonth))
    with (out/'services.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['subset','service','support','precision_pct','recall_pct','f1_pct'])
        for subset,r in [('all',total),*bymonth.items()]:
            for c,name in enumerate(classes):w.writerow([subset,name,r['support'][c],100*r['precision'][c],100*r['recall'][c],100*r['f1'][c]])
    with (out/'overall.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['subset','rows','supported_classes','macro_f1_53_pct','supported_macro_f1_pct','accuracy_pct','macro_recall_pct'])
        for subset,r in [('all',total),*bymonth.items()]:w.writerow([subset,r['rows'],sum(np.array(r['support'])>0),100*r['macro_f1'],100*r['supported_macro_f1'],100*r['accuracy'],100*r['macro_recall']])
    return total

def main():
    p=argparse.ArgumentParser();p.add_argument('run');p.add_argument('--split',required=True,choices=['calibration','selection','test'])
    p.add_argument('--device',default='cpu');p.add_argument('--threads',type=int,default=2);p.add_argument('--bias-file')
    p.add_argument('--freeze');a=p.parse_args();setup(a.threads);run=Path(a.run);assert (run/'complete.json').exists()
    key=a.split;out=HERE/f'full_{key}'/run.name;out.mkdir(parents=True,exist_ok=True);started=time.monotonic()
    ckhash=sha(checkpoint(run));bias_file=Path(a.bias_file) if a.bias_file else run/'best_metrics.json'
    if a.split=='test':
        assert a.freeze,'Test scoring requires frozen selection manifest'
        frozen=json.loads(Path(a.freeze).read_text());record=next(x for x in frozen['candidates'] if x['run']==run.name)
        assert record['checkpoint_sha256']==ckhash
        assert record['bias_sha256']==sha(bias_file)
        assert record['data_manifest_sha256']==sha(DATA/'manifest.json')
    d=load_arrays();ix=np.load(DATA/f'{key}_indices.npy');y=np.array(d['y'][ix]);month=np.array(d['month'][ix]);meta=json.loads((DATA/'manifest.json').read_text())
    if (out/'logits.npy').exists():
        previous=json.loads((out/'cache.json').read_text());assert previous['checkpoint_sha256']==ckhash
        assert previous['indices_sha256']==sha(DATA/f'{key}_indices.npy');logits=np.load(out/'logits.npy')
        inference_device=previous['device']
    else:
        model,cfg,kind=load_model(run,a.device)
        if kind=='tree':
            from tree_baseline import features
            logits=np.concatenate([model.predict(features(d['X'][ix[i:i+20000]],cfg['arm']),raw_score=True,num_threads=a.threads).astype('f4') for i in range(0,len(ix),20000)])
        else:logits=infer_flow(model,d['X'],np.load(DATA/'flowstats37.npy',mmap_mode='r'),ix,a.device)
        assert np.isfinite(logits).all();np.save(out/'logits.npy',logits)
        dump(out/'cache.json',dict(checkpoint_sha256=ckhash,indices_sha256=sha(DATA/f'{key}_indices.npy'),rows=len(ix),device=a.device))
        inference_device=a.device
    b=json.loads(bias_file.read_text());pred=corrected_predictions(logits,b,d['X'],ix)
    np.save(out/'predictions.npy',pred.astype('i2'))
    total=export(out,y,pred,month,meta['classes'])
    dump(out/'evaluation.json',dict(run=run.name,split=key,checkpoint_sha256=ckhash,bias_file=str(bias_file),bias_sha256=sha(bias_file),
        data_manifest_sha256=sha(DATA/'manifest.json'),elapsed_seconds=time.monotonic()-started,
        inference_device=inference_device,requested_device=a.device,threads=a.threads,
        producer_sha256=sha(HERE/'flow_evaluate.py'),core_sha256=sha(HERE/'core.py'),
        interpretation='all12-month interpolation; exact no-IPT input groups disjoint, not a future-month or external-site test'))
    print(key,run.name,'F1',100*total['macro_f1'],'acc',100*total['accuracy'],'rows',len(ix),'sec',round(time.monotonic()-started,1),flush=True)

if __name__=='__main__':main()

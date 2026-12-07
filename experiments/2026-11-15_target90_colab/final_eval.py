"""Score only hash-frozen candidates; test labels never select models/biases."""
import argparse,csv,tarfile
from core import *
from evaluate import build_neural,export
from flow_core import FlowClassifier
from hybrid_core import StatsBlend
from residual_tree import TreeResidual

def snapshot_completed_tests():
    """Keep completed evaluations recoverable if the Colab assignment ends."""
    if not str(HERE).startswith('/content/'):
        return  # Local results already reside on persistent project storage.
    completed=list((HERE/'final_test').rglob('evaluation.json'))
    sequence=len(completed);archive=Path(f'/content/final_progress_{sequence:03d}.tar.gz')
    with tarfile.open(archive,'w:gz',compresslevel=2) as t:
        for marker in completed:
            for p in marker.parent.iterdir():
                if p.is_file():t.add(p,arcname=str(p.relative_to(HERE)))
        for name in ['frozen_final.json','frozen_final.sha256']:t.add(HERE/name,arcname=name)
    v=dict(sequence=sequence,path=str(archive),bytes=archive.stat().st_size,sha256=sha(archive),stage='evaluations_complete' if sequence==16 else 'evaluation_saved')
    temp=HERE/'final_progress.tmp';temp.write_text(json.dumps(v));temp.replace(HERE/'final_progress.json')
    print('FINAL_SNAPSHOT',json.dumps(v),flush=True)

def load_candidate(record,device):
    p=HERE/record['checkpoint'];b=HERE/record['bias_file']
    assert sha(p)==record['checkpoint_sha256'] and sha(b)==record['bias_sha256']
    ck=torch.load(p,map_location='cpu',weights_only=True);c=ck['config']
    if c.get('architecture') in ['tree_residual','stats_tree_blend']:return TreeResidual(ck,device).eval(),json.loads(b.read_text()),c
    if c.get('architecture')=='stats_blend':m=StatsBlend(c['cnn_config'],c['stats_config'],c['stats_weight'])
    elif 'stats_mode' in c:m=FlowClassifier(c['seed'],c['arm'],'scratch',c['bn_mode'],c['stats_mode'])
    else:m=build_neural(c)
    m.load_state_dict(ck['state'],strict=True);m.to(device).eval()
    return m,json.loads(b.read_text()),c

@torch.inference_mode()
def predict(m,bias,x,stats,config,device,batch=1024):
    if config.get('architecture') in ['tree_residual','stats_tree_blend']:batch=8192
    pred=np.empty(len(x),'i2');raw=np.empty(len(x),'i2')
    b=np.asarray(bias['bias'],dtype='f8')
    for lo in range(0,len(x),batch):
        hi=min(lo+batch,len(x));xx=np.array(x[lo:hi],dtype='f4');xt=torch.as_tensor(xx,device=device)
        if 'stats_mode' in config:
            assert stats is not None
            st=torch.as_tensor(np.array(stats[lo:hi],dtype='f4'),device=device);z=m(xt,st).cpu().numpy()
        else:z=m(xt).cpu().numpy()
        assert np.isfinite(z).all();raw[lo:hi]=z.argmax(1)
        bb=b
        if b.ndim==2:
            group=np.searchsorted(bias['length_boundaries'],(xx[:,1]!=0).sum(1),side='left');bb=b[group]
        pred[lo:hi]=(z+bb).argmax(1)
        if lo and lo%(1024*512)==0:print('SCORED_ROWS',lo,flush=True)
    return pred,raw

def main():
    p=argparse.ArgumentParser();p.add_argument('--freeze',default='frozen_final.json');p.add_argument('--cohort',required=True)
    p.add_argument('--device',default='cuda');p.add_argument('--tag');a=p.parse_args();setup(2)
    frozen=json.loads((HERE/a.freeze).read_text());cohort=frozen['cohorts'][a.cohort];folder=HERE/cohort['folder']
    for n,expected in frozen['source_sha256'].items():assert sha(HERE/n)==expected,('source_changed',n)
    assert sha(folder/'manifest.json')==cohort['manifest_sha256']
    meta=json.loads((folder/'manifest.json').read_text());d={k:np.load(folder/f'{k}.npy',mmap_mode='r') for k in ['X','y','month','id']}
    for k,expected in cohort['array_sha256'].items():assert sha(folder/f'{k}.npy')==expected,(a.cohort,k)
    stats=np.load(folder/'flowstats37.npy',mmap_mode='r') if (folder/'flowstats37.npy').exists() else None
    for rec in frozen['candidates']:
        if a.tag and rec['tag']!=a.tag:continue
        out=HERE/'final_test'/a.cohort/rec['tag'];out.mkdir(parents=True,exist_ok=True)
        if (out/'evaluation.json').exists():
            old=json.loads((out/'evaluation.json').read_text());assert old['freeze_sha256']==sha(HERE/a.freeze)
            continue
        started=time.monotonic();m,b,c=load_candidate(rec,a.device)
        pred,raw=predict(m,b,d['X'],stats,c,a.device)
        np.save(out/'predictions.npy',pred);np.save(out/'raw_predictions.npy',raw)
        total=export(out,d['y'],pred,d['month'],meta['classes']);dump(out/'raw_metrics.json',metric(d['y'],raw))
        if stats is not None:
            n=np.array(stats[:,2]+stats[:,3]);groups={}
            for label,mask in [('whole_flow_at_most30',n<=30),('whole_flow_over30',n>30)]:
                groups[label]=metric(d['y'][mask],pred[mask])
            dump(out/'observation_groups.json',groups)
        dump(out/'evaluation.json',dict(tag=rec['tag'],cohort=a.cohort,rows=len(pred),device=a.device,
            freeze_sha256=sha(HERE/a.freeze),checkpoint_sha256=rec['checkpoint_sha256'],bias_sha256=rec['bias_sha256'],
            elapsed_seconds=time.monotonic()-started,parameters=sum(v.numel() for v in m.parameters()),
            interpretation=cohort['interpretation']))
        print('FINAL_TEST',a.cohort,rec['tag'],'F1',100*total['macro_f1'],'accuracy',100*total['accuracy'],flush=True)
        del m
        snapshot_completed_tests()

if __name__=='__main__':main()

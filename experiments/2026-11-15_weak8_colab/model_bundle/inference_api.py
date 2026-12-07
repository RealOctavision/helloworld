"""Frozen metadata-only53-class classifier, with validation-selected fallback."""
from pathlib import Path
import hashlib,json
import numpy as np,torch
from core import Classifier
from features import features
from context_model import ContextClassifier,forward_neural
def digest(path):return hashlib.file_digest(Path(path).open('rb'),'sha256').hexdigest()
class Predictor:
    def __init__(self,track,device='cpu',version='selected',bundle=None):
        self.root=Path(bundle) if bundle else Path(__file__).resolve().parent
        manifest=json.loads((self.root/'manifest.json').read_text());self.classes=manifest['classes'];self.device=device
        if track not in manifest['models']:raise ValueError('Unknown track')
        if version=='selected':version=manifest['deployment'][track]['source']
        if version not in ['new','legacy']:raise ValueError('version must be selected/new/legacy')
        self.version=version;self.legacy=None
        if version=='legacy':
            from legacy_inference import Predictor as Legacy
            self.legacy=Legacy(track,device=device,bundle=self.root/'legacy');return
        r=self.record=manifest['models'][track];cp=self.root/'assets'/f'{r["cnn"]}_{r["arm"]}.pt';bp=self.root/r['bias_file']
        if digest(cp)!=r['cnn_sha256'] or digest(bp)!=r['bias_sha256']:raise ValueError('Frozen artifact hash mismatch')
        for f,h in manifest['inference_source_sha256'].items():
            if digest(self.root/f)!=h:raise ValueError('Source hash mismatch: '+f)
        ck=torch.load(cp,map_location='cpu',weights_only=True);c=ck['config']
        self.cnn=(ContextClassifier(c,r['arm']) if 'context_scope' in c else Classifier(c['seed'],r['arm'],c['readout'],'scratch',c['bn_mode'])).to(device);self.cnn.load_state_dict(ck['state'],strict=True);self.cnn.eval()
        self.tree=None;self.weight=np.asarray(r.get('class_weights',r['tree_weight']),dtype='f4');b=json.loads(bp.read_text());self.bias=np.asarray(b['bias'],dtype='f8');self.bounds=b['length_boundaries']
        if r['tree_weight']:
            mp=self.root/'runs'/r['run']/('model.cbm' if r['learner']=='catboost' else 'model.ubj')
            if digest(mp)!=r['model_sha256']:raise ValueError('Tree hash mismatch')
            if r['learner']=='catboost':
                from catboost import CatBoostClassifier
                self.tree=CatBoostClassifier();self.tree.load_model(str(mp))
                self.tokens=np.array([str(v).encode('ascii') for v in range(-1500,1501)],dtype=object)
            else:
                import xgboost as xgb
                self.tree=xgb.Booster();self.tree.load_model(mp);self.tree.set_param({'device':'cuda' if str(device).startswith('cuda') else 'cpu','nthread':2})
    @torch.inference_mode()
    def predict(self,ppi,flowstats37=None,quic_metadata=None,quic_packets=None):
        if self.legacy is not None:return self.legacy.predict(ppi,flowstats37)
        x=np.asarray(ppi,dtype='f4');r=self.record
        if x.ndim!=3 or x.shape[1:]!=(3,30) or not np.isfinite(x).all():raise ValueError('Expected finite PPI[N,3,30]')
        if not np.isin(x[:,1],[-1,0,1]).all() or (x[:,2]<0).any() or (x[:,2]>1500).any() or (x[:,2]!=np.floor(x[:,2])).any():raise ValueError('Invalid canonical direction/size')
        if (x[:,0]<0).any() or (x[:,0]>65000).any():raise ValueError('IPT must be canonical milliseconds0..65000')
        s=np.zeros((len(x),37),'f4') if flowstats37 is None else np.asarray(flowstats37,dtype='f4')
        if r['budget']=='whole_flow' and flowstats37 is None:raise ValueError('Whole-flow track requires full observed-flow37 metadata, not first30 statistics')
        if s.shape!=(len(x),37) or not np.isfinite(s).all() or (s<0).any():raise ValueError('Expected nonnegative finite flowstats37[N,37]')
        q=None
        neural_scope=getattr(self.cnn,'scope','packet')
        if r['scope'] in ['visible','events_full'] or neural_scope in ['visible','events_full']:
            if quic_metadata is None:raise ValueError('This track requires visible QUIC client/server versions, token LENGTH and 0-RTT COUNT; see manifest')
            q=np.asarray(quic_metadata)
            if q.shape!=(len(x),4) or not np.isfinite(q).all() or (q<0).any() or (q!=np.floor(q)).any():raise ValueError('Expected nonnegative integer QUIC metadata[N,4]')
        e=None
        if r['scope'].startswith('events_') or neural_scope.startswith('events_'):
            if quic_packets is None:raise ValueError('This track requires first30 visible QUIC packet-type bitmaps; see manifest')
            e=np.asarray(quic_packets)
            if e.shape!=(len(x),30) or not np.isfinite(e).all() or (e<0).any() or (e>255).any() or (e!=np.floor(e)).any():raise ValueError('Expected integer QUIC_PACKETS[N,30] in0..255')
        result=[]
        for lo in range(0,len(x),8192):
            xx=x[lo:lo+8192];ss=s[lo:lo+8192];chunks=[]
            for i in range(0,len(xx),1024):chunks.append(forward_neural(self.cnn,torch.as_tensor(xx[i:i+1024],device=self.device),ss[i:i+1024],q[lo+i:lo+i+1024] if q is not None else None,e[lo+i:lo+i+1024] if e is not None else None).cpu().numpy())
            z=np.concatenate(chunks)
            if self.tree is not None:
                f=features(xx,ss,r['arm'],r['scope'],q[lo:lo+8192] if q is not None else None)
                if r['learner']=='catboost':
                    from catboost import Pool,FeaturesData
                    signed=np.asarray(xx[:,1]*xx[:,2],dtype='i4')
                    inp=np.ascontiguousarray(np.concatenate([f,signed/1500],1),dtype='f4') if r['kind']=='numeric' else FeaturesData(num_feature_data=f,cat_feature_data=self.tokens[signed+1500])
                    t=self.tree.predict(Pool(inp),prediction_type='RawFormulaVal',thread_count=2).astype('f4')
                else:
                    import xgboost as xgb
                    t=self.tree.predict(xgb.DMatrix(f,nthread=2),output_margin=True)
                z=(1-self.weight)*z+self.weight*t
            g=np.searchsorted(self.bounds,(xx[:,1]!=0).sum(1));result.append((z+self.bias[g]).argmax(1).astype('i2'))
        return np.concatenate(result) if result else np.empty(0,'i2')

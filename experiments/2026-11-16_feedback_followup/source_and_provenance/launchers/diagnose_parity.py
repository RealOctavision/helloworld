import sys,json,hashlib
from pathlib import Path
sys.path.insert(0,'/content/review53')
import campaign as c
import numpy as np,torch,xgboost as xgb
H=c.H;d=c.data('confirmation');a=c.frozen_logits('confirmation');p=c.selected('whole_flow_with_ipt')
z=.75*a['neural']+.25*a['tree'];g=np.searchsorted(p.bounds,(d['X'][:,1]!=0).sum(1));score=z+p.bias[g];pred=score.argmax(1)
old=np.load('/content/historical_predictions.npy');ix=np.flatnonzero(old!=pred);rank=np.sort(score[ix],axis=1);gap=rank[:,-1]-rank[:,-2]
probe=np.unique(np.concatenate([np.arange(256),ix[:256]]));direct=p.predict(d['X'][probe],d['s'][probe])
out=dict(rows=len(old),disagreements=len(ix),agreement=float((old==pred).mean()),historical_f1=c.metric(d['y'],old)['macro_f1'],a100_f1=c.metric(d['y'],pred)['macro_f1'],changed_top2_margin_quantiles=np.quantile(gap,[0,.5,.9,1]).tolist() if len(ix) else [],direct_inference_vs_campaign_disagreements=int((direct!=pred[probe]).sum()),direct_probe_rows=len(probe),torch=torch.__version__,xgboost=xgb.__version__,gpu=torch.cuda.get_device_name(),allow_tf32=torch.backends.cuda.matmul.allow_tf32,indices=ix.tolist())
c.dump(H/'followup/parity_diagnostic.json',out);np.save(H/'followup/a100_predictions.npy',pred.astype('i2'));print(json.dumps(out),flush=True)

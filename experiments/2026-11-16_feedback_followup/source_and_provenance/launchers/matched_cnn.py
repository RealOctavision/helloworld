"""Re-evaluate the historical 1.307M CNN on exactly the new tree's rows and calibration."""
import sys,time,hashlib,json
from pathlib import Path
sys.path.insert(0,'/content/review53')
import campaign as c
import torch,numpy as np
H=c.H;O=c.O/'matched_cnn';O.mkdir(exist_ok=True)
while not (c.O/'e07_e08.json').exists():time.sleep(5)
tr=c.data('train');ix=np.load(H/'data/train/cap30000.npy');digest=hashlib.sha256(np.asarray(tr['id'][ix],dtype='<i8').tobytes()).hexdigest()
assert digest=='fba3f987c5768197707f050596934204670a1bb536c8371c2829d8031e550e69'
tree=json.loads((c.O/'tree_packet/protocol.json').read_text());assert tree['train_ids_sha256']==digest
ck=torch.load('/content/matched_cnn.pt',map_location='cpu',weights_only=True);cfg=ck['config']
m=c.Classifier(cfg['seed'],cfg['arm'],cfg['readout'],'scratch',cfg['bn_mode']).cuda();m.load_state_dict(ck['state'],strict=True)
cal=c.data('calibration');ci=c.ix_probe(cal);test=c.data('confirmation');cz=c.infer(m,cal,ci);tz=c.infer(m,test)
pop=np.array(json.loads((H/'data/train/manifest.json').read_text())['train_population'],dtype='f8');pop/=pop.sum()
b,_=c.fit(cz,cal['y'][ci],c.calibration(cz,cal['y'][ci],pop,np.full(53,1/53))['bias']);pred=(tz+b).argmax(1)
np.save(O/'predictions.npy',pred.astype('i2'));c.dump(O/'result.json',dict(evaluation=c.slim(c.metric(test['y'],pred)),train_rows=len(ix),train_ids_sha256=digest,calibration_rows=len(ci),calibration='same current calibration probe and prior+class-bias routine as trees',config=cfg,checkpoint_step=ck['step'],checkpoint_sha256=hashlib.file_digest(Path('/content/matched_cnn.pt').open('rb'),'sha256').hexdigest(),bias=b.tolist(),scope='same train IDs/input horizon/test/calibration; differing optimization and public pretraining, no matched FLOPs'))
print('MATCHED_CNN_COMPLETE',c.metric(test['y'],pred)['macro_f1'],flush=True)

from pathlib import Path
import subprocess,json,numpy as np
h=Path('/content/weak8')
subprocess.run(['python3','-u',str(h/'sample_coverage.py')],check=True,cwd=h)
q=np.load(h/'data/train_augmented/q.npy',mmap_mode='r');y=np.load(h/'data/train_augmented/y.npy',mmap_mode='r');names=json.loads((h/'assets/classes_manifest.json').read_text())['classes'];out={}
for c,name in enumerate(names):
 a=q[y==c];entry={}
 for j,col in enumerate(['client_version','server_version']):
  v,n=np.unique(a[:,j],return_counts=True);entry[col]={str(int(k)):int(t) for k,t in zip(v,n)}
 for j,col in enumerate(['token_length','zero_rtt_count'],2):entry[col]={'nonzero_fraction':float(np.mean(a[:,j]>0)),'quantile_0_50_90_99_100':np.quantile(a[:,j],[0,.5,.9,.99,1]).tolist()}
 out[name]=entry
(h/'training_header_diagnostic.json').write_text(json.dumps(out,indent=2)+'\n')
print('TRAINING_METADATA_INSPECTION_COMPLETE')

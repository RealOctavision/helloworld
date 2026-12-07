from pathlib import Path
import sys,shutil,json,numpy as np
H=Path('/content/review53');sys.path.insert(0,str(H));import temporal as t
cal=t.load('calibration');test=t.load('test');pop=np.array(json.loads((H/'temporal/ready.json').read_text())['train_population'],dtype='f8');pop/=pop.sum();q=np.sqrt(pop);q/=q.sum()
for name in ['first30_with_ipt','whole_with_ipt']:
 out=t.O/name;old=json.loads((out/'em.json').read_text())
 if old.get('final_posterior_recomputed'):continue
 shutil.copy2(out/'em.json',out/'em_before_final_estep.json')
 t.em(np.load(out/'calibration_logits.npy',mmap_mode='r'),np.load(out/'test_logits.npy',mmap_mode='r'),cal,test,q,out)
 print('EM_FINAL_ESTEP',name,json.loads((out/'em.json').read_text())['global_em']['macro_f1'],flush=True)

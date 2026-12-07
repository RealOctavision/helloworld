"""E5: validation-frozen raw-margin cascade; cached quality != measured cost.
No training. Thresholds are committed before reading monthly logits/labels.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse,csv,hashlib,json,time,platform
import numpy as np
import torch
from models import Teacher,make_student

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];OUT=HERE/'cascade'
E1=HERE/'calibration';Q1=HERE.parent/'2026-11-02_q1_teacher_kd'
BUDGETS=[0,.05,.10,.20,.40,1.]
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb')as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def dump(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def writecsv(p,rows):
 with Path(p).open('w')as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def load(p):
 with np.load(p,allow_pickle=False)as z:return {k:z[k]for k in z.files}
def utc():return datetime.now(timezone.utc).isoformat()
def margin(z):
 top=np.partition(z,-2,axis=1)[:,-2:];return top.max(1)-top.min(1)
def route(m,q,t):return np.zeros(len(m),bool)if q==0 else np.ones(len(m),bool)if q==1 else m<=t

def cached(job,split):
 folder=(OUT/'logits' if split=='202501' else E1/'logits')/job['id']
 p=folder/(split+'.npz');meta=read(folder/(split+'.json'))
 assert sha(p)==meta['logits_sha256']
 assert meta['job']==job['id'] and meta['checkpoint_sha256']==job['checkpoint_sha256'] and meta['classes']==job['classes']
 raw=ROOT/meta['input_path'];assert sha(raw)==meta['input_sha256']
 a=load(p)
 with np.load(raw,allow_pickle=False)as d:
  assert np.array_equal(a['id'],d['id']) and np.array_equal(a['y'],d['y'])
 assert len(np.unique(a['id']))==len(a['id']) and np.isfinite(a['logits']).all()
 return a,dict(path=str(p.relative_to(ROOT)),sha256=sha(p),input_path=meta['input_path'],input_sha256=meta['input_sha256'],rows=len(a['y']))

def freeze():
 OUT.mkdir(exist_ok=True)
 if (OUT/'protocol.json').exists():raise FileExistsError('Threshold protocol already frozen')
 jobs=read(E1/'protocol.json')['jobs']
 for j in jobs:assert sha(ROOT/j['checkpoint_path'])==j['checkpoint_sha256']
 students=[j for j in jobs if j['variant']!='teacher'];thresholds={};bindings={}
 for j in students:
  a,b=cached(j,'existing_validation');assert len(a['y'])==3933
  m=margin(a['logits']);rows=[]
  for q in BUDGETS:
   t=None if q in [0,1]else float(np.quantile(m,q,method='linear'))
   selected=route(m,q,t)
   rows.append(dict(budget=q,threshold=t,validation_deferred=int(selected.sum()),validation_defer_rate=float(selected.mean())))
  thresholds[j['id']]=rows;bindings[j['id']]=b
 query=np.sort(np.random.default_rng(20261105).choice(3933,1000,replace=False))
 dump(OUT/'protocol.json',dict(created_utc=utc(),jobs=jobs,thresholds=thresholds,validation_bindings=bindings,
  code_sha256=sha(Path(__file__)),model_code_sha256=sha(HERE/'models.py'),
  splits=['existing_validation','calibration_holdout','202501','202504','202505'],
  gate='raw student top1 minus top2 logit margin <= fixed validation quantile; endpoints bypass threshold',
  temperature_note='Positive scalar temperature divides margin and threshold by T, preserving ranking and the quantile gate; raw numeric margin itself is not invariant. No softmax confidence gate.',
  threshold_selection='3933 original validation student logits only; no labels used; no monthly thresholds or budget retuning',
  unsupported_class_policy='Fixed20 macro; unsupported class contributes0, supports explicitly reported; March holdout Hangouts absent',
  oracle='Label-informed accuracy upper-bound diagnostic at each ACTUAL deferred count; never deployable and not a macro-F1 upper bound',
  benchmark=dict(query_indices=query.tolist(),query_rows=1000,source='original validation',batch_sizes=[1,128],warmup_passes=1,timed_passes=2,threads=2,nnpack=False,
   scope='raw CPU array -> float32 tensor -> student -> student-only gate -> teacher ONLY routed rows -> combine; both models resident; excludes disk input and checkpoint load'),
  primary='raw logits only',training_steps=0))
 print('FROZEN',sha(OUT/'protocol.json'),flush=True)

def metric(y,p):
 cm=np.bincount(y.astype(np.int64)*20+p,minlength=400).reshape(20,20)
 n=cm.sum(1);d=n+cm.sum(0);f=np.divide(2*np.diag(cm),d,out=np.zeros(20),where=d>0)
 eq=np.divide(cm,n[:,None],out=np.zeros((20,20)),where=n[:,None]>0);ed=eq.sum(0)+eq.sum(1)
 uf=np.divide(2*np.diag(eq),ed,out=np.zeros(20),where=ed>0)
 return dict(n=len(y),natural_macro_f1=float(f.mean()),uniform_macro_f1=float(uf.mean()),accuracy=float((p==y).mean()),supported_classes=int((n>0).sum())),f,n

def quality():
 p=read(OUT/'protocol.json');assert p['code_sha256']==sha(Path(__file__))
 rows=[];classes=[];bindings={};oracles=[]
 for s in [j for j in p['jobs']if j['variant']!='teacher']:
  teacher=next(j for j in p['jobs']if j['variant']=='teacher' and j['seed']==s['seed'])
  for split in p['splits']:
   if split=='202501' and not(OUT/'logits'/s['id']/(split+'.npz')).exists():continue
   a,ab=cached(s,split);b,bb=cached(teacher,split);assert ab['input_sha256']==bb['input_sha256']
   assert np.array_equal(a['id'],b['id'])and np.array_equal(a['y'],b['y'])
   bindings[s['id']+'/'+split]=dict(student=ab,teacher=bb)
   y=a['y'];sp=a['logits'].argmax(1);tp=b['logits'].argmax(1);m=margin(a['logits'])
   sm,sf,support=metric(y,sp);tm,tf,_=metric(y,tp);benefit=(sp!=y)&(tp==y);harm=(sp==y)&(tp!=y)
   for th in p['thresholds'][s['id']]:
    q=th['budget'];gate=route(m,q,th['threshold']);pred=np.where(gate,tp,sp);qm,qf,_=metric(y,pred)
    r=dict(student=s['id'],variant=s['variant'],seed=s['seed'],split=split,budget=q,threshold=th['threshold'],actual_deferred=int(gate.sum()),actual_defer_rate=float(gate.mean()),**qm,
     student_accuracy=sm['accuracy'],teacher_accuracy=tm['accuracy'],student_natural_macro_f1=sm['natural_macro_f1'],teacher_natural_macro_f1=tm['natural_macro_f1'],student_uniform_macro_f1=sm['uniform_macro_f1'],teacher_uniform_macro_f1=tm['uniform_macro_f1'],
     gained=int((gate&benefit).sum()),harmed=int((gate&harm).sum()),both_wrong_deferred=int((gate&(sp!=y)&(tp!=y)).sum()),teacher_wrong_deferred=int((gate&(tp!=y)).sum()),missed_teacher_correct_student_wrong=int((~gate&benefit).sum()),total_teacher_correct_student_wrong=int(benefit.sum()))
    assert int((pred==y).sum())==int((sp==y).sum())+r['gained']-r['harmed']
    if q==0:assert np.array_equal(pred,sp)
    if q==1:assert np.array_equal(pred,tp)
    rows.append(r)
    for c,name in enumerate(s['classes']):
     mask=y==c;classes.append(dict(student=s['id'],seed=s['seed'],split=split,budget=q,classname=name,support=int(support[c]),deferred=int((gate&mask).sum()),gained=int((gate&benefit&mask).sum()),harmed=int((gate&harm&mask).sum()),student_f1=float(sf[c]),cascade_f1=float(qf[c]),teacher_f1=float(tf[c])))
    # At most K routes: teacher fixes first; no harmful route is required.
    fixes=min(int(gate.sum()),int(benefit.sum()))
    oracles.append(dict(student=s['id'],split=split,budget=q,actual_budget_count=int(gate.sum()),oracle_accuracy=float(((sp==y).sum()+fixes)/len(y)),oracle_available_fixes=int(benefit.sum()),real_gains=r['gained'],real_harms=r['harmed'],diagnostic_only=True))
 writecsv(OUT/'quality.csv',rows);writecsv(OUT/'per_class.csv',classes);writecsv(OUT/'oracle_accuracy_bound.csv',oracles)
 dump(OUT/'quality_verification.json',dict(completed_utc=utc(),protocol_sha256=sha(OUT/'protocol.json'),bindings=bindings,rows=len(rows),class_rows=len(classes),unique_split_rows={split:next(r['n']for r in rows if r['split']==split)for split in set(r['split']for r in rows)},all_model_checkpoints_unchanged=all(sha(ROOT/j['checkpoint_path'])==j['checkpoint_sha256']for j in p['jobs']),paired_ids_labels_inputs_equal=True,gain_harm_accuracy_identity_passed=True))
 print('QUALITY',len(rows),'conditions',flush=True)

@torch.inference_mode()
def january():
 p=read(OUT/'protocol.json');source=HERE.parent/'2026-11-01_student_improvements/evaluation_inputs/google_only20_202501.npz';d=load(source)
 for j in p['jobs']:
  folder=OUT/'logits'/j['id'];target=folder/'202501.npz'
  if target.exists():cached(j,'202501');continue
  model=loadmodel(j);z=np.concatenate([model(torch.tensor(d['X'][i:i+512],dtype=torch.float32)).numpy()for i in range(0,len(d['y']),512)])
  assert np.isfinite(z).all();folder.mkdir(parents=True,exist_ok=True)
  np.savez_compressed(target,id=d['id'],y=d['y'],logits=z)
  dump(folder/'202501.json',dict(job=j['id'],checkpoint_sha256=j['checkpoint_sha256'],input_path=str(source.relative_to(ROOT)),input_sha256=sha(source),classes=j['classes'],logits_sha256=sha(target),rows=len(z),created_utc=utc(),model_code_sha256=sha(HERE/'models.py'),code_sha256=sha(Path(__file__))))
  print('JANUARY',j['id'],len(z),flush=True)
def loadmodel(j):
 assert sha(ROOT/j['checkpoint_path'])==j['checkpoint_sha256']
 model=Teacher(20)if j['variant']=='teacher' else make_student(20,j['seed'])
 cp=torch.load(ROOT/j['checkpoint_path'],map_location='cpu',weights_only=True);model.load_state_dict(cp['model'],strict=True)
 return model.eval().requires_grad_(False)

@torch.inference_mode()
def benchmark():
 p=read(OUT/'protocol.json');query=np.array(p['benchmark']['query_indices']);raw=load(Q1/'inputs/google_only20_validation.npz')['X'][query]
 rows=[];loads=[]
 for s in [j for j in p['jobs']if j['variant']!='teacher']:
  tj=next(j for j in p['jobs']if j['variant']=='teacher'and j['seed']==s['seed'])
  start=time.perf_counter();student=loadmodel(s);st=time.perf_counter()-start
  start=time.perf_counter();teacher=loadmodel(tj);tt=time.perf_counter()-start
  loads.append(dict(student=s['id'],student_load_seconds=st,teacher_load_seconds=tt,load_note='Single warm-filesystem constructor+weights_only load; not cold disk latency',student_parameter_buffer_bytes=sum(v.numel()*v.element_size()for v in student.state_dict().values()),teacher_parameter_buffer_bytes=sum(v.numel()*v.element_size()for v in teacher.state_dict().values())))
  ac,_=cached(s,'existing_validation');bc,_=cached(tj,'existing_validation')
  for batch in p['benchmark']['batch_sizes']:
   for th in p['thresholds'][s['id']]:
    q,t=th['budget'],th['threshold'];times=[];expected=route(margin(ac['logits'][query]),q,t)
    expectedpred=np.where(expected,bc['logits'][query].argmax(1),ac['logits'][query].argmax(1))
    for repeat in range(3):
     start=time.perf_counter();preds=[];gates=[];teacher_rows=0;teacher_calls=0
     for begin in range(0,len(raw),batch):
      x=torch.tensor(raw[begin:begin+batch],dtype=torch.float32);z=student(x);v=z.topk(2,dim=1).values;m=v[:,0]-v[:,1]
      gate=torch.zeros(len(x),dtype=torch.bool)if q==0 else torch.ones(len(x),dtype=torch.bool)if q==1 else m<=t
      pred=z.argmax(1)
      if gate.any():
       pred[gate]=teacher(x[gate]).argmax(1);teacher_rows+=int(gate.sum());teacher_calls+=1
      preds.append(pred);gates.append(gate)
     elapsed=time.perf_counter()-start
     actual=np.concatenate([a.numpy()for a in gates]);actualpred=np.concatenate([a.numpy()for a in preds])
     assert np.array_equal(actual,expected),'Batch kernel changed gate at threshold'
     assert np.array_equal(actualpred,expectedpred),'Actual cascade predictions differ from cache'
     if repeat:times.append(elapsed)
    rows.append(dict(student=s['id'],seed=s['seed'],budget=q,batch_size=batch,query_rows=len(raw),teacher_rows=teacher_rows,teacher_calls=teacher_calls,defer_rate=teacher_rows/len(raw),repeat1_seconds=times[0],repeat2_seconds=times[1],mean_ms_per_flow=np.mean(times)*1000/len(raw),min_ms_per_flow=min(times)*1000/len(raw),max_ms_per_flow=max(times)*1000/len(raw),cache_prediction_and_gate_parity=True))
    print('BENCH',s['id'],batch,q,rows[-1]['mean_ms_per_flow'],flush=True)
 writecsv(OUT/'cpu_cost.csv',rows);writecsv(OUT/'model_residency.csv',loads)
 dump(OUT/'cpu_environment.json',dict(created_utc=utc(),platform=platform.platform(),torch=str(torch.__version__),numpy=str(np.__version__),threads=torch.get_num_threads(),nnpack=False,protocol_sha256=sha(OUT/'protocol.json'),code_sha256=sha(Path(__file__)),note='No concurrent known research CPU job; resident parameter/buffer bytes exclude activations, allocator, Python and library overhead. End-to-end canonical-array path includes conversion/gate/gather/combine; packet parsing and disk I/O excluded.'))

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('action',choices=['freeze','quality','january','benchmark']);args=parser.parse_args()
 torch.set_num_threads(2);torch.set_num_interop_threads(1)
 with torch.backends.nnpack.flags(enabled=False):globals()[args.action]()

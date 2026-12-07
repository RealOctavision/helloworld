"""E10: fixed validation-margin rejection on label-disjoint non-Google services.
No fitting, no unknown-driven selection, no latency claims.
"""
from pathlib import Path
import argparse,csv,hashlib,json,sys
import numpy as np
import torch
import calibration as e
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];OUT=HERE/'open_set_probe'
SRC=ROOT/'experiments/2026-11-01_student_improvements';DIAG=ROOT/'experiments/2026-11-01_flow_diagnosis'
REPORT=ROOT/'reports/2026-11-05_autonomous_research/open_set_probe.md'
read=e.read;sha=e.sha;dump=e.dump;csvwrite=e.csv_write

def load(path,fields=None):
 with np.load(path,allow_pickle=False) as a:return {k:a[k] for k in (fields or a.files)}
def margin(z):
 a=np.partition(z,-2,axis=1)[:,-2:];return a.max(1)-a.min(1)
def array_sha(a):
 a=np.ascontiguousarray(a);h=hashlib.sha256(str((a.dtype.str,a.shape)).encode());h.update(a.tobytes());return h.hexdigest()
def known(j,split):
 path=HERE/'calibration/logits'/j['id']/(split+'.npz');m=read(path.with_suffix('.json'))
 assert sha(path)==m['logits_sha256'] and m['checkpoint_sha256']==j['checkpoint_sha256'] and m['classes']==j['classes']
 assert sha(ROOT/m['input_path'])==m['input_sha256']
 a=load(path);assert np.isfinite(a['logits']).all()
 raw=load(ROOT/m['input_path'],['id','y']);assert np.array_equal(a['id'],raw['id']) and np.array_equal(a['y'],raw['y'])
 return a,dict(path=str(path.relative_to(ROOT)),sha256=sha(path),metadata_sha256=sha(path.with_suffix('.json')))

def freeze():
 OUT.mkdir(exist_ok=True)
 if (OUT/'protocol.json').exists():raise FileExistsError('Protocol already frozen')
 jobs=e.protocol()['jobs'];old=read(SRC/'protocol.json')['cohorts'];man=read(DIAG/'manifest.json');meta=np.load(DIAG/'meta.npy',mmap_mode='r')
 u=old['non_google13'];k=old['google_only20'];assert jobs[0]['classes']==k['classes'];assert not(set(u['classes'])&set(k['classes']));assert not(set(u['codes'])&set(k['codes']))
 for c in [u,k]:
  assert all(man['services'][str(code)]==label for code,label in zip(c['codes'],c['classes']))
 sources={};index=read(SRC/'evaluation_inputs/index.json')
 for month in ['202504','202505']:
  path=SRC/'evaluation_inputs'/f'non_google13_{month}.npz';a=load(path,['id','y']);entry=next(x for x in index if x['cohort']=='non_google13' and x['month']==month)
  join=ROOT/entry['source'];assert sha(join)==entry['source_sha256'];b=load(join,['id','y','feature_row']);rows=meta[b['feature_row']]
  assert np.array_equal(a['id'],b['id']) and np.array_equal(a['y'],b['y']);assert np.array_equal(rows['id'],a['id'])
  assert np.array_equal(rows['app'],np.array(u['codes'])[a['y']]);assert np.all(rows['month']==man['months'].index(month));assert len(np.unique(a['id']))==len(a['id'])
  sources[month]=dict(path=str(path.relative_to(ROOT)),sha256=sha(path),join_path=entry['source'],join_sha256=sha(join),n=len(a['y']),class_counts=np.bincount(a['y'],minlength=13).tolist())
 cascade=read(HERE/'cascade/protocol.json');thresholds={};bindings={}
 for j in jobs:
  a,b=known(j,'existing_validation');assert len(a['y'])==3933;bindings[j['id']]=b;m=margin(a['logits']);thresholds[j['id']]=[]
  for cov,q in [(90,.10),(95,.05)]:
   t=float(np.quantile(m,q,method='linear'));thresholds[j['id']].append(dict(nominal_coverage=cov,quantile=q,threshold=t,validation_accepted=int((m>t).sum()),validation_actual_coverage=float((m>t).mean())))
  if j['variant']!='teacher':assert next(r for r in cascade['thresholds'][j['id']] if r['budget']==.2)['threshold']==float(np.quantile(m,.2,method='linear'))
 dump(OUT/'protocol.json',dict(created_utc=e.utc(),jobs=jobs,thresholds=thresholds,unknown_classes=u['classes'],unknown_codes=u['codes'],known_codes=k['codes'],sources=sources,validation_bindings=bindings,cascade_protocol_sha256=sha(HERE/'cascade/protocol.json'),cascade_gate={j['id']:next(r for r in cascade['thresholds'][j['id']] if r['budget']==.2) for j in jobs if j['variant']!='teacher'},source_manifest_sha256=sha(DIAG/'manifest.json'),source_metadata_sha256=sha(DIAG/'meta.npy'),source_protocol_sha256=sha(SRC/'protocol.json'),code_sha256=sha(Path(__file__)),rule='Accept iff raw top2 logit margin > fixed validation linear quantile; <= rejects. Cascade defers iff student margin <= frozen E5 validation q20; uses route model own rejection threshold.',selection='Known 3933 validation logits only, no new labels or unknown inference used to select thresholds',scope='13 services label-unknown to Google20 head, NOT proven unseen during public pretraining. Historically inspected retrospective probe. No pooled known/unknown metric; deployment unknown base rate unspecified.',overlap='Diagnose source ID/canonical exact PPI overlap; never remove unknown records',training_steps=0,latency_claim=False))
 print('FROZEN',sha(OUT/'protocol.json'),flush=True)

def protocol():
 p=read(OUT/'protocol.json');assert p['code_sha256']==sha(Path(__file__));assert p['cascade_protocol_sha256']==sha(HERE/'cascade/protocol.json')
 for j in p['jobs']:assert sha(ROOT/j['checkpoint_path'])==j['checkpoint_sha256']
 for x in p['sources'].values():assert sha(ROOT/x['path'])==x['sha256']
 return p

@torch.inference_mode()
def infer():
 p=protocol();checks=[]
 for month,source in p['sources'].items():
  a=load(ROOT/source['path'],['X','id','y']);x=a['X'];assert x.shape==(source['n'],3,30) and np.isfinite(x).all()
  for j in p['jobs']:
   folder=OUT/'logits'/j['id'];target=folder/(month+'.npz');metadata=target.with_suffix('.json')
   model=e.make_model(20,j['variant'],j['seed']).eval();cp=torch.load(ROOT/j['checkpoint_path'],map_location='cpu',weights_only=True);model.load_state_dict(cp['model'],strict=True)
   if target.exists():
    b=load(target);m=read(metadata);assert sha(target)==m['logits_sha256'] and m['checkpoint_sha256']==j['checkpoint_sha256'] and m['input_sha256']==source['sha256']
   else:
    z=np.empty((len(x),20),np.float32)
    for i in range(0,len(x),512):z[i:i+512]=model(torch.tensor(x[i:i+512],dtype=torch.float32)).numpy()
    assert np.isfinite(z).all();folder.mkdir(parents=True,exist_ok=True);np.savez_compressed(target,id=a['id'],y=a['y'],logits=z);b=dict(id=a['id'],y=a['y'],logits=z)
    dump(metadata,dict(created_utc=e.utc(),job=j['id'],input_sha256=source['sha256'],checkpoint_sha256=j['checkpoint_sha256'],logits_sha256=sha(target),protocol_sha256=sha(OUT/'protocol.json'),code_sha256=sha(Path(__file__)),model_code_sha256=sha(e.Q1/'models.py'),student_code_sha256=sha(e.Q1/'student_base.py'),threads=2,nnpack=False,device='cpu',torch=str(torch.__version__),batch_size=512))
   assert np.array_equal(a['id'],b['id']) and np.array_equal(a['y'],b['y']) and np.isfinite(b['logits']).all()
   ix=np.linspace(0,len(x)-1,32,dtype=int);replay=model(torch.tensor(x[ix],dtype=torch.float32)).numpy();err=float(np.max(np.abs(replay-b['logits'][ix])))
   assert np.allclose(replay,b['logits'][ix],atol=2e-4,rtol=1e-5);assert np.array_equal(replay.argmax(1),b['logits'][ix].argmax(1))
   checks.append(dict(job=j['id'],month=month,rows=len(x),replay_rows=32,max_logit_error=err));print('INFERRED',month,j['id'],flush=True)
 dump(OUT/'inference_verification.json',dict(passed=True,checks=checks,checkpoint_hashes_verified=True))

def rowhash(x):
 a=np.ascontiguousarray(x,dtype=np.int32).reshape(len(x),-1)
 return np.array([hashlib.blake2b(r.tobytes(),digest_size=16).digest() for r in a],dtype='V16')
def overlap():
 p=protocol();refs={};q1=ROOT/'experiments/2026-11-02_q1_teacher_kd'
 for name,path in [('validation',q1/'inputs/google_only20_validation.npz')]+[(f'train_s{s}',HERE/f'e3_inputs/train_q1_s{s}.npz') for s in [301,302]]+[(m,SRC/'evaluation_inputs'/f'google_only20_{m}.npz') for m in ['202504','202505']]:
  a=load(path,['X','id','y']);refs[name]=(a,rowhash(a['X']))
  if name.startswith('train'):
   s=int(name[-3:]);j=next(j for j in p['jobs'] if j['variant']=='teacher' and j['seed']==s);cp=torch.load(ROOT/j['checkpoint_path'],map_location='cpu',weights_only=True)
   for key,k in [('training_id_sha256','id'),('training_ppi_sha256','X'),('training_y_sha256','y')]:assert cp['meta'][key]==array_sha(a[k])
 results=[]
 for month,source in p['sources'].items():
  a=load(ROOT/source['path'],['X','id']);h=rowhash(a['X'])
  for name,(b,hb) in refs.items():
   order=np.argsort(hb);pos=np.searchsorted(hb[order],h);valid=pos<len(hb);hit=np.flatnonzero(valid & (hb[order][np.minimum(pos,len(hb)-1)]==h))
   # Digest candidates are verified by all 90 canonical numeric fields.
   exact=np.all(a['X'][hit].astype(np.int32)==b['X'][order[pos[hit]]].astype(np.int32),axis=(1,2));assert exact.all(),'Hash collision requires full group handling'
   results.append(dict(month=month,reference=name,unknown_rows=len(a['id']),source_id_overlap_rows=int(np.isin(a['id'],b['id']).sum()),canonical_exact_ppi_overlap_rows=len(hit),excluded_rows=0))
 csvwrite(OUT/'overlap.csv',results);print('OVERLAP_DONE',flush=True)

def evaluate():
 p=protocol();summary=[];classrows=[];distribution=[];diag=[];bindings={}
 for month,src in p['sources'].items():
  data={}
  for j in p['jobs']:
   a,b=known(j,month);bindings[j['id']+'/'+month]=b;target=OUT/'logits'/j['id']/(month+'.npz');mm=read(target.with_suffix('.json'));assert sha(target)==mm['logits_sha256'];u=load(target)
   data[j['id']]={'known':a,'unknown':u}
  for j in p['jobs']:
   policies=['single']+(['cascade20'] if j['variant']!='teacher' else [])
   tj=next(t for t in p['jobs'] if t['variant']=='teacher' and t['seed']==j['seed'])
   for th in p['thresholds'][j['id']]:
    cov=th['nominal_coverage'];tt=next(t['threshold'] for t in p['thresholds'][tj['id']] if t['nominal_coverage']==cov)
    for policy in policies:
     result=dict(job=j['id'],variant=j['variant'],seed=j['seed'],month=month,policy=policy,nominal_validation_coverage=cov)
     for population in ['known','unknown']:
      a=data[j['id']][population];y=a['y'];z=a['logits'];sp=z.argmax(1);sm=margin(z);sa=sm>th['threshold'];gate=np.zeros(len(y),bool);pred=sp.copy();accept=sa.copy()
      if policy=='cascade20':
       t=data[tj['id']][population];assert np.array_equal(t['id'],a['id']) and np.array_equal(t['y'],y)
       gate=sm<=p['cascade_gate'][j['id']]['threshold'];tp=t['logits'].argmax(1);ta=margin(t['logits'])>tt;pred[gate]=tp[gate];accept[gate]=ta[gate]
       d=dict(**result,population=population,n=len(y),deferred=int(gate.sum()),defer_rate=float(gate.mean()),routed_new_accept=int((gate&~sa&ta).sum()),routed_new_reject=int((gate&sa&~ta).sum()),routed_accept_unchanged=int((gate&sa&ta).sum()),routed_reject_unchanged=int((gate&~sa&~ta).sum()))
       if population=='known':d.update(label_rescue=int((gate&(sp!=y)&(tp==y)).sum()),label_harm=int((gate&(sp==y)&(tp!=y)).sum()),accepted_correct_gain=int((accept&(pred==y)&~(sa&(sp==y))).sum()),accepted_correct_loss=int((sa&(sp==y)&~(accept&(pred==y))).sum()))
       diag.append(d)
      C=20 if population=='known' else 13;support=np.bincount(y,minlength=C);acc=np.bincount(y[accept],minlength=C)
      assert int(support.sum())==len(y) and int(acc.sum())==int(accept.sum())
      result[population+'_n']=len(y);result[population+'_accepted']=int(accept.sum());result[population+'_acceptance_rate']=float(accept.mean());result[population+'_equal_class_acceptance']=float((acc/support).mean())
      if population=='known':
       corr=accept&(pred==y);correct=np.bincount(y[corr],minlength=C);result.update(known_correct_accepted=int(corr.sum()),known_accepted_accuracy=float(corr.sum()/max(accept.sum(),1)),known_correct_fraction_all=float(corr.mean()),known_closedset_correct=int((pred==y).sum()))
       cm=np.bincount(y*21+np.where(accept,pred,20),minlength=420).reshape(20,21);assert cm[:,:20].sum()==accept.sum() and np.diag(cm[:,:20]).sum()==corr.sum()
      else:
       correct=np.zeros(C,int);cm=np.bincount(y[accept]*20+pred[accept],minlength=260).reshape(13,20);assert cm.sum()==accept.sum() and np.array_equal(cm.sum(1),acc)
       for c in range(13):
        for k in range(20):distribution.append(dict(**result,unknown_service=p['unknown_classes'][c],predicted_google=p['jobs'][0]['classes'][k],accepted_false_flows=int(cm[c,k])))
      names=p['jobs'][0]['classes'] if population=='known' else p['unknown_classes']
      for c,name in enumerate(names):classrows.append(dict(**{k:result[k] for k in ['job','variant','seed','month','policy','nominal_validation_coverage']},population=population,service=name,support=int(support[c]),accepted=int(acc[c]),rejected=int(support[c]-acc[c]),acceptance_rate=float(acc[c]/support[c]),correct_accepted=int(correct[c])))
     summary.append(result)
 csvwrite(OUT/'results.csv',summary);dump(OUT/'results.json',summary);csvwrite(OUT/'class_results.csv',classrows)
 # Consistent fields: known-only diagnostic counters are blank for unknown population.
 keys=list(dict.fromkeys(k for r in diag for k in r));csvwrite(OUT/'cascade_changes.csv',[{k:r.get(k,'') for k in keys} for r in diag]);csvwrite(OUT/'unknown_google_distribution.csv',distribution)
 dump(OUT/'verification.json',dict(passed=True,created_utc=e.utc(),policies=len(summary),known_cache_bindings=bindings,inference=read(OUT/'inference_verification.json'),independent_denominators='Class support/accepted sums and independent known reject confusion / unknown 13x20 accepted confusion agree exactly.',protocol_sha256=sha(OUT/'protocol.json'),results_sha256=sha(OUT/'results.json'),training_steps=0))
 report(p,summary,classrows,diag)

def report(p,rows,classes,diag):
 lines=['# E10: 최신 Q1 모델·cascade의 미등록 서비스 거절 한계','', '새 학습·OE·문턱 탐색·GPU 사용 없이 고정 모델6개를 진단했다. 3933개 기존 Google20 검증 logits의 raw top2 margin q10/q5를 먼저 동결해 명목 coverage90/95%를 만들었다. 수락 조건은 margin>threshold이며 quantile은 E5와 같은 linear 방식이다. April/May 및 unknown 라벨은 평가에만 사용했다.','', '13개 서비스는 이 Google20 출력 head의 **label-unknown**이다. public 사전학습에서 보지 못한 OOD라는 뜻이 아니다. 원본 service code→이름과 evaluation join→source metadata의 ID/앱/월을 모두 대조했고 두 라벨 집합은 겹치지 않는다. 기존 unknown 거절 실패 이력을 대체하는 새 블라인드 검증이 아니라 최신 모델/cascade 범위의 후향 한계 진단이다.','', '아래는 두 달×두 seed의 지표 평균이며 단위는 %. known과 unknown을 임의 비율로 섞은 accuracy/F1은 만들지 않았다. accepted accuracy는 거절된 known을 제외한다.','', '| 모델 | 정책 | 명목 검증 coverage | 실제 known coverage | known accepted accuracy | 전체 known 중 정답수락 | unknown 오수락(flow) | unknown 오수락(13class균등) |','|---|---|---:|---:|---:|---:|---:|---:|']
 agg=[]
 for v in ['teacher','student_ce','student_kd']:
  for pol in ['single']+(['cascade20'] if v!='teacher' else []):
   for cov in [90,95]:
    rr=[r for r in rows if r['variant']==v and r['policy']==pol and r['nominal_validation_coverage']==cov];keys=['known_acceptance_rate','known_accepted_accuracy','known_correct_fraction_all','unknown_acceptance_rate','unknown_equal_class_acceptance'];a={k:float(np.mean([r[k] for r in rr])) for k in keys};agg.append(dict(variant=v,policy=pol,coverage=cov,**a));lines.append('| '+v+' | '+pol+' | '+str(cov)+' | '+' | '.join(f'{a[k]*100:.2f}' for k in keys)+' |')
 csvwrite(OUT/'aggregate.csv',agg)
 lines+=['','cascade20은 E5의 **기존 검증20% deferral threshold**를 그대로 사용한다. 학생 경로는 학생 거절문턱, 교사 경로는 교사 거절문턱을 적용한다. 따라서 전체 known90/95% coverage를 보장하지 않는다. teacher를 호출하는 unknown 비율과 기존 학생 거절→교사 수락/학생 수락→교사 거절 건수는 `cascade_changes.csv`에 각각 있다.','', '## 문턱과 범위','', '- unknown 서비스: '+', '.join(p['unknown_classes'])+'.','- 원 unknown 모집단: April '+str(p['sources']['202504']['n'])+', May '+str(p['sources']['202505']['n'])+'행. ID/PPI overlap을 진단했지만 어떠한 unknown도 사후 제외하지 않았다.','- `results.csv`는 월·seed별 known 전체행/수락행/수락정답수와 unknown 오수락 분모를 보존한다. `class_results.csv`는 known20/unknown13의 클래스별 support·reject·오수락을 보존한다. `unknown_google_distribution.csv`는 오수락이 향하는 Google20 라벨 분포다.','- `overlap.csv`는 unknown과 Q1선택학습301/302·기존validation·두 known평가월의 sourceID/정확 canonical PPI 일치를 기록한다. 해시 후보는90개 입력값으로 재확인했다.','- known logits/checkpoint/source SHA를 검증했고 신규 unknown logits는 유한값이며 모델별·월별32행 재추론으로 확인했다. 클래스별 분모 및 독립 confusion으로 수락/정답 수를 재계산했다.','- CPU2threads, NNPACK 실제 off; 다른 CPU 작업과 공존하므로 처리시간/latency의 성능 주장은 없다.','', '## 산출물','', '`protocol.json`(먼저 동결), `logits/*/*.npz/json`, `results.csv/json`, `aggregate.csv`, `class_results.csv`, `unknown_google_distribution.csv`, `cascade_changes.csv`, `overlap.csv`, `inference_verification.json`, `verification.json`.','', '재현: `open_set_probe.py freeze` → `infer` → `overlap` → `evaluate`. 이 결과를 보고 threshold를 다시 골라 같은 월의 확증 성능으로 제시하지 않는다.']
 REPORT.write_text('\n'.join(lines)+'\n');print('REPORT',REPORT,flush=True)

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['freeze','infer','overlap','evaluate']);args=parser.parse_args();e.configure();assert not torch._C._get_nnpack_enabled()
 globals()[args.stage]()

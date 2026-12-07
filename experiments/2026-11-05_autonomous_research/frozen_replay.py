"""E4R fixed-budget old/recent support replay with a predeclared two-dev gate.

No new labels, backbone updates, linear heads, GPU or future-score selection.
The hypothesis follows E4's inspected results; all future readouts are exploratory.
"""
from pathlib import Path
from datetime import datetime,timezone
from collections import defaultdict
import argparse,json,time,math,sys
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from frozen_update import Representation,nearest,metrics,sha,dump,load,save_npz,csvsave
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];OUT=HERE/'frozen_replay';E4=HERE/'frozen_update'
RATIOS=[0.,.25,.5,.75,1.];SEEDS=[401,402]

def keys(x):return np.ascontiguousarray(x,dtype='<i4').reshape(len(x),90).view('V360').ravel()
def tag(r):return f'r{int(round(r*100)):03d}'
def resolve(spec):return (HERE if spec.get('source_root','HERE')=='HERE'else ROOT)/spec['source']
def freeze():
 OUT.mkdir(exist_ok=True);e4=read(E4/'protocol.json');dm=read(HERE/'inputs/manifest.json');q1=ROOT/'experiments/2026-11-02_q1_teacher_kd/inputs/google_only20_validation.npz'
 frozen=dict(classes=e4['classes'],seeds=SEEDS,ratios=RATIOS,encoder=e4['encoder'],e4_protocol_sha256=sha(E4/'protocol.json'),e4_verification_sha256=sha(E4/'verification.json'),
  support_sources={k:v for k,v in e4['support'].items()if '_january_'in k or '_march_'in k},
  populations=dict(february_validation=dict(source=str(q1.relative_to(ROOT)),source_sha256=sha(q1),source_root='ROOT'),**e4['populations']),
  support_policy=dict(total_rows=3847,class_counts=dm['e2']['class_counts'],recent_rounding='floor(r*n_c+0.5)',nested_sampling='Independent Jan/March permutation per class: SeedSequence(seed,class_index,20261105,0_or1). Take first n_c-k January and first k March; increase r nests March support and removes January support.',tie='Source-ID ascending final support; first max cosine neighbor.',
    conflicts='Audit complete Jan+March source pools for exact PPI duplicates and cross-label conflicts before execution. If present, stop before any gate/readout and issue a new deterministic replacement protocol. Actual audit found none.'),
  gate=dict(populations=['february_validation','march_late_validation'],metric='uniform_macro_f1',eligibility='March validation F1 >= all-March validation F1 -0.02',loss_limit=.02,select='Among eligible ratios maximize February validation F1; exact-score tie prefers higher recent fraction.',seed_specific=True,fallback='r=1 is always eligible',future_scores_used=False),
  readout=dict(populations=['202501','202504','202505'],report_all_ratios=True,selection='Only the frozen two-development gate; all fixed ratios reported. Existing future outcomes generated this hypothesis, so this is exploratory, not blind confirmation.'),
  execution=dict(device='cpu',torch_threads=2,interop_threads=1,nnpack_enabled=torch._C._get_nnpack_enabled(),query_batch=512,encoder_updates=0,new_heads=0,new_labels=0),
  code_sha256=sha(Path(__file__)),created_from='E4 observed March-vs-January retention/recency tradeoff; new replay hypothesis.',
  limitations=['Twenty known services, same shared3847 support labels; extra labels were used for original period curation and validation.',
   'Two development sets are reused from prior work, not new independent model-selection evidence.',
   'January/April/May already inspected; all curves and gated readout are post-hoc exploratory.',
   'January and March supports were curated as of their own label periods. This is not time alone isolated.',
   'Support ratios rounded within each class, so actual global recent fraction differs slightly for47Hangouts.',
   'Gate protects only March development relative to r=1, not a universal future guarantee. February is a proxy for retention, not selected on January test.'])
 pp=OUT/'protocol.json'
 if pp.exists():
  p=read(pp)
  for k,v in frozen.items():assert p[k]==v,('protocol_changed',k)
  return p
 p=dict(created_utc=datetime.now(timezone.utc).isoformat(),state='frozen_before_execution',**frozen);dump(pp,p);return p

def read(p):return json.loads(Path(p).read_text())
def source(name,spec,include_x=False):
 path=resolve(spec);expected=spec.get('source_sha256',spec.get('sha256'));assert sha(path)==expected,(name,'source_changed')
 return load(path,['id','y','X']if include_x else ['id','y'])
def existing_features(name,source_spec,p):
 meta=read(E4/f'features/{name}.json');fp=E4/f'features/{name}.npy'
 assert meta['source_sha256']==source_spec['sha256']and meta['encoder_sha256']==p['encoder']['sha256']and sha(fp)==meta['feature_sha256']
 return np.load(fp,mmap_mode='r')
def feb_features(spec,p):
 d=source('february_validation',spec,True);fp=OUT/'february_features.npy';mp=OUT/'february_features.json';identity=dict(source_sha256=spec['source_sha256'],encoder_sha256=p['encoder']['sha256'],dimension=448)
 if mp.exists():
  m=read(mp)
  for k,v in identity.items():assert m[k]==v
  assert sha(fp)==m['sha256'];return np.load(fp,mmap_mode='r'),d
 rep=Representation('google_only20',401,'public448','cpu');assert rep.metadata['sha256']==p['encoder']['sha256'];start=time.perf_counter()
 f=np.concatenate([rep(d['X'][i:i+256]).numpy()for i in range(0,len(d['y']),256)])
 assert f.shape==(len(d['y']),448)and np.isfinite(f).all()and np.allclose(np.linalg.norm(f,axis=1),1,atol=1e-5)
 np.save(fp,f);dump(mp,dict(**identity,sha256=sha(fp),rows=len(f),encoding_seconds=time.perf_counter()-start,nnpack_enabled=torch._C._get_nnpack_enabled()));rep.close();return np.load(fp,mmap_mode='r'),d

def build_banks(p,dev):
 banks={};audit=[]
 for seed in SEEDS:
  src={};feat={}
  for period in ['january','march']:
   name=f'e2_{period}_s{seed}';spec=p['support_sources'][name];src[period]=source(name,spec,True);feat[period]=existing_features(name,spec,p)
  xx=np.concatenate([src['january']['X'],src['march']['X']]);yy=np.concatenate([src['january']['y'],src['march']['y']]);ii=np.concatenate([src['january']['id'],src['march']['id']])
  uk,inv,cnt=np.unique(keys(xx),return_inverse=True,return_counts=True);lo=np.full(len(uk),99);hi=np.full(len(uk),-1);np.minimum.at(lo,inv,yy);np.maximum.at(hi,inv,yy)
  duplicate_groups=int((cnt>1).sum());conflicting_groups=int((lo!=hi).sum())
  assert duplicate_groups==conflicting_groups==0,'Need a replacement protocol before execution'
  check=dict(seed=seed,source_union_rows=len(ii),exact_duplicate_groups=duplicate_groups,cross_label_conflicting_groups=conflicting_groups,development_overlaps={})
  for name,d in dev.items():
   id_overlap=len(np.intersect1d(ii,d['id']));ppi_overlap=len(np.intersect1d(keys(xx),keys(d['X'])));assert id_overlap==ppi_overlap==0,(name,seed,id_overlap,ppi_overlap)
   check['development_overlaps'][name]=dict(id=0,ppi=0)
  audit.append(check)
  perms={}
  for c in range(20):
   for branch,period in enumerate(['january','march']):
    ix=np.flatnonzero(src[period]['y']==c);perms[period,c]=np.random.default_rng(np.random.SeedSequence([seed,c,20261105,branch])).permutation(ix)
  prior_march=set();prior_jan=set(src['january']['id'].tolist())
  for ratio in RATIOS:
   ji=[];mi=[];recent_counts=[]
   for c,n in enumerate(p['support_policy']['class_counts']):
    k=int(math.floor(ratio*n+.5));recent_counts.append(k);ji.extend(perms['january',c][:n-k]);mi.extend(perms['march',c][:k])
   ji=np.asarray(ji,dtype='i8');mi=np.asarray(mi,dtype='i8');jids=src['january']['id'][ji];mids=src['march']['id'][mi]
   assert prior_march<=set(mids.tolist())and set(jids.tolist())<=prior_jan;prior_march=set(mids.tolist());prior_jan=set(jids.tolist())
   ids=np.concatenate([jids,mids]);y=np.concatenate([src['january']['y'][ji],src['march']['y'][mi]]);ff=np.concatenate([feat['january'][ji],feat['march'][mi]])
   order=np.argsort(ids,kind='stable');ids,y,ff=ids[order],y[order],ff[order]
   assert len(ids)==3847 and np.bincount(y,minlength=20).tolist()==p['support_policy']['class_counts']
   name=f's{seed}_{tag(ratio)}';file=OUT/'supports'/f'{name}.npz';save_npz(file,id=ids,y=y,january_source_rows=ji,march_source_rows=mi,recent_counts=np.asarray(recent_counts,dtype='i8'))
   banks[name]=dict(name=name,seed=seed,ratio=ratio,features=torch.tensor(np.array(ff,copy=True)),id=ids,y=y,recent_counts=recent_counts,actual_recent_fraction=len(mi)/3847,support_file=str(file.relative_to(OUT)),support_sha256=sha(file))
 dump(OUT/'support_audit.json',dict(protocol_sha256=sha(OUT/'protocol.json'),records=audit,banks={n:{k:v for k,v in b.items()if k not in ['features','id','y']}for n,b in banks.items()},all_counts_equal=True,nested_membership=True,no_replacements_needed=True))
 return banks

def evaluate(pop,features,d,banks,p):
 rows=[]
 for name,b in banks.items():
  destination=OUT/'predictions'/name/pop;mp=destination/'metrics.json';pp=destination/'predictions.npz'
  ident=dict(bank=name,seed=b['seed'],ratio=b['ratio'],actual_recent_fraction=b['actual_recent_fraction'],population=pop,protocol_sha256=sha(OUT/'protocol.json'),support_sha256=b['support_sha256'])
  if mp.exists():
   r=read(mp)
   for k,v in ident.items():assert r[k]==v
   assert sha(pp)==r['predictions_sha256'];rows.append(r);continue
  old_record=None
  if b['ratio']in[0.,1.]and pop!='february_validation':
   period='january'if b['ratio']==0.else'march';old=E4/f'predictions/e2_{period}_s{b["seed"]}/{pop}/1nn'
   previous=load(old/'predictions.npz');old_record=read(old/'metrics.json');assert sha(old/'predictions.npz')==old_record['predictions_sha256'];assert np.array_equal(previous['id'],d['id'])and np.array_equal(previous['y'],d['y'])
   pred=previous['predicted_label'];neighbors=previous['nearest_support_id'];seconds=0.;reuse=True
  else:
   start=time.perf_counter();pred=[];neighbors=[]
   for i in range(0,len(d['y']),512):
    q=torch.tensor(np.array(features[i:i+512],copy=True));idx,_=nearest(q,b['features'],False);j=idx.numpy();pred.append(b['y'][j]);neighbors.append(b['id'][j])
   pred=np.concatenate(pred);neighbors=np.concatenate(neighbors);seconds=time.perf_counter()-start;reuse=False
  # Strict label lookup verifies replay-bank provenance even for reused extrema.
  jj=np.searchsorted(b['id'],neighbors);assert np.array_equal(b['id'][jj],neighbors)and np.array_equal(b['y'][jj],pred)
  save_npz(pp,id=d['id'],y=d['y'],predicted_label=pred,nearest_support_id=neighbors)
  r=dict(**ident,**metrics(d['y'],pred,20),query_seconds=seconds,reused_e4_extreme=reuse,predictions_sha256=sha(pp));dump(mp,r);rows.append(r)
  print(json.dumps(dict(stage='readout',bank=name,population=pop,uniform_f1=r['uniform_macro_f1'],natural_f1=r['macro_f1'],reused_e4=reuse)),flush=True)
 return rows

def select(dev_rows,p):
 choices=[]
 for seed in SEEDS:
  march={r['ratio']:r for r in dev_rows if r['seed']==seed and r['population']=='march_late_validation'}
  feb={r['ratio']:r for r in dev_rows if r['seed']==seed and r['population']=='february_validation'}
  full=march[1.]['uniform_macro_f1'];eligible=[r for r in RATIOS if march[r]['uniform_macro_f1']>=full-.02-1e-12]
  best=max(eligible,key=lambda r:(feb[r]['uniform_macro_f1'],r))
  choices.append(dict(seed=seed,selected_ratio=best,all_march_uniform_f1=full,march_uniform_f1=march[best]['uniform_macro_f1'],march_loss_pp=100*(full-march[best]['uniform_macro_f1']),february_uniform_f1=feb[best]['uniform_macro_f1'],eligible_ratios=eligible,exact_tie_policy='higher_recent_fraction'))
 r=dict(created_utc=datetime.now(timezone.utc).isoformat(),protocol_sha256=sha(OUT/'protocol.json'),state='selected_before_current_future_readout',gate=p['gate'],records=choices,development_metric_files=[str((OUT/'predictions'/r['bank']/r['population']/'metrics.json').relative_to(OUT))for r in dev_rows])
 path=OUT/'selection.json'
 if path.exists():
  old=read(path)
  for k in ['protocol_sha256','records','gate']:assert old[k]==r[k]
 else:dump(path,r)
 return choices

def finish(p,records,chosen):
 flat=[{k:r[k]for k in ['bank','seed','ratio','actual_recent_fraction','population','n','uniform_macro_f1','macro_f1','accuracy','balanced_accuracy','query_seconds','reused_e4_extreme']}for r in records];csvsave(OUT/'results.csv',flat)
 groups=defaultdict(list)
 for r in records:groups[r['ratio'],r['population']].append(r)
 agg=[]
 for (ratio,pop),a in groups.items():
  row=dict(ratio=ratio,population=pop,n=a[0]['n'])
  for m in ['uniform_macro_f1','macro_f1','accuracy','balanced_accuracy']:
   v=np.asarray([r[m]for r in a]);row[m+'_mean']=float(v.mean());row[m+'_sd']=float(v.std(ddof=1))
  agg.append(row)
 csvsave(OUT/'aggregate_results.csv',agg)
 selected=[]
 for c in chosen:selected.extend([r for r in records if r['seed']==c['seed']and r['ratio']==c['selected_ratio']])
 summary=dict(state='completed',protocol_sha256=sha(OUT/'protocol.json'),selection_sha256=sha(OUT/'selection.json'),records=records,aggregates=agg,chosen=chosen,selected_readout=selected,elapsed_seconds=time.perf_counter()-START)
 dump(OUT/'summary.json',summary);dump(OUT/'status.json',dict(state='completed',evaluations=len(records),selected_ratios={str(c['seed']):c['selected_ratio']for c in chosen},elapsed_seconds=summary['elapsed_seconds']))
 lookup={(r['ratio'],r['population']):r for r in agg};lines=['# 동결 표현의 과거·최근 지원 목록 혼합','',
 'E4에서3월 지원은 미래 성능이 높았지만1월 보존 성능이 낮아진 결과를 본 뒤 시작한 후향 실험이다. 새 blind confirmation이 아니다. 공개448D encoder·cosine1NN을 그대로 사용하고 기존 January/March 지원의3847개 고정 예산을 혼합했다. 새 라벨·새 head·GPU 학습은 없다.','',
 '## 고정 비율 곡선','',
 '두seed 평균 uniform Macro-F1(%). 두seed는 평가행을 공유하며 표준편차는 신뢰구간이 아니다. 자연 F1·Accuracy·서비스 혼동행렬은 results.csv/summary.json에 함께 있다.','',
 '| 최근 지원 비율 | 2월 검증 | 3월말 검증 | 1월 보존 평가 | 4월 평가 | 5월 평가 |','| --- | ---: | ---: | ---: | ---: | ---: |']
 for ratio in RATIOS:lines.append('| '+' | '.join([str(ratio)]+[f"{100*lookup[ratio,pop]['uniform_macro_f1_mean']:.2f}"for pop in ['february_validation','march_late_validation','202501','202504','202505']])+' |')
 lines+=['','## 사전 고정한 개발 게이트','',
 '각seed에서3월말 uniform F1이100%최근 지원 대비2%p 이내인 비율만 허용하고, 그중2월 uniform F1이 가장 높은 비율을 선택한다. 정확히 동률이면 최근 비중이 큰 비율을 고른다. January/April/May 점수는 선택에 쓰지 않았다. 선택JSON을 이번 future 곡선 계산 전에 저장했다.','',
 '| seed | 선택한 최근 비율 | 허용 비율 | 3월말 손실(%p) | 2월 F1(%) |','| --- | ---: | --- | ---: | ---: |']
 for c in chosen:lines.append(f"| {c['seed']} | {c['selected_ratio']} | {c['eligible_ratios']} | {c['march_loss_pp']:.2f} | {100*c['february_uniform_f1']:.2f} |")
 lines+=['','## 구성과 한계','',
 '- 각클래스 최근개수는floor(r×n+0.5), 나머지는1월이다. Hangouts47, 나머지19서비스200개를 유지했다. 클래스별 고정permutation prefix를 사용해 중간 비율의 최근 지원은 중첩되고 과거 지원은 줄어든다.',
 '- 두seed의 Jan+March 원본지원 합집합에서 정확 PPI중복과 교차라벨충돌은0이었다. replacement가 필요하지 않았다. 기존2월 검증3933행과3월말 검증55089행에 대해 ID/PPI교차0을 확인했다.',
 '- r=0/1의 지원목록은 E4와 동일하며 기존 고정 예측을SHA·ID·라벨 확인 후 재사용했다. 새로 추출한 것은2월 공개encoder feature3933개뿐이다.',
 '- 게이트는 개발셋의 손실만 제한하며 미래 성능을 보장하지 않는다. 2월은 보존의 개발 proxy이며1월 평가를 보고 최적비율을 고르지 않았다.',
 '- 기존 전수정제·개발라벨 및 공개사전학습 정보가 있으므로3847개 총라벨정보만으로 가능하다는 주장을 하지 않는다.',
 '- 비율곡선으로 보존과 갱신의 절충을 관측할 수 있지만 새로운 네트워크·시점의 독립 일반화는 검증하지 않았다.','',
 '재현: frozen_replay/protocol.json, support_audit.json, selection.json, results.csv, aggregate_results.csv, summary.json.']
 (ROOT/'reports/2026-11-05_autonomous_research/frozen_replay.md').write_text('\n'.join(lines)+'\n')
 print(json.dumps(dict(stage='completed',evaluations=len(records),chosen=chosen,elapsed_seconds=summary['elapsed_seconds'])),flush=True)

def main(p):
 # Encode February only; all other exact input/model caches come from completed E4.
 feb,d=feb_features(p['populations']['february_validation'],p);march=source('march_late_validation',p['populations']['march_late_validation'],True)
 banks=build_banks(p,{'february_validation':d,'march_late_validation':march});rows=[]
 rows+=evaluate('february_validation',feb,d,banks,p)
 spec=p['populations']['march_late_validation'];fm=existing_features('query_march_late_validation',spec,p);rows+=evaluate('march_late_validation',fm,march,banks,p)
 chosen=select(rows,p)
 for pop in ['202501','202504','202505']:
  spec=p['populations'][pop];data=source(pop,spec);features=existing_features('query_'+pop,spec,p);rows+=evaluate(pop,features,data,banks,p)
 finish(p,rows,chosen)

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--freeze-only',action='store_true');args=parser.parse_args();START=time.perf_counter();torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.backends.nnpack.set_flags(False);assert torch._C._get_nnpack_enabled()is False
 with threadpool_limits(limits=2):
  p=freeze()
  if not args.freeze_only:
   with torch.inference_mode():main(p)

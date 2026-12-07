"""PPI-only pattern audit: all33 final services, Jan/Feb/Apr/May.
Within-service exact30PPI dedup is descriptive, not a new train/test split.
No model fits, no SNI/full-flow features. Fixed rule catalog is exploratory.
"""
from pathlib import Path
import csv,json,time
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];OUT=HERE/'ppi_patterns';OUT.mkdir(exist_ok=True)
MONTHS=['202501','202502','202504','202505']
FEATURES=['length','span_ms','size_mean','reverse_fraction','reverse_bytes_fraction','small_fraction','large_fraction',
 'forward_large_count','reverse_large_count','max_forward_run','max_reverse_run','switches','zero_gap_fraction','max_gap_ms',
 'gaps_ge1000','first_reverse_position','first_reverse_size','first_reverse_run','first_size','first_size_repeat_fraction',
 'after10_forward_large','after10_reverse_large','after10_small_fraction','forward_medium_count','reverse_medium_count',
 'max_reverse_large_run','max_forward_large_run','positive_gap_median_ms']
RULES=[('short_le10','有効10パケット以下'),('short_ge80large','短く大きい'),('reverse_ge65','逆方向65%以上'),('forward_ge60','正方向60%以上'),
 ('reverse_run_ge8','逆方向8連続以上'),('forward_run_ge8','正方向8連続以上'),('reverse_large_run_ge6','逆方向大6連続以上'),('forward_large_run_ge6','正方向大6連続以上'),
 ('small_ge60','小60%以上'),('large_ge60','大60%以上'),('switch_ge12','12回以上転換'),('switch_le4','4回以下転換'),('zero_gap_ge70','0ms70%以上'),('zero_gap_le20','0ms20%以下'),
 ('gap_ge1000','1秒以上間隔'),('first1200','先頭1200'),('first1250','先頭1250'),('first1252','先頭1252'),('first1350','先頭1350'),
 ('firstsize_repeat_ge50','先頭サイズ半数以上'),('response1large','逆方向最初の連続区間が1個かつ大'),('response_ge4','逆方向最初の連続区間4以上'),
 ('late_forward_ge4large','11以降正方向大4以上'),('late_reverse_ge4large','11以降逆方向大4以上'),('late_ge70small','11以降小70%以上'),
 ('balanced_switch_ge10','正逆均衡で10回以上転換'),('forward_medium_ge3','正方向中3以上'),('reverse_medium_ge3','逆方向中3以上')]
def save(name,rows):
 with(OUT/name).open('w',newline='',encoding='utf-8-sig')as f:
  w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def dump(name,data):(OUT/name).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def divide(a,b):return np.divide(a,b,out=np.zeros_like(a,dtype=float),where=b!=0)
def calc(x):
 ipt,dr,sz=x[:,:,0],x[:,:,1],x[:,:,2];valid=dr!=0;fw=dr==1;rv=dr==-1;n=valid.sum(1);large=(sz>=1000)&valid;small=(sz<=128)&valid;medium=valid&~large&~small
 mx=[]
 for test in [fw,rv,rv&large,fw&large]:
  run=np.zeros(len(x),dtype='i2');best=run.copy()
  for j in range(30):run=np.where(test[:,j],run+1,0);best=np.maximum(best,run)
  mx.append(best)
 pos=rv.argmax(1);has=rv.any(1);firstrev=np.where(has,pos+1,0);ri=np.arange(len(x));frsz=np.where(has,sz[ri,pos],0)
 first_run=np.zeros(len(x),dtype='i2');active=has.copy()
 for offset in range(30):
  j=pos+offset;still=(j<30)&rv[ri,np.minimum(j,29)];active&=still;first_run+=active
 pg=np.where(valid&(ipt>0),ipt,np.nan)
 # Positive-gap median0 explicitly means no positive gap observed.
 positive=np.zeros(len(x));good=np.any(ipt>0,axis=1)
 positive[good]=np.nanmedian(pg[good],axis=1)
 cols=[n,ipt.sum(1),divide(sz.sum(1),n),divide(rv.sum(1),n),divide((sz*rv).sum(1),sz.sum(1)),divide(small.sum(1),n),divide(large.sum(1),n),
 (large&fw).sum(1),(large&rv).sum(1),mx[0],mx[1],((dr[:,1:]!=dr[:,:-1])&valid[:,1:]&valid[:,:-1]).sum(1),divide(((ipt[:,1:]==0)&valid[:,1:]).sum(1),np.maximum(n-1,0)),ipt.max(1),
 ((ipt>=1000)&valid).sum(1),firstrev,frsz,first_run,sz[:,0],divide(((sz==sz[:,0,None])&valid).sum(1),n),
 (fw[:,10:]&large[:,10:]).sum(1),(rv[:,10:]&large[:,10:]).sum(1),divide(small[:,10:].sum(1),valid[:,10:].sum(1)),(fw&medium).sum(1),(rv&medium).sum(1),mx[2],mx[3],positive]
 z=np.column_stack(cols);f={k:z[:,i]for i,k in enumerate(FEATURES)}
 rr=[n<=10,(n<=10)&(f['large_fraction']>=.8),f['reverse_fraction']>=.65,(1-f['reverse_fraction'])>=.6,
 f['max_reverse_run']>=8,f['max_forward_run']>=8,f['max_reverse_large_run']>=6,f['max_forward_large_run']>=6,
 f['small_fraction']>=.6,f['large_fraction']>=.6,f['switches']>=12,f['switches']<=4,f['zero_gap_fraction']>=.7,f['zero_gap_fraction']<=.2,
 f['max_gap_ms']>=1000,f['first_size']==1200,f['first_size']==1250,f['first_size']==1252,f['first_size']==1350,
 f['first_size_repeat_fraction']>=.5,(f['first_reverse_run']==1)&(f['first_reverse_size']>=1000),f['first_reverse_run']>=4,
 f['after10_forward_large']>=4,f['after10_reverse_large']>=4,(n>10)&(f['after10_small_fraction']>=.7),
 (f['reverse_fraction']>=.4)&(f['reverse_fraction']<=.6)&(f['switches']>=10),f['forward_medium_count']>=3,f['reverse_medium_count']>=3]
 assert len(rr)==len(RULES)and np.isfinite(z).all()
 return z,np.column_stack(rr)
def token(x):
 sz=x[:,:,2];dr=x[:,:,1];sizebin=np.where(sz<=128,1,np.where(sz<1000,2,3))
 return (np.where(dr==0,0,np.where(dr>0,0,3)+sizebin)).astype('u1')
def textpattern(t):return ' '.join(['END','+S','+M','+L','-S','-M','-L'][int(i)]for i in t)
def main():
 t0=time.perf_counter();man=json.loads((HERE/'manifest.json').read_text());meta=np.load(HERE/'meta.npy',mmap_mode='r');cache=np.load(HERE/'cache_rows.npy',mmap_mode='r');raw=np.load(ROOT/'experiments/2026-10-28_data_audit/ppi.npy',mmap_mode='r')
 stats=[];rules=[];patterns=[];positions=[];examples=[];support=[]
 for code,s in sorted(man['services'].items(),key=lambda k:k[1]):
  for mo in MONTHS:
   ix=np.flatnonzero((meta['app']==int(code))&(meta['month']==man['months'].index(mo)));x=np.ascontiguousarray(raw[cache[ix]]);n=len(x)
   assert x.shape[1:]==(30,3)and n>0
   keys=x.reshape(n,90).view('V360').ravel();_,ui=np.unique(keys,return_index=True);ui=np.sort(ui)
   z,rule=calc(x);nu=len(ui);support.append(dict(service=s,month=mo,raw_n=n,unique_n=nu))
   for pop,jj in [('raw',np.arange(n)),('unique',ui)]:
    q=np.quantile(z[jj],[.25,.5,.75],axis=0)
    for k,f in enumerate(FEATURES):stats.append(dict(service=s,month=mo,population=pop,n=len(jj),feature=f,q25=float(q[0,k]),median=float(q[1,k]),q75=float(q[2,k]),mean=float(z[jj,k].mean())))
    for k,(name,_)in enumerate(RULES):rules.append(dict(service=s,month=mo,population=pop,n=len(jj),rule=name,count=int(rule[jj,k].sum()),fraction=float(rule[jj,k].mean())))
   tok=token(x);pv,inv,counts=np.unique(tok[ui,:12],axis=0,return_inverse=True,return_counts=True)
   for rank,k in enumerate(np.argsort(-counts)[:3],1):
    v=pv[k];matching=np.all(tok[:,:12]==v,axis=1);pattern=textpattern(v)
    patterns.append(dict(service=s,month=mo,rank=rank,pattern=pattern,raw_count=int(matching.sum()),raw_n=n,raw_fraction=float(matching.mean()),unique_count=int(counts[k]),unique_n=nu,unique_fraction=float(counts[k]/nu)))
    if mo in ['202501','202504']and rank<=2:
     cand=ui[inv==k];rng=np.random.default_rng(20261102+int(code)*100+int(mo[-2:])*10+rank);j=int(rng.choice(cand));ln=int(z[j,0]);packets=x[j,:ln].tolist()
     examples.append(dict(service=s,month=mo,pattern_rank=rank,pattern=pattern,pattern_unique_count=int(counts[k]),unique_n=nu,pattern_raw_count=int(matching.sum()),raw_n=n,source_id=int(meta[ix[j]]['id']),packets=packets,features={f:float(z[j,k])for k,f in enumerate(FEATURES)}))
   for j in range(30):
    valid=x[ui,j,1]!=0;vals=x[ui[valid],j];nn=len(vals)
    if not nn:continue
    signed=vals[:,1]*vals[:,2];v,cnt=np.unique(signed,return_counts=True);top=np.argsort(-cnt)[:3]
    positions.append(dict(service=s,month=mo,packet=j+1,n=nn,reverse_fraction=float((vals[:,1]<0).mean()),median_ipt_ms=float(np.median(vals[:,0])),q90_ipt_ms=float(np.quantile(vals[:,0],.9)),
      top_signed_sizes=json.dumps([[int(v[k]),int(cnt[k]),float(cnt[k]/nn)]for k in top])))
  print(s,round(time.perf_counter()-t0,1),flush=True)
 for name,rows in [('support.csv',support),('features.csv',stats),('rules.csv',rules),('prefix_patterns.csv',patterns),('packet_position_modes.csv',positions)]:save(name,rows)
 dump('examples.json',examples)
 # Report how enriched each fixed pattern is, against other classes at equal prior.
 # Selection is descriptive January exploration, checked unchanged in February/April/May.
 rates={(r['service'],r['month'],r['rule']):r['fraction']for r in rules if r['population']=='unique'}
 chosen=[]
 for s in man['services'].values():
  co='google_only20'if s.startswith(('google-','firebase-'))or s=='youtube'else'non_google13';others=[v for v in man['cohorts'][co]['classes']if v!=s]
  ranked=sorted([k for k,_ in RULES],key=lambda k:-(rates[s,'202501',k]-np.mean([rates[t,'202501',k]for t in others])))
  for rank,k in enumerate(ranked[:4],1):
   for mo in MONTHS:
    competitors=sorted(others,key=lambda t:-rates[t,mo,k])[:3]
    chosen.append(dict(service=s,cohort=co,rank=rank,rule=k,month=mo,service_rate=rates[s,mo,k],other_class_mean=float(np.mean([rates[t,mo,k]for t in others])),
       nearest_others=' / '.join(f'{t}:{rates[t,mo,k]:.4f}'for t in competitors)))
 save('enriched_rules.csv',chosen)
 dump('manifest.json',dict(completed=True,created='2026-11-01',source=str((HERE/'manifest.json').relative_to(ROOT)),source_sha256=man['source_sha256'],months=MONTHS,services=33,raw_flow_observations=sum(r['raw_n']for r in support),unique_within_service_month=sum(r['unique_n']for r in support),features=FEATURES,rules=[k for k,_ in RULES],example_count=len(examples),
 semantics={'small':'SIZE<=128B','medium':'129<=SIZE<1000B','large':'SIZE>=1000B','run':'consecutive same-direction packets; no time threshold',
 'prefix':'first12 direction×size-bin tokens; END includes padded/absent positions',
 'unique':'one exact full30PPI input per service/month; between-label conflicts retained; not an independent held-out test',
 'missing_positive_gap':'positive_gap_median_ms=0 when no positive gap exists','source_ID':'representative observed source ID, never a synthetic packet sequence'},
 new_training_fits=0,elapsed_seconds=time.perf_counter()-t0))
 print('complete',len(examples),round(time.perf_counter()-t0,1),flush=True)
if __name__=='__main__':main()

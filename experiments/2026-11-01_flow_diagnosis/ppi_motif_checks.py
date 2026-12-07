"""Quantify numerical motifs noticed in actual PPI examples. Descriptive only.
Rules were devised after looking at January AND April examples, not preregistered.
All four months have already been examined; no independent validation claim.
"""
from pathlib import Path
import numpy as np
import json,csv,time,hashlib
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];OUT=HERE/'ppi_patterns'
MONTHS=['202501','202502','202504','202505']
DEFS={
'forward_sum1320_late3':'11~30번에서 인접한 정방향 두 패킷이 각각129B 이상이고 합1320B인 창이3개 이상. 창끼리 겹칠 수 있음.',
'periodic5sec_short':'유효10개 이하,4500~5500ms 간격2개 이상,모든 유효SIZE가 첫SIZE와 같음.',
'discord_prefix':'첫7개 DIR×SIZE가 [1250,1~128,-1200,-52,-24,-24,-49].',
'snap_prefix':'첫4개 DIR×SIZE가 [1250,-1250,-1250,-129~-999].',
'meta_prefix':'첫12개 [1200,-1232,-1232,-1100~-1232,-80,1200,42,73,-39,-112,-272,34].',
'spotify_unity_prefix':'첫12개 [1200,-1200,-1200,-1200,1200,39,-180~-300,39,73,-502,-121,31].',
'google_common4':'어느 위치든 [-613,(-121 또는 -137),31,(50 또는54)] 다음에 양수 패킷이 연속함. 첫 발견 위치의 다음 SIZE를 요약.',
'autofill_like_prefix':'첫8개 [1250,1~128,129~999,-1250,-700~-900,-129~-300,-24,-22].',
}
def motifs(x):
 ipt,dr,sz=x[:,:,0],x[:,:,1],x[:,:,2];ss=dr*sz;n=(dr!=0).sum(1)
 pairs=(dr[:,10:-1]==1)&(dr[:,11:]==1)&(sz[:,10:-1]>=129)&(sz[:,11:]>=129)&((sz[:,10:-1]+sz[:,11:])==1320)
 masks={
 'forward_sum1320_late3':pairs.sum(1)>=3,
 'periodic5sec_short':(n<=10)&(((ipt>=4500)&(ipt<=5500)).sum(1)>=2)&np.all((sz==sz[:,0,None])|(dr==0),axis=1),
 'discord_prefix':np.all(ss[:,[0,2,3,4,5,6]]==[1250,-1200,-52,-24,-24,-49],axis=1)&(ss[:,1]>=1)&(ss[:,1]<=128),
 'snap_prefix':np.all(ss[:,:3]==[1250,-1250,-1250],axis=1)&(ss[:,3]<=-129)&(ss[:,3]>=-999),
 'meta_prefix':np.all(ss[:,[0,1,2,4,5,6,7,8,9,10,11]]==[1200,-1232,-1232,-80,1200,42,73,-39,-112,-272,34],axis=1)&(ss[:,3]<=-1100)&(ss[:,3]>=-1232),
 'spotify_unity_prefix':np.all(ss[:,[0,1,2,3,4,5,7,8,9,10,11]]==[1200,-1200,-1200,-1200,1200,39,39,73,-502,-121,31],axis=1)&(ss[:,6]<=-180)&(ss[:,6]>=-300),
 'autofill_like_prefix':(ss[:,0]==1250)&(ss[:,1]>=1)&(ss[:,1]<=128)&(ss[:,2]>=129)&(ss[:,2]<=999)&(ss[:,3]==-1250)&(ss[:,4]<=-700)&(ss[:,4]>=-900)&(ss[:,5]<=-129)&(ss[:,5]>=-300)&(ss[:,6]==-24)&(ss[:,7]==-22),
 }
 windows=(ss[:,:-4]==-613)&np.isin(ss[:,1:-3],[-121,-137])&(ss[:,2:-2]==31)&np.isin(ss[:,3:-1],[50,54])&(ss[:,4:]>0)
 masks['google_common4']=windows.any(1);pos=windows.argmax(1)+4
 return masks,ss[np.arange(len(ss)),pos],pos+1
def save(name,rows):
 with (OUT/name).open('w',newline='',encoding='utf-8-sig')as f:
  w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def main():
 start=time.perf_counter();man=json.loads((HERE/'manifest.json').read_text());meta=np.load(HERE/'meta.npy',mmap_mode='r');cache=np.load(HERE/'cache_rows.npy',mmap_mode='r');raw=np.load(ROOT/'experiments/2026-10-28_data_audit/ppi.npy',mmap_mode='r')
 rates=[];conditional=[];checks=[];motif_examples=[]
 for code,s in sorted(man['services'].items(),key=lambda k:k[1]):
  for mo in MONTHS:
   ix=np.flatnonzero((meta['app']==int(code))&(meta['month']==man['months'].index(mo)));x=np.ascontiguousarray(raw[cache[ix]]);n=len(x)
   _,ui=np.unique(x.reshape(n,90).view('V360').ravel(),return_index=True)
   masks,nextsize,nextpos=motifs(x);ss=x[:,:,1]*x[:,:,2]
   for pop,jj in [('raw',np.arange(n)),('unique',ui)]:
    for rule in DEFS:
     match=masks[rule][jj];hit=jj[match]
     rates.append(dict(service=s,month=mo,population=pop,rule=rule,n=len(jj),count=len(hit),fraction=float(match.mean())))
     if rule in ['meta_prefix','spotify_unity_prefix','google_common4'] and len(hit):
      for feat,arr in [('pos14_signed_size',ss[:,13]),('following_motif_size',nextsize),('following_motif_position',nextpos)]:
       if (rule=='google_common4') != (feat.startswith('following')):continue
       validhit=hit[x[hit,13,1]!=0]if feat=='pos14_signed_size'else hit
       if not len(validhit):continue
       v=arr[validhit];u,c=np.unique(v,return_counts=True);top=np.argsort(-c)[:5];q=np.quantile(v,[.25,.5,.75])
       conditional.append(dict(service=s,month=mo,population=pop,rule=rule,feature=feat,n=len(v),q25=float(q[0]),median=float(q[1]),q75=float(q[2]),
        top_values=json.dumps([[int(u[k]),int(c[k]),float(c[k]/len(v))]for k in top]),
        fraction_positive=float((v>0).mean()),fraction_small_positive=float(((v>0)&(v<=128)).mean())))
   if mo in ['202501','202504']:
    chosen={'meta_prefix':['facebook-graph','facebook-web','whatsapp'],
            'spotify_unity_prefix':['spotify','unitygames'],
            'google_common4':['firebase-crashlytics','google-authentication','google-calendar','google-www','youtube']}
    for rule,ssv in chosen.items():
     if s not in ssv:continue
     hit=ui[masks[rule][ui]]
     if not len(hit):continue
     if rule!='google_common4':hit=hit[x[hit,13,1]!=0]
     values=nextsize if rule=='google_common4'else ss[:,13]
     mid=float(np.median(values[hit]));dist=np.abs(values[hit]-mid);cand=hit[dist==dist.min()]
     j=int(cand[np.argmin(meta[ix[cand]]['id'])]);ln=int((x[j,:,1]!=0).sum())
     motif_examples.append(dict(service=s,month=mo,rule=rule,source_id=int(meta[ix[j]]['id']),
       selection='Among within-service unique motif matches: closest to conditional median value; lowest source ID breaks ties. Not a full-sequence medoid.',
       conditional_n=len(hit),conditional_median=mid,observed_value=int(values[j]),observed_position=int(nextpos[j])if rule=='google_common4'else 14,packets=x[j,:ln].tolist()))
   # Recheck actual new example values against the underlying cache.
   for e in EX:
    if (e['service'],e['month'])!=(s,mo):continue
    loc=np.flatnonzero(meta[ix]['id']==e['source_id']);assert len(loc)==1
    actual=x[loc[0],:len(e['packets'])];assert np.array_equal(actual,np.array(e['packets']))
    checks.append(dict(service=s,month=mo,source_id=e['source_id'],exact=True))
  print(s,round(time.perf_counter()-start,1),flush=True)
 save('motif_rates.csv',rates);save('motif_conditional.csv',conditional)
 (OUT/'motif_examples.json').write_text(json.dumps(motif_examples,ensure_ascii=False,indent=2)+'\n')
 definitions=dict(definitions=DEFS,method='post-hoc numerical motif inspection, no training, all months already inspected',
                  source_example_count=len(EX),example_source_checks=len(checks),all_examples_exact=True,elapsed_seconds=time.perf_counter()-start)
 (OUT/'motif_definitions.json').write_text(json.dumps(definitions,ensure_ascii=False,indent=2)+'\n')
 files=['support.csv','features.csv','rules.csv','prefix_patterns.csv','packet_position_modes.csv','examples.json','enriched_rules.csv','motif_rates.csv','motif_conditional.csv','motif_definitions.json','motif_examples.json','manifest.json']
 hashes={f:hashlib.sha256((OUT/f).read_bytes()).hexdigest()for f in files}
 (OUT/'file_hashes.json').write_text(json.dumps(hashes,indent=2)+'\n')
 print('DONE',len(rates),len(conditional),len(checks),flush=True)
EX=json.loads((OUT/'examples.json').read_text())
if __name__=='__main__':main()

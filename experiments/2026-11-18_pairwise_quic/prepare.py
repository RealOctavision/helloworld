from pathlib import Path
import json,numpy as np,tables
from collections import defaultdict
R=Path('experiments/2026-11-18_report_followup/remote/matched')
source='research/2026-09-22_plan_support/data/CESNET-QUICEXT-25-XS.h5'
import sys,torch,xgboost as xgb
from torch.nn import functional as F
from runpy import run_path
sys.path.insert(0,str(R.parent.resolve()))
import core
from context_model import ContextClassifier
from features import stats69
prep=run_path(str(R.parent/'prepare.py'));core.setup(3)
from tempfile import gettempdir
from os import environ
CACHE=Path(environ.get('QUIC_PAIR_CACHE',str(Path(gettempdir())/'capstone_quic_pairs_v1')));CACHE.mkdir(parents=True,exist_ok=True)
rng=np.random.default_rng(66123); G=defaultdict(list); packed={}
def sample_fair(labels,k):
 pools=[list(rng.permutation(np.flatnonzero(labels==c))) for c in np.unique(labels)]
 choices=[]
 while len(choices)<k:
  for j in rng.permutation(len(pools)):
   if len(choices)==k:break
   if pools[j]:choices.append(pools[j].pop())
 return np.array(choices)
# Class/size-direction pattern folds fixed before fit; target labels only weight stratified test metrics here.
with tables.open_file(source) as h:
 for nd in sorted(h.root.flows._f_iter_nodes(),key=lambda z:z.name):
  mo=int(nd.name[1:7])
  if mo not in [202412,202502,202503,202504,202505]:continue
  r=nd.read();x=prep['canonical'](r['PPI']);dr=x[:,1];hv=np.full(len(r),14695981039346656037,'uint64')
  for col in (x[:,2]*dr).T:hv=(hv^(col+1500).astype('uint64'))*np.uint64(1099511628211)
  test=hv%5==0
  want=defaultdict(list)
  if mo!=202505:
   cand=np.flatnonzero(~test)
   # Advance the original sampler so all comparison methods reuse the prior experiment's rows.
   rng.choice(cand,min(850,len(cand)),replace=False)
   # Uniform reservoir by using a random priority for every candidate row, not equalizing days.
   priority=rng.random(len(cand)); rank=np.argsort(priority)[:min(450,len(cand))]
   want['natural']=(cand[rank],priority[rank])
   ll=[]
   for c in np.unique(r['APP']):
    a=np.flatnonzero((~test)&(r['APP']==c));ll.extend(rng.choice(a,min(22,len(a)),replace=False))
   want['quota']=(np.array(ll),np.ones(len(ll)))
  if mo>=202503:
   ii=[];weights=[]
   for c in np.unique(r['APP'][test]):
    a=np.flatnonzero(test&(r['APP']==c));n=min(len(a),18);ii.extend(rng.choice(a,n,replace=False));weights.extend([len(a)/n]*n)
   want['test']=(np.array(ii),np.array(weights))
  for k,(ix,w) in want.items():
   rr=r[ix];G[mo,k].append((x[ix],np.column_stack([rr[a] for a in prep['FIELDS']]).astype('f4'),rr['APP'].astype('i8'),w))
for k,ls in G.items():
 x,s,y,w=(np.concatenate(v) for v in zip(*ls));ii=np.arange(len(y))
 if k[1]=='natural':ii=np.argsort(w)[:2000]
 if k[1]=='quota':ii=sample_fair(y,2000)
 packed[k]=(x[ii],s[ii],y[ii],w[ii])
del G
fresh=R.parent/'fresh'
fy=np.load(fresh/'y.npy',mmap_mode='r');fm=np.load(fresh/'month.npy',mmap_mode='r');fd=np.load(fresh/'day.npy',mmap_mode='r')
fx=np.load(fresh/'X.npy',mmap_mode='r');fs=np.load(fresh/'s.npy',mmap_mode='r')
dayvec={}; fg=np.random.default_rng(91174)
for mo in [202503,202504,202505]:
 idx=[];ww=[]
 for day in np.unique(fd[fm==mo]):
  mask=np.flatnonzero((fm==mo)&(fd==day))
  for c in np.unique(fy[mask]):
   a=mask[fy[mask]==c];n=min(35,len(a));idx.extend(fg.choice(a,n,replace=False));ww.extend([len(a)/n]*n)
 idx=np.array(idx);packed[mo,'fresh']=(fx[idx],fs[idx],np.array(fy[idx],dtype='i8'),np.array(ww));dayvec[mo]=np.unique(fd[idx],return_inverse=True)[1]
 print('FRESH sampled/pop',mo,len(idx),round(sum(ww)),len(np.unique(fy[idx])),flush=True)
# Shared across all comparison arms; only size/direction and model features are passed to classifiers.
for (mo,co),(x,s,y,w) in packed.items():
 np.savez_compressed(CACHE/f'{mo}_{co}_data.npz',x=x,y=y,w=w)
for mo,day in dayvec.items(): np.save(CACHE/f'{mo}_fresh_days.npy',day)
for modelpath in sorted(R.glob('results*/past/whole/model.pt')):
 ck=torch.load(modelpath,weights_only=True,map_location='cpu');model=ContextClassifier(ck['config'],'with_ipt');model.load_state_dict(ck['state']);model.eval();tree=xgb.Booster();tree.load_model(modelpath.with_name('tree.ubj'))
 bias=np.array(json.load(open(modelpath.with_name('frozen.json')))['selected']['bias'],dtype='f4')
 for k,(x,s,y,w) in packed.items():
  f=stats69(s,'with_ipt');base=tree.predict(xgb.DMatrix(f,nthread=2),output_margin=True)*.25+bias;xx=[];zz=[]
  with torch.inference_mode():
   for j in range(0,len(x),256):
    h=model.base.features(torch.from_numpy(x[j:j+256].astype('f4')));meta=model.metadata(torch.from_numpy(f[j:j+256]));pkt=model.packet(h);h2=torch.cat([pkt,meta],1)
    # Use the exact original network and fixed tree. Small trainable layer only sees the two frozen projections.
    zz.append((model.base.head(h)+model.residual(h2)).numpy());xx.append(h2.numpy())
  feat=torch.from_numpy(np.concatenate(xx));feat=F.normalize(feat)*4
  z=torch.from_numpy(np.ascontiguousarray(base+.75*np.concatenate(zz),dtype='f4'))
  mo,co=k
  np.savez_compressed(CACHE/f'{mo}_{co}_{modelpath.parents[2].name}.npz',h=feat.numpy(),z=z.numpy())
 print('Prepared', modelpath.parents[2].name,flush=True)


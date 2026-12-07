"""R07 reserve input groups absent from all earlier source/evaluation groups."""
from pathlib import Path
import sys,time,json,hashlib,gc
import numpy as np,tables
H=Path('/content/revision53');sys.path.insert(0,str(H))
from prepare import canonical,group_hash,split,priority,FIELDS
F=H/'fresh';F.mkdir(exist_ok=True)
def dump(path,obj):Path(path).write_text(json.dumps(obj,indent=2)+'\n')
def askeys(gh):return np.ascontiguousarray(gh).view('V16').ravel()
def contains(q,known):
 pos=np.searchsorted(known,q);return (pos<len(known))&(known[np.minimum(pos,len(known)-1)]==q)
def run():
 if (F/'ready.json').exists():return
 start=time.monotonic()
 for tag in ['M','XS','S','ORIG']:
  while not (H/(tag+'.h5')).exists():
   if time.monotonic()-start>3*3600:raise TimeoutError('Fresh source wait exceeded three hours')
   time.sleep(15)
 hashes=[];counts={}
 for tag in ['M','XS','S']:
  count=0
  with tables.open_file(H/(tag+'.h5')) as h:
   for j,node in enumerate(sorted(h.root.flows._f_iter_nodes(),key=lambda n:n.name)):
    for lo in range(0,node.nrows,262144):
     r=node.read(lo,min(lo+262144,node.nrows));hashes.append(askeys(group_hash(canonical(r['PPI']))));count+=len(r)
    if j%60==0:print('EXCLUSION_HASH',tag,j,count,round(time.monotonic()-start,1),flush=True)
  counts[tag]=count
 known=np.unique(np.concatenate(hashes));del hashes;gc.collect()
 parts=[];oldgroups=[];rows=0;stage={'id_priority_candidates':0,'hash2_candidates':0,'absent_M_XS_S':0}
 with tables.open_file(H/'ORIG.h5') as h:
  for j,node in enumerate(sorted(h.root.flows._f_iter_nodes(),key=lambda n:n.name)):
   for lo in range(0,node.nrows,262144):
    r=node.read(lo,min(lo+262144,node.nrows));rows+=len(r);pr=priority(r['ID'].astype('i8'))
    # Recreate a conservative superset of all previous ORIG confirmation patterns.
    ix=np.flatnonzero(pr<.5)
    if not len(ix):continue
    x=canonical(r['PPI'][ix]);gh=group_hash(x);sp=split(gh)
    oldgroups.append(askeys(gh[(pr[ix]<.25)&(sp==2)]))
    choose=(pr[ix]>=.25)&(pr[ix]<.5);stage['id_priority_candidates']+=int(choose.sum());choose &= sp==2;stage['hash2_candidates']+=int(choose.sum())
    local=np.flatnonzero(choose)
    if not len(local):continue
    absent=~contains(askeys(gh[local]),known);local=local[absent];stage['absent_M_XS_S']+=len(local)
    if not len(local):continue
    rr=r[ix[local]];cols=[rr[f].astype('f4') for f in FIELDS];s=np.concatenate([v[:,None] if v.ndim==1 else v for v in cols],1)
    p=F/f'part{len(parts):05d}.npz';np.savez(p,X=x[local],gh=gh[local],s=s,y=rr['APP'].astype('i2'),id=rr['ID'].astype('i8'),month=np.full(len(rr),int(node.name[1:7]),'i4'),day=np.floor(rr['TIME_FIRST']/86400).astype('i4'),bytes=rr['BYTES'].astype('u8')+rr['BYTES_REV'].astype('u8'),idle=rr['FLOW_ENDREASON_IDLE'],active=rr['FLOW_ENDREASON_ACTIVE']);parts.append(p)
   if j%20==0:print('ORIG_RESERVE',j,rows,stage,round(time.monotonic()-start,1),flush=True)
 assert rows==194296462;old=np.unique(np.concatenate(oldgroups));del oldgroups,known;gc.collect()
 retained=[];excluded_old=0
 for p in parts:
  with np.load(p) as z:
   keep=~contains(askeys(z['gh']),old);excluded_old+=int((~keep).sum());retained.append((p,keep,int(keep.sum())))
 n=sum(v[2] for v in retained);assert n>10000
 with np.load(retained[0][0]) as z:info={k:(v.dtype,v.shape[1:]) for k,v in z.items()}
 arrays={k:np.lib.format.open_memmap(F/f'{k}.npy',mode='w+',dtype=dt,shape=(n,*shape)) for k,(dt,shape) in info.items()};pos=0
 for p,keep,nn in retained:
  with np.load(p) as z:
   for k,v in arrays.items():v[pos:pos+nn]=z[k][keep]
  pos+=nn;p.unlink()
 for v in arrays.values():v.flush()
 assert len(np.unique(arrays['id']))==n and np.all(split(arrays['gh'])==2)
 assert np.all((priority(arrays['id'])>=.25)&(priority(arrays['id'])<.5))
 assert not contains(askeys(arrays['gh']),old).any()
 support=np.bincount(arrays['y'],minlength=53);assert (support>0).all()
 hashes={k:hashlib.file_digest((F/f'{k}.npy').open('rb'),'sha256').hexdigest() for k in arrays}
 dump(F/'ready.json',dict(rows=n,support=support.tolist(),source_rows=counts,original_rows=rows,stage_counts=stage,excluded_previous_ORIG_patterns=excluded_old,old_ORIG_pattern_count=len(old),rule='ORIG hash2, ID priority in [0.25,0.50), exclude all M/XS/S patterns and all ORIG hash2 priority<0.25 patterns',source_ids_and_patterns_excluded=True,same_collection_network=True,new_collection_period=False,previous_full_file_scan=True,first_prediction_evaluation=True,model_scored=False,files_sha256=hashes,elapsed=time.monotonic()-start))
 print('FRESH_RESERVED',n,'min_support',int(support.min()),round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':run()

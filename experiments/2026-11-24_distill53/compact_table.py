"""Exact sparse lookup for the teacher's 16 packet-pattern tables (NumPy >=2.0)."""
import numpy as np
from data import HERE, TEACHER, dump
TABLE=HERE/'pattern_counts.npz'

class Counts:
    def __init__(self,path=TABLE):
        with np.load(path,allow_pickle=False) as f:
            self.mask=f['mask']; self.start=f['start']; self.values=f['values']
            self.overflow_index=f['overflow_index'];self.overflow_value=f['overflow_value']
            self.tot=f['total'];self.prior=f['prior']
        self.nbytes=sum(v.nbytes for v in vars(self).values())

    def __getitem__(self,ix):
        view,keys,classes=ix
        masks=self.mask[view,keys]
        bit=np.left_shift(np.uint64(1),np.asarray(classes,dtype=np.uint64))
        present=(masks & bit)!=0
        # Rank a service among the nonzero cells of its (view,bucket) row.
        offset=self.start[view,keys]+np.bitwise_count(masks & (bit-np.uint64(1)))
        offset=np.where(present,offset,0).astype('u4')
        out=np.where(present,self.values[offset],0).astype('u4')
        spill=out==255
        if spill.any():
            p=np.searchsorted(self.overflow_index,offset[spill])
            out[spill]=self.overflow_value[p]
        return out

def build():
    src=np.load(TEACHER/'reference/counts.npy',mmap_mode='r')
    prior=np.load(TEACHER/'reference/prior.npy')
    shape=src.shape[:2]
    mask=np.empty(shape,'u8');start=np.empty(shape,'u4');total=np.empty(shape,'u4')
    vals=[];positions=[];overflow=[];cursor=0
    bits=np.uint64(1)<<np.arange(53,dtype='u8')
    for v,a in enumerate(src):
        used=a!=0
        mask[v]=(used*bits).sum(1,dtype='u8')
        n=used.sum(1,dtype='u4')
        start[v]=cursor+np.cumsum(n,dtype='u4')-n
        total[v]=a.sum(1,dtype='u4')
        x=a[used]
        pos=np.flatnonzero(x>=255)
        positions.append((pos+cursor).astype('u4'));overflow.append(x[pos])
        vals.append(np.minimum(x,255).astype('u1'))
        cursor+=len(x)
    out=TABLE.with_suffix('.partial.npz')
    np.savez_compressed(out,mask=mask,start=start,total=total,values=np.concatenate(vals),
                        overflow_index=np.concatenate(positions),overflow_value=np.concatenate(overflow),prior=prior)
    compact=Counts(out)
    classes=np.arange(53)[None,:]
    for v,a in enumerate(src):
        for lo in range(0,len(a),4096):
            keys=np.arange(lo,min(lo+4096,len(a)))[:,None]
            assert np.array_equal(compact[v,keys,classes],a[keys[:,0]])
    assert np.array_equal(compact.tot,total)
    out.replace(TABLE)
    dump(HERE/'table.json',dict(entries=int(src.size),nonzero=cursor,exact_entries_tested=int(src.size),
         dense_file_bytes=(TEACHER/'reference/counts.npy').stat().st_size,package_bytes=TABLE.stat().st_size,
         dense_arrays_bytes=src.nbytes+total.nbytes+prior.nbytes,sparse_arrays_bytes=compact.nbytes))
    print('exact table',TABLE.stat().st_size,compact.nbytes,flush=True)
if __name__=='__main__':build()

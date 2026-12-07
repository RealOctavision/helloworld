"""Attach first30 visible QUIC packet-type bitmaps; never use SNI-dependent mux."""
from pathlib import Path
import numpy as np,tables,json,time,hashlib
from prepare import canonical
H=Path('/content/weak8');D=H/'data'
def main():
 assert not (H/'frozen.json').exists();start=time.monotonic()
 folders=['train_augmented','calibration','selection','confirmation','reference','natural_confirmation'];ids={};arrays={};seen={};buffers={};owners=[];offsets=[];values=[];alignment={}
 for k,name in enumerate(folders):
  p=D/name;ids[name]=np.load(p/'id.npy');n=len(ids[name]);values.append(ids[name]);owners.append(np.full(n,k,'u1'));offsets.append(np.arange(n,dtype='i4'));seen[name]=np.zeros(n,bool)
  arrays[name]={f:np.load(p/(f+'.npy'),mmap_mode='r') for f in ['X','y']};buffers[name]=np.lib.format.open_memmap(p/'e.partial.npy',mode='w+',dtype='u1',shape=(n,30));alignment[name]=0
 allids=np.concatenate(values);order=np.argsort(allids);wanted=allids[order];owner=np.concatenate(owners)[order];offset=np.concatenate(offsets)[order];assert np.all(wanted[1:]!=wanted[:-1]);del allids,order,values,owners,offsets
 count=0;codes=np.zeros(256,'i8')
 with tables.open_file(H/'ORIG.h5') as h:
  for j,node in enumerate(sorted(h.root.flows._f_iter_nodes(),key=lambda n:n.name)):
   for lo in range(0,node.nrows,262144):
    r=node.read(lo,min(lo+262144,node.nrows));rid=r['ID'].astype('i8');pos=np.searchsorted(wanted,rid);ok=(pos<len(wanted))&(wanted[np.minimum(pos,len(wanted)-1)]==rid)
    rr=r[ok];pp=pos[ok]
    if not len(rr):continue
    e=rr['QUIC_PACKETS'];assert e.shape[1:]==(30,) and e.min()>=0 and e.max()<=255
    codes+=np.bincount(e.ravel(),minlength=256);x=canonical(rr['PPI'])
    for k,name in enumerate(folders):
     keep=owner[pp]==k;ii=offset[pp[keep]]
     if not len(ii):continue
     assert not seen[name][ii].any();assert np.array_equal(rr['APP'][keep],arrays[name]['y'][ii]) and np.array_equal(x[keep],arrays[name]['X'][ii]),name+' source identity'
     buffers[name][ii]=e[keep];seen[name][ii]=True;alignment[name]+=int(np.sum((e[keep]!=0).sum(1)!=(x[keep,1]!=0).sum(1)))
    count+=len(rr)
   if j%30==0:print('EVENT_PREP',j,count,round(time.monotonic()-start,1),flush=True)
 for name in folders:
  assert seen[name].all(),name;buffers[name].flush();del buffers[name];(D/name/'e.partial.npy').replace(D/name/'e.npy')
 base=np.load(D/'train/id.npy');aug=np.load(D/'train_augmented/id.npy');assert np.array_equal(base,aug[:len(base)])
 e=np.lib.format.open_memmap(D/'train/e.partial.npy',mode='w+',dtype='u1',shape=(len(base),30));e[:]=np.load(D/'train_augmented/e.npy',mmap_mode='r')[:len(base)];e.flush();del e;(D/'train/e.partial.npy').replace(D/'train/e.npy')
 meta=dict(rows={n:len(ids[n]) for n in folders},raw_field='QUIC_PACKETS',shape=[30],flags={'initial':1,'zero_rtt':2,'handshake':4,'retry':8,'version_negotiation':16,'quic_bit':128},unique_codes={str(i):int(n) for i,n in enumerate(codes) if n},nonzero_event_vs_PPI_length_mismatch_rows=alignment,alignment_note='Event positions are exporter first30 datagrams; no one-to-one feature crossing with PPI is assumed',excluded='QUIC_MULTIPLEXED depends on SNI in extractor; no identifiers, SNI, TLS extensions, token/CID values',source_sha256=json.loads((H/'orig_source.json').read_text())['sha256'],all_ids_labels_PPI_matched=True,confirmation_scored=False,elapsed=time.monotonic()-start)
 (H/'events_ready.json').write_text(json.dumps(meta,indent=2)+'\n');print('EVENTS_READY',meta['rows'],round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':main()

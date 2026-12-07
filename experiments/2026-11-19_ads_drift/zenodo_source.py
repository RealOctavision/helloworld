"""Recover the exact test fields from the publisher's smaller monthly Parquet ZIPs.

The HDF5 source ID is the original row offset. Check that independently against
the M file and the saved X, statistics and six extra columns for every test row.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import csv
import hashlib
import io
import os
import re
import struct
import subprocess
import sys
import tempfile
import time
import zipfile

P=Path(__file__).resolve().parent
DIR=P/'cache/zenodo'
MANIFEST=P.parents[1]/'research/2026-09-22_plan_support/data/original_files_manifest.csv'
FILES=list(csv.DictReader(MANIFEST.open()))
SIZE=16<<20

def url(name):return 'https://zenodo.org/records/17249078/files/'+name+'?download=1'

def get_range(item,fd,j,marks):
    n=int(item['bytes']);lo=j*SIZE;hi=min(n,(j+1)*SIZE)-1;marker=marks/f'{j:04d}.ok'
    if marker.exists():return
    with tempfile.TemporaryDirectory(dir=DIR) as td:
        dest=Path(td)/'part';head=Path(td)/'headers'
        for attempt in range(7):
            result=subprocess.run(['curl','-fsSL','--range',f'{lo}-{hi}','-D',str(head),
                '--connect-timeout','20','--max-time','240','-o',str(dest),url(item['file'])],
                stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            if result.returncode==0 and dest.stat().st_size==hi-lo+1:
                lines=head.read_text().lower().splitlines()
                if f'content-range: bytes {lo}-{hi}/{n}' in lines:
                    pos=lo
                    with dest.open('rb') as f:
                        while b:=f.read(1<<20):
                            assert os.pwrite(fd,b,pos)==len(b);pos+=len(b)
                    marker.touch();return
            time.sleep(min(55,3*(attempt+1)))
    raise IOError('Could not fetch '+item['file']+' range '+str(j))

def download_one(item,pool):
    name=item['file'];n=int(item['bytes']);dest=DIR/name
    if dest.exists():return
    chunks=(n+SIZE-1)//SIZE;marks=DIR/(name+'.ranges');marks.mkdir(exist_ok=True)
    tmp=dest.with_suffix('.partial');fd=os.open(tmp,os.O_RDWR|os.O_CREAT,0o600)
    try:
        os.ftruncate(fd,n)
        futures=[pool.submit(get_range,item,fd,j,marks) for j in range(chunks)]
        for i,f in enumerate(as_completed(futures),1):
            f.result()
            if i%24==0:print(name,i,chunks,flush=True)
    finally:os.close(fd)
    digest=hashlib.md5()
    with tmp.open('rb') as f:
        while piece:=f.read(8<<20):digest.update(piece)
    assert 'md5:'+digest.hexdigest()==item['official_md5'];tmp.replace(dest)
    print('verified',name,flush=True)

def download():
    DIR.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=10) as pool:
        for item in FILES:download_one(item,pool)

def parquet_lib():
    # The workspace already ships this ABI-compatible Arrow wheel with colab-cli.
    sys.path.append(str(P.parents[1]/'.tools/colab-cli/lib/python3.12/site-packages'))
    import pyarrow.parquet as pq
    return pq

def arrays(table,rows):
    import numpy as np
    import pyarrow.compute as pc
    from restore_fields import tls_profile,audit_fields
    def col(name):return table[name].take(rows).combine_chunks()
    def number(name):return col(name).to_numpy(zero_copy_only=False)
    def padded(name,n,fill):
        value=col(name);listv=value.to_pylist();dest=np.full((len(rows),n),fill,'i4')
        for j,row in enumerate(listv):
            if row:dest[j,:min(n,len(row))]=row[:n]
        return dest
    # Missing event slots are zero-padded in the CESNET HDF5 exporter (checked
    # on all M rows on the pilot day before using the original-format archive).
    q=np.column_stack([number(n) for n in ['QUIC_CLIENT_VERSION','QUIC_VERSION','QUIC_TOKEN_LENGTH','QUIC_ZERO_RTT','QUIC_MULTIPLEXED']]+
        [pc.utf8_length(col(n)).fill_null(0).to_numpy(zero_copy_only=False) for n in ['QUIC_OCCID','QUIC_OSCID','QUIC_SCID','QUIC_RETRY_SCID']]).astype('u4')
    ev=padded('QUIC_PACKETS',30,0).astype('i2')
    tls=tls_profile(padded('QUIC_TLS_EXT_TYPE',20,-1))
    sni=np.asarray([str(v or '').encode()[:50] for v in col('QUIC_SNI').to_pylist()],dtype='S50')
    audit=audit_fields(sni)
    xx=np.zeros((len(rows),3,30),'i4')
    for j,v in enumerate(col('PPI').to_pylist()):
        for k in range(3):xx[j,k,:min(30,len(v[k]))]=v[k][:30]
    xx[:,0]=xx[:,0].clip(0,65000);xx[:,2]=xx[:,2].clip(1,1500);xx*=xx[:,1:2]!=0
    s=np.column_stack([number(k) for k in ['BYTES','BYTES_REV','PACKETS','PACKETS_REV']]+
        [padded(k,8,0) for k in ['PHIST_SRC_SIZES','PHIST_DST_SIZES']]+[number('DURATION')]+
        [padded(k,8,0) for k in ['PHIST_SRC_IPT','PHIST_DST_IPT']]).astype('f4')
    reason=number('FLOW_END_REASON')
    e=np.column_stack([number(k) for k in ['PPI_LEN','PPI_ROUNDTRIPS','PPI_DURATION']]+[reason==1,reason==2,(reason!=1)&(reason!=2)]).astype('f4')
    return dict(header=q,events=ev,tls_type=tls,**audit),xx,s,e

def pilot():
    import numpy as np
    import tables
    from metadata import M,header
    from restore_fields import tls_profile
    pq=parquet_lib();b=Path('/private/tmp/quic25-june-first-record').read_bytes()
    import zlib
    h=struct.unpack_from('<4s5H3I2H',b);off=30+h[-1]+h[-2]
    table=pq.read_table(io.BytesIO(zlib.decompress(b[off:off+h[7]],-15)))
    with tables.open_file(M) as src:r=src.root.flows.D20240601[:]
    rows=r['ID'].astype('i8');v,xx,s,e=arrays(table,rows);q,ev=header(r)
    for k,a,bb in [('header',q,v['header']),('events',ev,v['events']),('tls',tls_profile(r['QUIC_TLS_EXT_TYPE']),v['tls_type'])]:
        print(k,int((a!=bb).any(1).sum()),np.unique(a[a!=bb])[:12],np.unique(bb[a!=bb])[:12],flush=True)
        assert np.array_equal(a,bb)
    test=P.parent/'2026-11-18_final_headtohead/test';ids=np.load(test/'id.npy',mmap_mode='r')
    ii=np.flatnonzero(ids<len(table));v,xx,s,e=arrays(table,ids[ii].astype('i8'))
    for k,a in [('X',xx),('s',s),('extra',e)]:
        b=np.load(test/(k+'.npy'),mmap_mode='r')[ii];print(k,len(a),int((a!=b).reshape(len(a),-1).any(1).sum()),flush=True)
        assert np.array_equal(a,b)

def recover():
    import numpy as np
    import tables
    from shared import DATA,dump,read
    from metadata import M
    pq=parquet_lib();test=DATA/'test';path=P/'cache/test';ids=read(test,'id').astype('i8')
    order=np.argsort(ids);sid=ids[order];seen=np.zeros(len(ids),bool);store={}
    dst=DIR/'matched';dst.mkdir(exist_ok=True,parents=True)
    start=0
    with tables.open_file(M) as medium:
        for item in FILES:
            fname=DIR/item['file']
            while not fname.exists():time.sleep(12)
            with zipfile.ZipFile(fname) as archive:
                for name in sorted(n for n in archive.namelist() if re.fullmatch(r'\d{8}\.parquet',n)):
                    table=pq.read_table(io.BytesIO(archive.read(name)))
                    count=len(table);a,b=np.searchsorted(sid,[start,start+count]);ix=order[a:b];rows=sid[a:b]-start
                    # A source-row parity check on the nested official M release anchors the offset each day.
                    node=getattr(medium.root.flows,'D'+name[:8],None)
                    if node is not None and node.nrows:
                        sel=node.read(0,min(9,node.nrows));pos=sel['ID'].astype('i8')-start
                        assert np.all((pos>=0)&(pos<count)) and np.array_equal(table['BYTES'].take(pos).to_numpy(),sel['BYTES'])
                    if len(rows):
                        v,xx,s,e=arrays(table,rows)
                        for k,z in [('X',xx),('s',s),('extra',e)]:assert np.array_equal(z,read(test,k)[ix]),(name,k)
                        for k,z in v.items():
                            if k not in store:store[k]=np.lib.format.open_memmap(dst/(k+'.npy'),mode='w+',dtype=z.dtype,shape=(len(ids),*z.shape[1:]))
                            store[k][ix]=z
                        seen[ix]=True
                    start+=count
            for f in store.values():f.flush()
            print(item['file'],start,int(seen.sum()),flush=True)
    assert seen.all() and start==194296462
    for k in store:os.replace(dst/(k+'.npy'),path/(k+'.npy'))
    if not (path/'day.npy').exists():(path/'day.npy').symlink_to(test/'day.npy')
    for k in ['metadata_ready','tls_ready']:dump(path/(k+'.json'),dict(rows=len(ids),source='official_zenodo',all_inputs_matched=True))

if __name__=='__main__':
    {'pilot':pilot,'download':download,'recover':recover}[sys.argv[1]]()

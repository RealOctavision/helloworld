"""Collect public on-wire header summaries and training-only service sublabels by row ID."""
from shared import *
import hashlib,re,tables
M= P.parents[1]/'side_experiments/2026-11-06_overnight53/data/source/CESNET-QUICEXT-25-M.h5'
CONF=P.parent/'2026-11-15_weak8_colab/data/confirmation'
EXTRA=['PPI_LEN','PPI_ROUNDTRIPS','PPI_DURATION','FLOW_ENDREASON_IDLE','FLOW_ENDREASON_ACTIVE','FLOW_ENDREASON_OTHER']
def header(r):
    lengths=[np.char.str_len(r[k]) for k in ('QUIC_OCCID','QUIC_OSCID','QUIC_SCID','QUIC_RETRY_SCID')]
    q=np.column_stack([r[k] for k in ['QUIC_CLIENT_VERSION','QUIC_VERSION','QUIC_TOKEN_LENGTH','QUIC_ZERO_RTT','QUIC_MULTIPLEXED']]+lengths).astype('u4')
    return q,r['QUIC_PACKETS'].astype('i2')
def hcodes(dom):
    unique,inv=np.unique(dom,return_inverse=True);a=np.empty((len(unique),2),'u8')
    for j,v in enumerate(unique):
        raw=bytes(v).lower().strip(b'.');root=b'.'.join(raw.split(b'.')[-2:])
        host=re.sub(br'[0-9]+',b'#',raw)
        for i,s in enumerate([root,host]):a[j,i]=int.from_bytes(hashlib.blake2b(s,digest_size=8,person=b'quic-target').digest(),'little')
    return a[inv]
def run():
    jobs={}
    for part in ('train','valid','confirm'):
        if part=='confirm':
            idx=np.sort(np.random.default_rng(27199).choice(len(read(CONF,'y')),450000,replace=False));f=CONF
        else:idx=indices(part);f=folder(part)
        path=P/'cache'/part;path.mkdir(parents=True,exist_ok=True)
        if part=='confirm':np.save(path/'ix.npy',idx)
        ids=read(f,'id')[idx];y=read(f,'y')[idx]
        jobs[part]=dict(ids=ids,y=y,path=path,n=len(ids),seen=np.zeros(len(ids),bool),fields={})
    allids=np.concatenate([j['ids'] for j in jobs.values()]);order=np.argsort(allids)
    sortedids=allids[order];assert len(np.unique(sortedids))==len(sortedids)
    with tables.open_file(M) as h:
        for j,node in enumerate(sorted(h.root.flows._f_iter_nodes(),key=lambda n:n.name)):
            for lo in range(0,node.nrows,65536):
                r=node.read(lo,min(lo+65536,node.nrows));rid=r['ID']
                pos=np.minimum(np.searchsorted(sortedids,rid),len(sortedids)-1)
                keep=sortedids[pos]==rid
                if not keep.any():continue
                loc=order[pos[keep]];r=r[keep];offset=0
                for part,v in jobs.items():
                    use=(loc>=offset)&(loc<offset+v['n']);ix=loc[use]-offset;offset+=v['n']
                    if not use.any():continue
                    rr=r[use];assert not v['seen'][ix].any() and np.array_equal(v['y'][ix],rr['APP'])
                    q,events=header(rr)
                    fields=dict(header=q,events=events,extra=np.column_stack([rr[k] for k in EXTRA]).astype('f4'),
                                day=rr['TIME_FIRST'].__floordiv__(86400).astype('i4'))
                    if part=='train':fields['subtype']=hcodes(rr['QUIC_SNI'])
                    for k,a in fields.items():
                        if k not in v['fields']:v['fields'][k]=np.lib.format.open_memmap(v['path']/(k+'.npy'),mode='w+',dtype=a.dtype,shape=(v['n'],*a.shape[1:]))
                        v['fields'][k][ix]=a
                    v['seen'][ix]=True
            if j%60==0:print(node.name,sum(v['seen'].sum() for v in jobs.values()),flush=True)
    for v in jobs.values():
        assert v['seen'].all()
        for f in v['fields'].values():f.flush()
        dump(v['path']/'metadata_ready.json',{'rows':v['n'],'identifiers_in_model':False})
if __name__=='__main__':run()

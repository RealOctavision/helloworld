"""Restore additional observable fields by recorded source ID. Store no names or IPs."""
import sys
import tables
from shared import *
from metadata import CONF, M, header, EXTRA
from metadata import hcodes

AD_FAMILIES = [b'doubleclick.net',b'googlesyndication.com',b'google-analytics.com',
               b'googletagmanager.com',b'googleadservices.com',b'app-measurement.com',
               b'googletagservices.com',b'2mdn.net',b'doubleclick.com']
def audit_fields(raw):
    # These files are strictly for retrospective error analysis. Keep only hashes
    # and a small public allowlist of label families, never raw destination names.
    unique,inv=np.unique(raw,return_inverse=True);group=np.zeros(len(unique),'u1')
    for j,value in enumerate(unique):
        name=bytes(value).lower().strip(b'.')
        for idx,suffix in enumerate(AD_FAMILIES,1):
            if name==suffix or name.endswith(b'.'+suffix):
                group[j]=idx;break
    return dict(audit_family=group[inv],audit_subtype=hcodes(raw))

def tls_profile(raw):
    # ClientHello extensions recognizable by IANA number. Discard SNI, ECH,
    # padding, GREASE, extension lengths, values and unlisted vendor extensions.
    allow = np.array([5,10,11,13,16,18,23,27,28,34,35,41,42,43,44,45,49,50,51,57,17513], 'i4')
    mask = raw[:, :, None] == allow[None,None,:]
    seen = mask.any(1)
    # Rank among allowed extensions only. Unselected positions cannot encode
    # original server name size, original number of extensions, or padding.
    rank = mask.any(2).cumsum(1)
    position = np.where(mask,rank[:,:,None],99).min(1)
    return np.column_stack([seen,np.where(seen,position,0)]).astype('u1')

def run(full,plus=False):
    parts = ['test'] if full else (['trainplus'] if plus else ['train','valid','confirm'])
    jobs={};offset=0
    allids=[]
    for part in parts:
        root=CONF if part=='confirm' else folder(part)
        dst=P/'cache'/part;idx=read(dst,'ix')
        ids=read(root,'id')[idx].astype('i8');n=len(ids);allids.append(ids)
        jobs[part]=(offset,offset+n,root,dst,idx,{},np.zeros(n,bool));offset+=n
    loc=np.zeros(max(max(int(a.max()) for a in allids),194296462)+1,'i4')
    ids=np.concatenate(allids)
    assert len(np.unique(ids))==len(ids)
    loc[ids]=1+np.arange(len(ids),dtype='i4')
    with tables.open_file(P/'cache/raw/ORIG.h5' if full else M) as h:
        for j,node in enumerate(sorted(h.root.flows._f_iter_nodes(),key=lambda n:n.name)):
            for lo in range(0,node.nrows,65536):
                r=node.read(lo,min(lo+65536,node.nrows))
                positions=loc[r['ID']]-1
                for name,(begin,end,src,dst,idx,stores,seen) in jobs.items():
                    keep=(positions>=begin)&(positions<end)
                    if not keep.any():continue
                    ix=positions[keep]-begin;rr=r[keep];at=idx[ix]
                    assert not seen[ix].any() and np.array_equal(rr['APP'],read(src,'y')[at])
                    values={'tls_type':tls_profile(rr['QUIC_TLS_EXT_TYPE'])}
                    if name=='trainplus':
                        q,ev=header(rr)
                        values.update(header=q,events=ev,subtype=hcodes(rr['QUIC_SNI']),
                                      day=(rr['TIME_FIRST']//86400).astype('i4'))
                    elif name!='train':values.update(audit_fields(rr['QUIC_SNI']))
                    if full:
                        q,ev=header(rr);values.update(header=q,events=ev,day=(rr['TIME_FIRST']//86400).astype('i4'))
                        ref=np.column_stack([rr[k] for k in EXTRA]).astype('f4')
                        assert np.array_equal(ref,read(src,'extra')[at])
                        # Check packet-level join parity on at least one flow per raw block.
                        xx=rr['PPI'][:1].copy();xx[:,0]=xx[:,0].clip(0,65000);xx[:,2]=xx[:,2].clip(1,1500);xx*=xx[:,1:2]!=0
                        assert np.array_equal(xx,read(src,'X')[at[:1]])
                    for k,a in values.items():
                        if k not in stores:stores[k]=np.lib.format.open_memmap(dst/(k+'.npy'),mode='w+',dtype=a.dtype,shape=(len(idx),*a.shape[1:]))
                        stores[k][ix]=a
                    seen[ix]=True
            if j%60==0:print('restored',node.name,[int(v[-1].sum()) for v in jobs.values()],flush=True)
    for _,(_,__,src,dst,idx,stores,seen) in jobs.items():
        assert seen.all()
        for f in stores.values():f.flush()
        dump(dst/'tls_ready.json',dict(rows=len(idx),source='original' if full else 'medium'))
        if full:dump(dst/'metadata_ready.json',dict(rows=len(idx),source='original'))

if __name__=='__main__':run('full' in sys.argv,'plus' in sys.argv)

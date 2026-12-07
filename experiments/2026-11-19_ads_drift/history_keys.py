"""Map opaque server equality in both public formats. No raw identifiers are saved."""
from history_rows import *
def medium():
    targets={};out={};seen={}
    for name,ids in [('blind',read(P/'cache/blind','id')),('valid',read(folder('valid'),'id')[read(P/'cache/valid','ix')]),('fresh',read(D,'fresh_id'))]:
        order=np.argsort(ids);targets[name]=ids[order],order;out[name]=np.empty(len(ids),'u8');seen[name]=np.zeros(len(ids),bool)
    with tables.open_file(M) as h:
        for node in sorted(h.root.flows._f_iter_nodes(),key=lambda a:a.name):
            ids=node.col('ID');server=node.col('DST_IP')
            for name,(sid,order) in targets.items():
                at=np.searchsorted(sid,ids).clip(0,len(sid)-1);ok=sid[at]==ids;rr=order[at[ok]]
                assert not seen[name][rr].any();seen[name][rr]=True;out[name][rr]=codes(server[ok])
    for name,c in out.items():
        assert seen[name].all();np.save(D/(name+'_host.npy'),c)
def official():
    from zenodo_source import FILES,DIR,parquet_lib
    pq=parquet_lib();ids=read(folder('test'),'id').astype('i8');order=np.argsort(ids);sid=ids[order];out=np.zeros(len(ids),'u8');offset=0
    with tables.open_file(M) as h:
        for item in FILES:
            with zipfile.ZipFile(DIR/item['file']) as archive:
                for name in sorted(n for n in archive.namelist() if re.fullmatch(r'\d{8}\.parquet',n)):
                    table=pq.read_table(io.BytesIO(archive.read(name)),columns=['DST_IP','BYTES'])
                    n=len(table);a,b=np.searchsorted(sid,[offset,offset+n]);ix=order[a:b];rows=sid[a:b]-offset
                    col=table['DST_IP'];node=getattr(h.root.flows,'D'+name[:8],None)
                    if node is not None:
                        sample=node.read(0,min(6,node.nrows));at=sample['ID'].astype('i8')-offset
                        assert np.array_equal(codes(col.take(at).to_pylist()),codes(sample['DST_IP']))
                    assert np.array_equal(table['BYTES'].take(rows).to_numpy().astype('f4'),read(folder('test'),'s')[ix,0])
                    out[ix]=codes(col.take(rows).to_pylist());offset+=n
            print('checked server equality',item['file'],flush=True)
    assert offset==194296462 and (out!=0).all();np.save(D/'test_host.npy',out)
if __name__=='__main__':{'medium':medium,'official':official}[sys.argv[1]]()

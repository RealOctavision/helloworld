"""Recover exact byte counters for 500-label accounting before any blind scoring."""
from shared import *
from metadata import M
import tables
def restore():
    root=P/'cache/blind';ids=read(root,'id');ord=np.argsort(ids);sid=ids[ord];seen=np.zeros(len(ids),bool);s=read(root,'s')
    result=np.zeros(len(ids),'u8')
    with tables.open_file(M) as src:
        for node in src.root.flows._f_iter_nodes():
            rr=node.read();gid=rr['ID'];pos=np.searchsorted(sid,gid).clip(0,len(sid)-1);match=sid[pos]==gid
            if not match.any():continue
            rows=ord[pos[match]];a=rr['BYTES'][match];b=rr['BYTES_REV'][match]
            assert not seen[rows].any() and np.array_equal(a.astype('f4'),s[rows,0]) and np.array_equal(b.astype('f4'),s[rows,1])
            result[rows]=a.astype('u8')+b.astype('u8');seen[rows]=True
    assert seen.all();np.save(root/'bytes.npy',result)
    dump(root/'bytes_ready.json',dict(rows=len(ids),source='M exact 64-bit BYTES plus BYTES_REV'))
if __name__=='__main__':restore()

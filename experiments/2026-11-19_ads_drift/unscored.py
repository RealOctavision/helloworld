"""Prepare portable predictions without reading any reserved response labels."""
from shared import *
from slim import score,package_for
import hashlib,os
def prepare(name):
    root=P/'cache/blind';path=package_for(name);digest=hashlib.sha256(path.read_bytes()).hexdigest()
    flag=root/('unscored_'+name+'.json');output=root/('unscored_'+name+'.npy')
    if flag.exists() and json.loads(flag.read_text())['sha256']==digest:return
    p=score('blind',name).astype('u1');assert len(p)==len(read(root,'X')) and (p<53).all()
    temp=output.with_suffix('.tmp.npy');np.save(temp,p);os.replace(temp,output)
    dump(flag,dict(rows=len(p),sha256=digest,source='raw canonical inputs; no labels were opened'))
if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):
        for n in sys.argv[1:]:prepare(n)

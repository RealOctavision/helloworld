"""Identify aggregate public domain families behind recurrent held-out confusions."""
from shared import *
from metadata import M,hcodes
import tables
import re

def run(part):
    cache=P/'cache'/part;y=read(cache,'y');b=read(cache,'score').argmax(1);h=read(cache,'audit_subtype')
    records={}
    for i,j in PAIRS:
        mask=(y==i)&(b==j)
        for axis in [0,1]:
            keys,counts=np.unique(h[mask,axis],return_counts=True)
            for k,n in zip(keys[np.argsort(-counts)[:8]],np.sort(counts)[::-1][:8]):
                support=np.sum((y==i)&(h[:,axis]==k))
                if n<15 or support<100:continue
                records[i,j,axis,int(k)]=dict(errors=int(n),support=int(support),hash=str(int(k)))
    lookup={(k[2],k[3]) for k in records};hits={}
    with tables.open_file(M) as src:
        for node in sorted(src.root.flows._f_iter_nodes(),key=lambda n:n.name):
            r=node.read()
            doma=np.unique(r['QUIC_SNI'][np.isin(r['APP'],GROUP)])
            keys=hcodes(doma)
            for name,code in zip(doma,keys):
                for axis in (0,1):
                    k=(axis,int(code[axis]))
                    if k not in lookup or k in hits:continue
                    raw=bytes(name).decode('ascii','ignore').lower().strip('.');root='.'.join(raw.split('.')[-2:])
                    if axis==0:desc=root
                    elif root in ('googleapis.com','google.com','gstatic.com','app-measurement.com') and re.fullmatch('[-a-z0-9.]{3,55}',raw):
                        desc=re.sub(r'[0-9]+','#',raw)
                    else:desc='subtype of '+root
                    hits[k]=desc
            if len(hits)==len(lookup):break
    rows=[dict(actual=LABELS[i],prediction=LABELS[j],level='normalized_host' if a else 'last_two_components',
               family=hits.get((a,k),'unresolved'),**v) for (i,j,a,k),v in records.items()]
    dump(P/'scores'/part/'family_names.json',rows)

if __name__=='__main__':run(sys.argv[1] if len(sys.argv)>1 else 'confirm')

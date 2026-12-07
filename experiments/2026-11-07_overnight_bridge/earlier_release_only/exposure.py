"""Check identical canonical 360-byte sequences. Cross-release numeric IDs are diagnostics only."""
from w47_utils import *

def main():
    assert load(HERE/'lock.json')['protocol']==sha(HERE/'PROTOCOL.md')
    with np.load(HERE/'design.npz') as d:
        ids=d['id'];v=d['deployable'];scope=d['y53']>=0
    with np.load(SOURCE) as z:uk,inv=np.unique(keys(z['X']),return_inverse=True)
    binding=load(OLD/'evaluation/secondary_binding.json');idx=OLD/'evaluation/secondary_index';r=load(idx/'index_manifest.json')
    assert r['binding_sha256']==sha(OLD/'evaluation/secondary_binding.json')
    for f,s in r['files'].items():assert sha(idx/f)==s
    target=np.memmap(idx/'keys.v360',mode='r',dtype='V360',shape=(r['rows'],))
    idindex=np.memmap(idx/'ids.i64',mode='r',dtype='<i8',shape=(r['rows'],))
    wide=contains(uk,target)[inv];numeric=contains(ids,idindex)
    src={};groups={};logs=[]
    def reference(group,path,expected,kind='npz',idfile=None):
        path=Path(path);assert path.is_file()
        if path not in src:
            actual=sha(path);assert not expected or actual==expected,(path,expected,actual)
            if kind=='npz':
                with np.load(path) as d:
                    x=d['X'];ii=d['id']
            else:
                x=np.load(path,mmap_mode='r');ii=np.load(idfile,mmap_mode='r')
            hits=np.zeros(len(uk),bool)
            for lo in range(0,len(x),32768):
                vec=keys(x[lo:lo+32768]);pos=np.searchsorted(uk,vec);inside=pos<len(uk);pos=pos[inside]
                hit=uk[pos]==vec[inside];hits[pos[hit]]=True
            id_sorted=np.unique(ii);nh=contains(ids,id_sorted)
            src[path]=hits[inv],nh,len(x),actual
        hit,num,n,digest=src[path];tag=groups.setdefault(group,[np.zeros(len(inv),bool),np.zeros(len(inv),bool)])
        tag[0]|=hit;tag[1]|=num
        logs.append(dict(group=group,source=str(path.relative_to(ROOT)),n=n,sha256=digest,
            w47_shared_ppi_rows=int(hit.sum()),cross_namespace_numeric_id_hits=int(num.sum())))
    with (D/'compact/audit/sources.csv').open() as f:
        for rec in csv.DictReader(f):
            if rec['group'] in ['replay_q1_fit','replay_q1_select']:
                assert rec['select']=='all'
                reference('mixed_'+rec['group'],ROOT/rec['path'],rec['sha256'])
    for s in (301,302):
        rr=load(D/'teacher/extended/pool_lock.json')['fits'][str(s)]
        reference('mixed_expanded_fit',D/f'teacher/extended/fit_{s}.npz',rr['sha256'])
    for p in binding['lineage_pools']:
        name=p.get('X',p.get('path'));idata=ROOT/p['id'] if 'id' in p else None
        reference('all53_fit_candidate' if p['name'].startswith('fit') else 'all53_validation_candidate',
            ROOT/name,binding['artifacts'].get(name),p['format'],idata)
    # March fit and September/November selection in the actual 53-way pipeline.
    bench=SIDE/'2026-11-05_all_services/benchmark/data'
    for m in [202409,202411,202503]:
        ref=bench/f'val_{m}.npz'
        reference('all53_march_refresh_fit' if m==202503 else 'all53_recipe_select',ref,
                  load(SP/'teacher/FROZEN.json')['source_sha256'].get(str(ref.relative_to(ROOT))))
    fam={key:np.logical_or.reduce([v[0] for k,v in groups.items() if k.startswith(key)]) for key in ['mixed','all53']}
    fam_numeric={key:np.logical_or.reduce([v[1] for k,v in groups.items() if k.startswith(key)]) for key in ['mixed','all53']}
    strict=v&~(wide|fam['mixed']|fam['all53'])
    save(HERE/'masks.npz',id=ids,wide=wide,wide_numeric_id=numeric,strict=strict,
        **{k:vs[0] for k,vs in groups.items()},mixed_direct_pool=fam['mixed'],all53_direct_pool=fam['all53'])
    table(HERE/'exposure_sources.csv',logs)
    dump(HERE/'exposure.json',dict(rows=len(ids),input_index_rows=r['rows'],wide_ppi=int(wide.sum()),
        wide_numeric_id_hits=int(numeric.sum()),actual_namespaced_ids_shared=0,
        same_family_ppi_rows={k:int(v.sum()) for k,v in fam.items()},
        same_family_numeric_id_hits={k:int(v.sum()) for k,v in fam_numeric.items()},
        additional_ppi_beyond_wide=int(((fam['mixed']|fam['all53'])&~wide).sum()),
        strict_deployable_total=int(strict.sum()),strict_53_mapped=int((strict&scope).sum()),mask_sha256=sha(HERE/'masks.npz'),
        note='Exact PPI membership in training and model-selection candidate pools includes rows not necessarily sampled by optimizer. Wide index includes all QUICEXT25 XS, plus registered 53 pools. W46 public pretraining flow IDs/PPI not available. W47 and QUICEXT25 independently assigned source identifiers.'))
    print('Overlap',r['rows'],int(wide.sum()),{k:int(v.sum()) for k,v in fam.items()},int(strict.sum()),flush=True)

if __name__=='__main__':main()

from w47_utils import *

def rules(p):
    with p.open() as f:
        out={}
        for r in csv.DictReader(f):
            tag=r['Tag'];assert tag not in out
            out[tag]=set(a.strip().lower() for a in r['Domains'].split(',') if a.strip())
    return out

def main():
    f=load(HERE/'lock.json')
    assert f['protocol']==sha(HERE/'PROTOCOL.md') and f['files'][str(SOURCE.relative_to(ROOT))]==sha(SOURCE)
    s=load(VINTAGE/'policy.json');man=load(VINTAGE/'cohort_manifest.json')
    stats=load(VINTAGE/'stats-week.json');published={k:int(z['saved']) for section in ['apps','backgrounds'] for k,z in stats[section].items()}
    assert sum(published.values())==man['source_rows']==44_187_841
    assert all(man['source_app_counts'].get(k,0)==v for k,v in published.items())
    table_names=s['app_codes'];assert len(table_names)==len(set(table_names.values()))
    lut={v:k for k,v in table_names.items()};curr=names('all53');mixed=names('mixed20')
    assert all(c in curr for c in mixed)
    with np.load(SOURCE) as z:
        app=z['app'];labels=np.array([lut[int(c)] for c in app],dtype='U48')
        ids=z['source_id'];yold=z['y'];known=yold>=0;date=z['date'].astype('i4')
        assert np.array_equal(z['id'],np.char.add('CESNET-QUIC22:',ids.astype(str)))
        assert np.array_equal(known,np.isin(labels,s['classes']))
        assert np.array_equal(labels[known],np.array(s['classes'])[yold[known]])
        assert np.unique(ids).size==len(ids)==200000 and known.sum()==100000
        assert np.array_equal(np.unique(date),np.arange(20221121,20221128))
        x=z['X'];dirs=x[:,1];active=dirs!=0
        assert np.isfinite(x).all() and (x[:,0]>=0).all() and (x[:,0,0]==0).all() and np.all(x[:,2][active]>0)
        assert np.all(x[:,2]<=65535) and np.isin(dirs,[-1,0,1]).all() and not np.any((~active)&(x!=0).any(1))
        assert not np.any(active&(np.cumsum(~active,axis=1)>0))
        valid=(dirs==1).any(1)&(dirs==-1).any(1)&(active.sum(1)>=2)
        rr=keys(x);_,counts=np.unique(rr,return_counts=True)
    y53=np.array([curr.index(n) if n in curr else -1 for n in labels],dtype='i2')
    y20=np.array([mixed.index(n) if n in mixed else -1 for n in labels],dtype='i2')
    save(HERE/'design.npz',id=ids,day=date,app=app,known=known,deployable=valid,y20=y20,y53=y53)
    oldrules=rules(VINTAGE/'servicemap.csv')
    newrules=rules(ROOT/'research/2026-09-22_plan_support/data/servicemap.csv')
    rows=[]
    for label in sorted(set(table_names)|set(curr)):
        mask=labels==label
        assert int(mask.sum())==man['sampled_app_support'].get(label,0)
        paired=label in oldrules and label in newrules
        status=('identical' if oldrules[label]==newrules[label] else 'changed') if paired else 'no comparable domain list'
        rows.append(dict(service=label,w47_code=table_names.get(label,''),ext25_code=curr.index(label) if label in curr else '',
            mixed20_index=mixed.index(label) if label in mixed else '',stratum='known20' if label in s['classes'] else 'outside',
            w47_raw_saved_before_time_quality=published.get(label,0),w47_sample=int(mask.sum()),deployable=int((mask&valid).sum()),
            domain_rule=status,w47_domains=len(oldrules[label]) if label in oldrules else '',ext25_domains=len(newrules[label]) if label in newrules else '',
            domains_added_after_w47='|'.join(sorted(newrules[label]-oldrules[label])) if paired else '',
            domains_removed_after_w47='|'.join(sorted(oldrules[label]-newrules[label])) if paired else ''))
    table(HERE/'crosswalk.csv',rows)
    dump(HERE/'design.json',dict(source_sha256=sha(SOURCE),design_sha256=sha(HERE/'design.npz'),source_rows=man['source_rows'],
        source_rows_outside_start_range=man['excluded_start_date_rows'],only_competitive_quality_checks=man['quality_checked_competitive_rows'],
        input_n=len(ids),bidirectional_n=int(valid.sum()),clip_ipt_rows=int((x[:,0]>65000).any(1).sum()),clip_size_rows=int((x[:,2]>1500).any(1).sum()),
        orig_strata={key:int(a.sum()) for key,a in [('known20',known),('outside',~known)]},
        raw_unique_ppi=len(counts),repeated_ppi_extra_rows=len(ids)-len(counts),repeated_ppi_rows=int(counts[counts>1].sum()),
        observed_mixed=int(np.unique(y20[(y20>=0)&valid]).size),observed_ext53=int(np.unique(y53[(y53>=0)&valid]).size),
        names_missing_current_from_w47=[n for n in curr if n not in table_names],ambiguous_enum_alias=0,
        unmapped_source_labels_present=sorted(set(labels[valid&(y53<0)])),unmapped_source_rows=int((valid&(y53<0)).sum()),
        supported_mixed_rows=int((valid&(y20>=0)).sum()),supported_53_rows=int((valid&(y53>=0)).sum()),
        strata_eligible_population_known=False))
    print('Design',int(valid.sum()),'eligible;',int((valid&(y20>=0)).sum()),'mixed;',int((valid&(y53>=0)).sum()),'53 labels',flush=True)

if __name__=='__main__':main()

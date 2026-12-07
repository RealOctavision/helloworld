"""Two separate command-line phases. Order stage never asks for an application label."""
import tables
from common import *


def date_node(h,date):
    return getattr(h.root.flows,date.strftime('D%Y%m%d'))


def order():
    assert not (HERE/'order.json').exists()
    inventory=read(ROOT/'side_experiments/2026-11-05_all_services/inventory.json')
    assert str(SOURCE.relative_to(ROOT))==inventory['source']
    expected=inventory['source_sha256']
    assert sha(SOURCE)==expected
    records={}
    with tables.open_file(SOURCE,'r') as h:
        for month in MONTHS:
            begin=start(month)
            b0=begin.timestamp()
            b1=(begin+timedelta(days=7)).timestamp()
            names=[];rows=[];ids=[];firsts=[];lasts=[]
            daily=[]
            for offset in range(-1,9):
                date=begin+timedelta(days=offset)
                node=date_node(h,date)
                first=node.read(field='TIME_FIRST');last=node.read(field='TIME_LAST')
                keep=np.flatnonzero(np.isfinite(first)&np.isfinite(last)&(first>=b0)&(last>=first)&(last<b1))
                if offset in (-1,8): assert not len(keep)
                daily.append(dict(node=node.name,total=len(first),eligible=len(keep),minimum_first=float(first.min()),maximum_first=float(first.max())))
                if not len(keep):continue
                ids.append(node.read(field='ID')[keep])
                names.append(np.repeat(int(node.name[1:]),len(keep)))
                rows.append(keep);firsts.append(first[keep]);lasts.append(last[keep])
            pool={k:np.concatenate(v) for k,v in [('node',names),('row',rows),('id',ids),('first',firsts),('last',lasts)]}
            assert len(np.unique(pool['id']))==len(pool['id'])
            assert len(np.unique((pool['first']//86400).astype('i8')))==7
            paths={}
            for salt in SAMPLES:
                take=order_by_hash(pool['id'],salt)[:256]
                dest=HERE/f'order_{month}_{salt}.npz'
                np.savez_compressed(dest,**{k:v[take] for k,v in pool.items()})
                paths[dest.name]=sha(dest)
            records[str(month)]=dict(population=len(pool['id']),ordered=paths,calendar_checks=daily,fields=['ID','TIME_FIRST','TIME_LAST'])
    dump('order.json',dict(asof=stamp(),source=expected,plan=sha(HERE/'PLAN.md'),code={name:sha(HERE/name) for name in ('acquire.py','common.py')},months=records,queried_labels=0))


def reveal():
    assert not (HERE/'purchases.json').exists()
    locked=read(HERE/'order.json')
    assert locked['plan']==sha(HERE/'PLAN.md')
    assert all(sha(HERE/n)==v for n,v in locked['code'].items())
    prior=old_prior()
    rare=prior<1/53
    nums={}
    rows=[]
    allids=[]
    with tables.open_file(SOURCE,'r') as h:
        for month in MONTHS:
            ids_by_salt=[];art={}
            for salt in SAMPLES:
                orderfile=HERE/f'order_{month}_{salt}.npz'
                assert sha(orderfile)==locked['months'][str(month)]['ordered'][orderfile.name]
                with np.load(orderfile) as z:
                    node,row,ids=[z[k] for k in ('node','row','id')]
                assert len(ids)==len(np.unique(ids))==256
                y=np.empty(256,'i8');keys=np.empty(256,'V16')
                for number in np.unique(node):
                    ix=np.flatnonzero(node==number)
                    tab=getattr(h.root.flows,'D'+str(number))
                    np.testing.assert_array_equal(tab.read_coordinates(row[ix],field='ID'),ids[ix])
                    y[ix]=tab.read_coordinates(row[ix],field='APP')
                    keys[ix]=ppi_keys(tab.read_coordinates(row[ix],field='PPI'))
                inside=(y>=0)&(y<53)
                counts=np.bincount(y[inside],minlength=53)
                posterior=(256*prior+counts)/(256+inside.sum())
                np.testing.assert_allclose(posterior.sum(),1)
                assert np.all(posterior>0)
                dest=HERE/f'paid_{month}_{salt}.npz'
                np.savez_compressed(dest,id=ids,observed=y,ppi_key=keys,counts=counts,prior=prior,posterior=posterior)
                ids_by_salt.append(ids)
                art[dest.name]=sha(dest)
                rows.append(dict(month=month,salt=salt,paid=len(y),inside_53=int(inside.sum()),
                                 outside=int((~inside).sum()),seen=int((counts>0).sum()),unseen=int((counts==0).sum()),
                                 rare_total=int(rare.sum()),rare_unseen=int(((counts==0)&rare).sum()),H_count=int(counts[H]),
                                 prior_shift_TV=float(abs(posterior-prior).sum()/2)))
            concat=np.concatenate(ids_by_salt)
            nums[str(month)]=dict(spent_per_repetition=256,unique_between_alternatives=len(np.unique(concat)),
                                  repeated_across_alternatives=int(len(concat)-len(np.unique(concat))),paid=art)
            allids.append(concat)
    assert not len(np.intersect1d(*allids))
    csv_write('purchases.csv',rows)
    dump('purchases.json',dict(asof=stamp(),order_sha=sha(HERE/'order.json'),old_prior_sha=sha(CONFIG),months=nums,
                               summary_sha=sha(HERE/'purchases.csv'),conditional_labels='APP at exactly 256 paid IDs per month and salt',
                               rare_source_definition='old prior below 1/53'))

if __name__=='__main__':
    {'order':order,'reveal':reveal}[sys.argv[1]]()

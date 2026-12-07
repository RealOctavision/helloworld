"""The only purchase operation, solely on precommitted row coordinates."""
import json
from datetime import datetime,timezone
import numpy as np
import tables
from settings import *
from candidates import unpack_rows


def main():
    order = json.loads((PD/'ordering.json').read_text())
    assert digest(PD/'candidates.json')==order['candidate_manifest_sha256']
    if (PD/'purchases.json').exists():
        done=json.loads((PD/'purchases.json').read_text())
        assert done['order_sha256']==digest(PD/'ordering.json')
        for f,h in done['files'].items():assert digest(PD/f)==h
        print('Verified previous purchase ledger');return
    ids_paid = []
    lut = np.full(256,-1,'i2')
    lut[cohorts()['codes']] = np.arange(20)
    ledger = []
    files = {}
    with tables.open_file(SOURCE) as h:
        for seed in SEEDS:
            source = PD/f'candidates_{seed}.npz'
            with np.load(source) as d:
                for policy in POLICIES:
                    p = PD/f'ordered_{seed}_{policy}.npz'
                    assert order['files'][p.name]==digest(p)
                    with np.load(p) as sel:
                        ss = sel['selected']
                        np.testing.assert_array_equal(sel['id'],d['id'][ss])
                    read_ids = unpack_rows(h,d['node'][ss],d['record'][ss],'ID',(),np.uint32)
                    np.testing.assert_array_equal(read_ids,d['id'][ss])
                    paid = unpack_rows(h,d['node'][ss],d['record'][ss],'APP',(),np.uint16)
                    label = lut[paid]
                    ids_paid.append(read_ids)
                    out = PD/f'paid_{seed}_{policy}.npz'
                    write_npz(out,id=read_ids,hash=d['hash'][ss],X=d['X'][ss],y=label,app=paid,first=d['first'][ss],last=d['last'][ss])
                    files[out.name]=digest(out)
                    for b in BUDGETS:
                        ys = label[:b]; count = np.bincount(ys[ys>=0],minlength=20)
                        ledger.append(dict(seed=seed,policy=policy,purchased=b,eligible_fit=int(count.sum()),
                            outside_paid=int((ys<0).sum()),covered=int((count>0).sum()),selection_queries=0,
                            per_class_fit=count.tolist()))
    write_json(PD/'purchases.json',dict(order_sha256=digest(PD/'ordering.json'),files=files,
        created_utc=datetime.now(timezone.utc).isoformat(),ledger=ledger,unique_across_all_designs=np.unique(np.concatenate(ids_paid)).size,
        note='Each arm charged B irrespective of inter-arm shared reads. Labels of prefixes restricted at fit time.'))
    print('Purchased',len(ledger),'nested conditions',flush=True)


if __name__=='__main__':
    main()

"""Pack the frozen 89.81% split and the midterm XS test without changing row order."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import sys
import zipfile

import numpy as np

H = Path(__file__).resolve().parent
E0 = Path('<project>/experiments')
E = E0
MATCH = E / '2026-11-18_final_headtohead'
TARGET = E / '2026-11-15_target90_colab'
WEAK = E / '2026-11-15_weak8_colab'
XS = E / '2026-11-15_overnight53_local/data'
FRESH = E / '2026-11-18_report_followup/remote/fresh'
MID = E / '2026-11-21_midterm_all_months'


def read(folder, key):
    return np.load(folder / (key + '.npy'), mmap_mode='r')


def meta(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def priority(ids):
    z = ids.astype('u8') + np.uint64(202611150053)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xbf58476d1ce4e5b9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94d049bb133111eb)
    return (z ^ (z >> np.uint64(31))).astype('f8') / 2**64


def main(out):
    out.mkdir(exist_ok=True, parents=True)
    p = meta(MID/'protocol.json')
    cohorts = dict(p['cohorts'], **meta(MID/'all53/protocol.json')['cohorts'])
    data = TARGET/'data'
    base = meta(TARGET/'runs/fresh_position_100000_with_ipt_s815/protocol.json')
    tree = meta(WEAK/'runs/stats_with_ipt_d9_r400_augmented/protocol.json')
    months = p['months']
    base_n = meta(MATCH/'base/ready.json')['rows']
    assert np.array_equal(read(MATCH/'train','id')[:base_n],read(MATCH/'base','id')[read(TARGET/'large','train_cap100000')])
    cal_ids = read(MATCH/'calibration','id')
    assert np.array_equal(read(data,'id')[read(data,'calibration_indices')],cal_ids)
    cp = read(data,'id')[read(data,'calibration_probe')]
    basecal = np.isin(cal_ids, cp)
    assert np.array_equal(cal_ids[basecal],cp)
    prior = meta(TARGET/'large/manifest.json')['train_support']
    q = np.sqrt(prior) / np.sqrt(prior).sum()
    assert np.allclose(q,meta(WEAK/'runs/context_stats_with_ipt/protocol.json')['sample_prior'],rtol=1e-13)
    manifest = dict(cohorts=cohorts, months=months, base=base, tree=tree, base_n=base_n,
                    train_population=prior, splits={}, parts=[])
    raw = {}
    for name in ['train','calibration','base_valid','selection','test']:
        folder = {'base_valid':data, 'xs_test':XS}.get(name,MATCH/name)
        subset = {'base_valid':(data,'selection_probe'),'xs_test':(XS,'test_indices')}.get(name)
        ix = read(*subset) if subset else None
        ids = read(folder,'id')
        selids = ids[ix] if ix is not None else ids
        digest = hashlib.sha256(np.asarray(selids,dtype='<i8')).hexdigest()
        if (folder/'ready.json').exists(): assert digest == meta(folder/'ready.json')['id_sha256']
        if name == 'train': assert digest == tree['train_ids_sha256']
        if name == 'xs_test': assert (read(XS,'split')[ix] == 3).all()
        probe = (priority(ids)<.25) if name in ('calibration','selection') else None
        x, y = read(folder,'X'), read(folder,'y')
        if name == 'xs_test':
            stats = np.load('/private/tmp/capstone-all53-20261121/joined.npy',mmap_mode='r')
        elif name != 'base_valid':
            stats = read(folder,'s')
        else:
            stats = None
        month = read(FRESH if name=='test' else XS,'month') if name in ['test','xs_test'] else None
        raw[name] = (x,y,ix,stats,month,probe)
        sy = y[ix] if ix is not None else y
        manifest['splits'][name] = dict(rows=len(selids),id_sha256=digest,
                                         support=np.bincount(sy,minlength=53).tolist())
    def pack(spec):
        name,lo,hi = spec
        x,y,ix,s,m,probe = raw[name]
        sl = ix[lo:hi] if ix is not None else slice(lo,hi)
        xx = x[sl]
        size = (xx[:,2]*xx[:,1]).astype('i2')
        ipt = xx[:,0].astype('u2')
        assert np.array_equal(np.sign(size),xx[:,1]) and np.array_equal(abs(size),xx[:,2]) and np.array_equal(ipt,xx[:,0])
        fields = dict(size=size,ipt=ipt,y=y[sl].astype('u1'))
        if s is not None: fields['s']=s[sl].astype('f4',copy=False)
        if m is not None:
            mi = np.searchsorted(months,m[sl])
            assert np.array_equal(np.asarray(months)[mi],m[sl])
            fields['month']=mi.astype('u1')
        if probe is not None: fields['probe']=probe[sl]
        if name=='calibration':fields['basecal']=basecal[sl]
        dest=out/f'pack_{name}_{lo:08d}.npz'
        with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
            for key,val in fields.items():
                with z.open(key+'.npy','w') as handle:
                    np.lib.format.write_array(handle,np.ascontiguousarray(val),allow_pickle=False)
        return dict(name=dest.name,split=name,lo=lo,hi=hi,sha256=sha(dest))
    chunks = [(s,lo,min(lo+120000,v['rows'])) for s,v in manifest['splits'].items() for lo in range(0,v['rows'],120000)]
    with ThreadPoolExecutor(5) as pool:
        manifest['parts']=list(pool.map(pack,chunks))
    for dest in (out,):
        (dest/'protocol.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    print('Prepared',len(chunks),'shards',flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]))

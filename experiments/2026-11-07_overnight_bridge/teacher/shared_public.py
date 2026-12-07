"""Memoize the byte-identical frozen public TCNET branch across separately trained cells."""
from pathlib import Path
import numpy as np
import torch
import matrix as m
import evaluate as ev

OUT=Path(__file__).resolve().parent/'shared_public_cache'
Original=ev.MatrixModel
original_get=ev.get_data
ctx={}


def load_data(split):
    out=original_get(split);ctx.clear();ctx.update(split=split,ids=out[3],source=out[5])
    return out


@torch.inference_mode()
def public_arrays(model,x):
    split=ctx['split'];dest=OUT/f'{split}.npy';bio=OUT/f'{split}.json';OUT.mkdir(exist_ok=True)
    if bio.exists():
        meta=m.q.read(bio)
        assert meta['id_sha']==m.rowhash(ctx['ids']) and meta['source']==ctx['source'] and meta['public']==m.q.PUBHASH
        assert meta['sha']==m.q.sha(dest)
    else:
        tmp=dest.with_suffix('.tmp')
        mm=np.lib.format.open_memmap(tmp,mode='w+',dtype='f4',shape=(len(x),992))
        for lo in range(0,len(x),2048):
            for i in range(lo,min(lo+2048,len(x)),192):
                hi=min(i+192,lo+2048,len(x))
                raw=torch.as_tensor(np.array(x[i:hi],dtype='f4',copy=True))
                a,t=model.extractor.one(model.extractor.pub.backbone,raw)
                mm[i:hi]=torch.cat([a,*t],dim=1).numpy()
        mm.flush();del mm;tmp.replace(dest)
        m.q.dump(bio,dict(source=ctx['source'],id_sha=m.rowhash(ctx['ids']),public=m.q.sha(m.q.PUBLIC),sha=m.q.sha(dest),n=len(x)))
    return np.load(dest,mmap_mode='r')


class Cached(Original):
    @torch.inference_mode()
    def predict(self,x):
        if 'features' not in ctx:ctx['features']=public_arrays(self,x)
        bank=ctx['features'];assert bank.shape==(len(x),992)
        orig=self.extractor.one
        offset=0
        def one(model,tensor):
            nonlocal offset
            if model is not self.extractor.pub.backbone:return orig(model,tensor)
            old=offset;offset+=len(tensor)
            t=torch.from_numpy(np.array(bank[old:offset],dtype='f4',copy=True))
            return t[:,:448],(t[:,448:736],t[:,736:])
        self.extractor.one=one
        try:p=super().predict(x)
        finally:self.extractor.one=orig
        assert offset==len(x)
        # Same hard predictions as a fresh inference, on both a contiguous
        # early chunk and one late chunk. No runtime or output tolerances.
        for lo in (0, max(0,(len(x)//2048-1)*2048)):
            v=super().predict(x[lo:lo+2048])
            for k in v:np.testing.assert_array_equal(v[k],p[k][lo:lo+2048])
        return p


def activate():
    ev.get_data=load_data;ev.MatrixModel=Cached

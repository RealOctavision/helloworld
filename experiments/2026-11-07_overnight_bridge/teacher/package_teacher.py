"""Export and verify a self-contained MODEL STATE bundle. Shared runtime/code installed separately."""
from pathlib import Path
import argparse
import io
import json
from zipfile import ZIP_STORED, ZipFile, ZipInfo
import hashlib
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
SRC=ROOT/'side_experiments/2026-11-05_mixed_nongoogle_transfer'
sys.path.insert(0,str(SRC))
import common as q
import tree as tree_runtime


def digest_bytes(b):return hashlib.sha256(b).hexdigest()


class PackedTeacher:
    """Inference reads the provided archive; historic data and model state are unnecessary."""
    def __init__(self,path):
        with ZipFile(path) as z:
            self.meta=json.loads(z.read('manifest.json')); fb=z.read('forest.npz');nb=z.read('neural.pt')
        assert digest_bytes(fb)==self.meta['tree_sha'] and digest_bytes(nb)==self.meta['neural_sha']
        s=torch.load(io.BytesIO(nb),map_location='cpu',weights_only=True)
        c=len(self.meta['classes'])
        deep=q.lib.Teacher(c);deep.backbone.load_state_dict(s['q1_encoder']);deep.head.load_state_dict(s['q1_linear']);deep.eval()
        public=q.lib.Teacher(c);public.backbone.load_state_dict(s['public_encoder']);public.eval()
        self.extractor=q.TemporalFeatures.__new__(q.TemporalFeatures)
        self.extractor.deep=deep;self.extractor.pub=public;self.extractor.proj=s['projection']
        self.mean=s['mean'].numpy();self.std=s['std'].numpy()
        self.head={}
        for k in ('q1_head','replay_head','extra_head'):
            if k in s:
                net=q.FeatureHead(len(self.mean),c);net.load_state_dict(s[k]);self.head[k]=net.eval()
        with np.load(io.BytesIO(fb)) as a:
            self.forest=tree_runtime.Forest.__new__(tree_runtime.Forest)
            self.forest.c=int(a['classes'])
            self.forest.arrays=[np.ascontiguousarray(a[k]) for k in ('root','feature','threshold','left','right','value')]
        self.forest.native=tree_runtime.phase.old.load_native()

    @torch.inference_mode()
    def prob(self,x):
        from torch.nn import functional as F
        m=self.meta
        output=[]
        for lo in range(0,len(x),1024):
            raw=np.asarray(x[lo:lo+1024],dtype='f4')
            f,p0=self.extractor.extract(raw)
            val=torch.from_numpy((f-self.mean)/self.std)
            head={k:torch.cat([net(b).softmax(1) for b in val.split(512)]).numpy() for k,net in self.head.items()}
            p=m['q1_mix']*head['q1_head']+(1-m['q1_mix'])*p0
            tree=q.softmax(self.forest.logits(tree_runtime.features(raw)))
            p=((1-m['tree_mix'])*p+m['tree_mix']*tree).astype('f4')
            p=(1-m['replay_mix'])*p+m['replay_mix']*head['replay_head']
            if 'extra_head' in self.head:p=(1-m['extra_mix'])*p+m['extra_mix']*head['extra_head']
            output.append(p)
        return np.concatenate(output) if output else np.empty((0,len(m['classes'])),dtype='f4')

    def predict(self,x):return self.prob(x).argmax(1)


def export(path,seed,family):
    import extended as e
    import matrix as m
    t=e.Teacher(seed,family);base=t.base;old=base.old.base
    assert family=='baseline' or t.bank in e.BANKS
    state=dict(public_encoder=old.extractor.pub.backbone.state_dict(),q1_encoder=old.deep.backbone.state_dict(),
               q1_linear=old.deep.head.state_dict(),q1_head=old.head.state_dict(),replay_head=base.head.state_dict(),
               projection=old.extractor.proj,mean=base.mean,std=base.std)
    np.testing.assert_array_equal(old.state['mean'].numpy(),base.mean.numpy())
    np.testing.assert_array_equal(old.state['std'].numpy(),base.std.numpy())
    if family!='baseline':state['extra_head']=t.head.state_dict()
    out=io.BytesIO();torch.save(state,out);nb=out.getvalue()
    rec=q.read(m.SRC/f'tree_{seed}.json');tree=m.SRC/rec['file'];fb=tree.read_bytes()
    assert digest_bytes(fb)==rec['sha256']
    meta=dict(version=1,seed=seed,family=family,classes=q.read(m.SRC/'data.json')['classes'],
              q1_mix=old.mix,replay_mix=base.alpha,tree_mix=base.old.alpha,extra_mix=t.mix,
              input='canonical first 30 packets, N x 3 x 30',tree_sha=digest_bytes(fb),neural_sha=digest_bytes(nb),
              selection=q.sha(e.OUT/'champion_lock.json'),
              runtime_sha={'tcnet':q.sha(Path(q.lib.__file__)),'readout':q.sha(Path(q.__file__)),
                           'phase_features':q.sha(Path(tree_runtime.phase.__file__)),
                           'forest':q.sha(Path(tree_runtime.__file__)),'base_features':q.sha(Path(tree_runtime.phase.old.__file__))})
    manifest=(json.dumps(meta,sort_keys=True,separators=(',',':'))+'\n').encode()
    tmp=path.with_suffix('.tmp')
    with ZipFile(tmp,'w',compression=ZIP_STORED,allowZip64=True) as z:
        for name,b in [('manifest.json',manifest),('neural.pt',nb),('forest.npz',fb)]:
            entry=ZipInfo(name,(1980,1,1,0,0,0));entry.compress_type=ZIP_STORED;z.writestr(entry,b)
    tmp.replace(path)
    with np.load(m.VAL) as a:
        y=a['y'];ix=np.concatenate([np.flatnonzero(y==c)[:16] for c in range(20)])
        x=a['X'][ix]
    original=t.prob(x);packed=PackedTeacher(path).prob(x)
    diff=float(np.max(np.abs(original-packed)))
    np.testing.assert_allclose(original,packed,atol=1e-5,rtol=1e-5)
    assert not np.any(original.argmax(1)!=packed.argmax(1))
    return dict(seed=seed,family=family,archive_bytes=path.stat().st_size,archive_sha=q.sha(path),
                neural_bytes=len(nb),forest_bytes=len(fb),manifest_bytes=len(manifest),
                archive_header_bytes=path.stat().st_size-len(nb)-len(fb)-len(manifest),
                verified_inputs=len(x),max_probability_diff=diff,argmax_diff=0)


def main():
    import matrix as m
    m.setup()
    out=HERE/'extended/deployment';out.mkdir(exist_ok=True)
    rows=[]
    for seed in (301,302):
        for family in ('baseline','champion'):
            rows.append(export(out/f'{family}_{seed}.zip',seed,family))
    q.dump(out/'receipt.json',dict(rows=rows,script_sha=q.sha(Path(__file__)),
           policy='Actual whole model-state ZIP_STORED length per standalone seed model. Neural torch archive is uncompressed; forest uses its existing compressed array representation. Normalizers, fixed projections, active state, blend coefficients and service names included once. Python/Torch/NumPy/CESNET runtimes, shared source/native kernels and intermediate activations excluded. Do not interpret as peak RAM.'))
    print([(r['seed'],r['family'],r['archive_bytes'],r['max_probability_diff']) for r in rows])


if __name__=='__main__':main()

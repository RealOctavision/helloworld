"""Count active serving neural components once and report exported tree structure."""
from pathlib import Path
import numpy as np
import matrix as m
import extended as e


def main():
    rows={}
    for seed in m.SEEDS:
        a=e.Teacher(seed,'champion')
        t=e.r.rc.Teacher('mixed20',seed)
        old=t.old.base
        parts={'public_TCNET_encoder':old.extractor.pub.backbone,'Q1_TCNET_encoder':old.deep.backbone,
               'Q1_linear_448_to_20':old.deep.head,'Q1_features_MLP':old.head,'replay_MLP':t.head}
        named={};seen=set()
        for name,net in parts.items():
            here={id(p):p for p in net.parameters()}
            assert not seen.intersection(here)
            named[name]=sum(p.numel() for p in here.values());seen.update(here)
        oldsize=sum(named.values())
        if a.bank in e.BANKS:named['selected_extra_Q1_MLP']=sum(p.numel() for p in a.head.parameters())
        tree=m.q.read(m.SRC/f'tree_{seed}.json');fp=m.SRC/tree['file']
        with np.load(fp) as z:
            feature=z['feature'];roots=z['root']
        rows[str(seed)]=dict(neural_modules=named,old_neural_parameters=oldsize,new_neural_parameters=sum(named.values()),
            Q1_neural_blend=old.mix,tree_mix=t.old.alpha,replay_mix=t.alpha,extra_mix=a.mix,
            exported_tree_file=fp.name,tree_bytes=fp.stat().st_size,trees=len(roots),internal_nodes=int((feature>=0).sum()),
            leaves=int((feature<0).sum()),tree_sha256=m.q.sha(fp))
    m.q.dump(m.HERE/'extended/serving_resources.json',dict(rows=rows,champion=m.q.sha(e.OUT/'champion_lock.json'),
        units='Unique active neural parameters counted in addition to the hard-label gradient boosted tree. Static projection/normalizer/cache bytes and native runtime are outside parameter counts. Model files can include more serialization bytes.'))


if __name__=='__main__':m.setup();main()

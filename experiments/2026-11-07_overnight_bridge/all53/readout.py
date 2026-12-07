"""Apply matched neural readouts with a shared pass of the same fixed parent student."""
from pathlib import Path
import numpy as np
import torch
import paired as p
from student_predictor import tokens, DEF

class StudentFamily:
    def __init__(self, name, seed):
        record = p.core.read(p.HERE/f'{name}_{seed}.json')
        base = record['base']
        assert p.core.sha(base['path']) == base['sha256']
        self.name = name
        self.view = p.original.ph.MiddleViews(p.original.load_model(base['path']).eval(), name=='student447')
        self.heads = {}
        old = p.core.read(p.LEGACY/'students/selected.json')['models'][name]
        assert old['mode']=='pattern'
        assert old['strength'] == p.FRACTION[name]
        archived = old['runs'][str(seed)]
        files = [(arm,p.HERE/info['file'],info['sha256']) for arm,info in record['arms'].items()]
        files.append(('archived',Path(archived['head_path']),archived['head_sha256']))
        for role,path,expected in files:
            assert p.core.sha(path)==expected
            state=torch.load(path,weights_only=True,map_location='cpu')
            head=p.original.PatternReadout(name,len(state['mean'])).eval()
            head.load_state_dict(state['model'])
            self.heads[role]=(head,state['mean'],state['std'])
    @torch.inference_mode()
    def predict(self, x, arms=None):
        arms=list(self.heads) if arms is None else arms
        result={arm:[] for arm in arms}
        for i in range(0,len(x),256):
            tx=torch.from_numpy(np.array(x[i:i+256],dtype='f4',copy=True))
            base,features=self.view.forward(tx)
            codes=tokens(tx,DEF[self.name][0])
            for role in arms:
                head,mean,std=self.heads[role]
                delta=head(((features-mean)/std).clamp(-8,8),codes)
                result[role].append((base+p.FRACTION[self.name]*delta).softmax(1).numpy())
        return {arm:np.concatenate(parts) for arm,parts in result.items()}
    def close(self):
        self.view.close()

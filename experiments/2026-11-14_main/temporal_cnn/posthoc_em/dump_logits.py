"""Inference only from four frozen main-study checkpoints; no optimization calls."""
from pathlib import Path
import hashlib,json,sys,time
import numpy as np
import torch
H=Path(__file__).resolve().parent;C=H.parent;ROOT=C.parents[2]
sys.path.insert(0,str(C/'sources'))
from cnn_comparison import Classifier,state_digest

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

@torch.inference_mode()
def infer(model,x):
    model.eval();z=[]
    for i in range(0,len(x),512):
        z.append(model(torch.as_tensor(x[i:i+512],dtype=torch.float32,device='mps')).cpu().numpy())
    z=np.concatenate(z);assert z.dtype==np.float32 and np.isfinite(z).all();return z

def main():
    assert torch.backends.mps.is_available()
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    p=json.loads((H/'protocol.json').read_text());assert sha(Path(__file__).resolve())==p['code_hashes']['dump_logits.py']
    for path,value in p['input_hashes'].items():assert sha(ROOT/path)==value,path
    (H/'logits').mkdir(exist_ok=True);records={};val=dict(np.load(C/'bundle/validation.npz'))
    for seed in p['seeds']:
        for arm in [p['primary_arm'],p['secondary_arm']]:
            name=f'{arm}_s{seed}';start=time.perf_counter();model=Classifier(C/'bundle/public_checkpoint.pth',seed,arm).to('mps').eval()
            model.load_state_dict(torch.load(C/f'training/{name}/best.pt',weights_only=True,map_location='cpu')['model'])
            before=state_digest(model);saved=np.load(C/f'training/{name}/validation_predictions.npz')
            assert np.array_equal(saved['id'],val['id']) and np.array_equal(saved['y'],val['y'])
            fresh=infer(model,val['X']);difference=float(np.abs(fresh-saved['logits']).max())
            assert difference<0.002, ('CUDA/MPS validation mismatch',name,difference)
            record=dict(validation_max_logit_difference_cuda_mps=difference,
                validation_argmax_changes=int((fresh.argmax(1)!=saved['logits'].argmax(1)).sum()),tests={})
            for month in p['months']:
                test=dict(np.load(C/f'tests/test_{month}.npz'));logits=infer(model,test['X'])
                old=np.load(C/f'evaluation/{name}_{month}_predictions.npz')
                assert np.array_equal(old['id'],test['id']) and np.array_equal(old['y'],test['y'])
                path=H/f'logits/{name}_{month}.npz';np.savez_compressed(path,id=test['id'],logits=logits)
                record['tests'][month]=dict(rows=len(logits),argmax_changes_vs_cuda=int((logits.argmax(1)!=old['pred']).sum()),sha256=sha(path))
                print('inferred',name,month,record['tests'][month],flush=True)
            assert state_digest(model)==before
            record.update(state_unchanged=True,seconds=time.perf_counter()-start);records[name]=record
            (H/'inference_verification.json').write_text(json.dumps(dict(device='mps',torch=str(torch.__version__),numpy=np.__version__,models=records),indent=2)+'\n')
            del model;torch.mps.empty_cache()
    for path,value in p['input_hashes'].items():assert sha(ROOT/path)==value,path
    print('INFERENCE_COMPLETE_INPUTS_UNCHANGED',flush=True)

if __name__=='__main__':main()

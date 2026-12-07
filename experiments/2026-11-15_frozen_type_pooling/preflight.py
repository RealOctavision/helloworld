"""Source-only implementation checks, before protocol freeze or target scoring."""
import json, time
import numpy as np
import torch
from torch.nn import functional as F
from run import O, OLD, TYPES, R, sha, dump, masks, pool, batch_features, shuffled_q, make_model, fit_head

torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)
p = json.loads((TYPES/'protocol.json').read_text())
p['backbones'] = {k:v['best_sha256'] for k,v in p['baseline_checkpoints'].items()}
z = dict(np.load(TYPES/'prepared/train_202501_s801.npz'))
v = dict(np.load(TYPES/'prepared/val_202501.npz'))
model = make_model(202501, 801, p, 'cpu')
x = torch.tensor(z['X'][:128],dtype=torch.float32)
q = torch.tensor(z['qp'][:128])
rq = torch.tensor(shuffled_q(z,801,2025011)[:128])
with torch.no_grad():
    f = batch_features(model,x,q,rq)
    original = model(x)
    difference = float((model.head(f['global'])-original).abs().max())
    assert difference == 0
    assert torch.equal(f['typed'][:,-4:], f['shuffled'][:,-4:])
    # Independent numpy masked average for source data, including all multi-membership cases.
    b = model.backbone
    e = torch.cat((b.packet_ipt_nn_embedding(torch.bucketize(x[:,0].contiguous(),b.ipt_bins)),
                   (x[:,1]>0).int().unsqueeze(-1),(x[:,1]<0).int().unsqueeze(-1),
                   b.packet_size_nn_embedding(x[:,2].int())),2).numpy()
    mask = masks(x,q).numpy()
    manual = np.zeros((128,4,32),dtype=np.float32)
    for i in range(128):
        for k in range(4):
            if mask[i,k].any(): manual[i,k] = e[i,mask[i,k]].mean(0)
    pool_error = float(np.abs(manual.reshape(128,128)-f['typed'][:,448:576].numpy()).max())
    assert pool_error < 1e-5
    # Synthetic coalescence, padding, empty groups, and fixed interval boundaries.
    sx = torch.zeros(1,3,30); sx[0,1,:4]=1
    sq = torch.zeros(1,30,dtype=torch.uint8); sq[0,:4]=torch.tensor([131,133,130,128])
    sm = masks(sx,sq)
    assert sm.sum(-1).tolist() == [[2,1,2,1]]
    se = torch.arange(30,dtype=torch.float32)[None,None,:].expand(1,32,30)
    sp = pool(se,sm)
    assert torch.allclose(sp[0,:128].reshape(4,32)[:,0],torch.tensor([.5,1.,1.,3.]))
    sx[0,1,:] = 0
    assert not pool(se,masks(sx,sq)).any()
    sx[0,1,:] = 1
    assert masks(sx,sq,True).sum(-1).tolist() == [[8,8,7,7]]
    model.to('mps')
    mf = batch_features(model,x.to('mps'),q.to('mps'),rq.to('mps'))
    gpu_error = max(float((mf[a].cpu()-f[a]).abs().max()) for a in f)
    assert gpu_error < .002
    assert not model.training and not any(t.requires_grad for t in model.parameters())
    # Full source cache for short head optimization smoke test; no target data read.
from run import extract
tf = extract(model,z,801,2025011,'mps')
vf = extract(model,v,801,2025012,'mps')
start = time.perf_counter()
short = {'lr':.001,'weight_decay':.0001,'batch_size':128,'epochs':2,'warmup_epochs':1}
h, record = fit_head(tf['typed'].clone(),vf['typed'].clone(),torch.tensor(z['y']),torch.tensor(v['y']),model.head,801,short)
result = dict(original_forward_exact=True, independent_numpy_pool_error=pool_error,
              CPU_MPS_feature_max_error=gpu_error, coalescence_padding_empty_groups_segments_verified=True,
              shuffled_multisets_and_presence_preserved=True, frozen_parameters_and_eval_mode=True,
              two_epoch_head_seconds=time.perf_counter()-start, initial_head_error=record['initial_logit_max_error'],
              no_target_data_read=True)
dump(O/'preflight.json',result)
print(json.dumps(result,indent=2))

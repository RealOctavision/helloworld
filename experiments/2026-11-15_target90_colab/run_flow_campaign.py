from pathlib import Path
import subprocess,sys,time,json
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from core import setup,dump,Classifier
from flow_core import FlowClassifier
import torch,numpy as np
setup(4)
# Check initial equivalence and nontrivial exclusion of both timing channels.
xx=torch.as_tensor(np.load(HERE/'data/X.npy',mmap_mode='r')[:64].copy(),dtype=torch.float32,device='cuda')
ss=torch.as_tensor(np.load(HERE/'data/flowstats37.npy',mmap_mode='r')[:64].copy(),device='cuda')
checks=[]
for arm in ['no_ipt','with_ipt']:
    ck=torch.load(HERE/'warmstart'/f'{arm}.pt',map_location='cpu',weights_only=True)
    base=Classifier(1815,arm,'mlp','scratch','train').cuda().eval();base.load_state_dict(ck['state'])
    m=FlowClassifier(1815,arm).cuda().eval();miss,extra=m.load_state_dict(ck['state'],strict=False)
    assert not extra and all(k.startswith('flow') for k in miss)
    with torch.inference_mode():
        assert torch.equal(base(xx),m(xx,ss))
        if arm=='no_ipt':
            torch.nn.init.normal_(m.flow[-1].weight,std=.1)
            q=xx.clone();q[:,0]=torch.rand_like(q[:,0])*65000
            r=ss.clone();r[:,20:]=torch.rand_like(r[:,20:])*10000
            assert torch.equal(m(xx,ss),m(q,r))
    checks.append(dict(arm=arm,initial_predictions_identical=True,nonzero_branch_timing_invariance=arm=='no_ipt'))
    del base,m
dump(HERE/'flow_smoke.json',dict(checks=checks))
while not (HERE/'stage1_complete.json').exists():time.sleep(15)
while not (HERE/'fresh_first_done.json').exists():time.sleep(15)
for mode in ['zero','full']:
    for arm in ['no_ipt','with_ipt']:
        name=f'flow_{mode}_30000_{arm}_s1815';run=HERE/'runs'/name
        if not (run/'complete.json').exists():
            args=[sys.executable,'-u',str(HERE/'flow_train.py'),'--name',name,'--arm',arm,'--readout','mlp',
                '--warmstart',str(HERE/'warmstart'/f'{arm}.pt'),'--source','large','--cap','30000',
                '--steps','12000','--seed','1815','--batch','128','--lr','.00005','--flow-lr','.0005',
                '--bn-mode','train','--device','cuda','--eval-every','4000','--threads','4','--stats-mode',mode]
            print('FLOW_LAUNCH',name,flush=True);subprocess.run(args,cwd=HERE,check=True)
        if not (HERE/'full_selection'/name/'selection.json').exists():
            subprocess.run([sys.executable,'-u',str(HERE/'flow_calibrate_full.py'),str(run),'--device','cuda','--threads','2'],check=True)
        if not (HERE/'full_selection'/name/'length_selection.json').exists():
            subprocess.run([sys.executable,'-u',str(HERE/'fit_length_bias.py'),str(run)],check=True)
dump(HERE/'flow_complete.json',dict(completed=True,time=time.time()))

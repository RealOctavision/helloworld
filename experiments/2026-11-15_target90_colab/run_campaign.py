from pathlib import Path
import subprocess,sys,json,time,hashlib
HERE=Path(__file__).resolve().parent

def main():
    import torch,numpy as np
    sys.path.insert(0,str(HERE))
    from core import Classifier,setup,dump,infer,metric
    setup(4);assert torch.cuda.is_available()
    # Meaningful smoke: new branch is initially an exact functional extension.
    x=torch.tensor(np.load(HERE/'data/X.npy',mmap_mode='r')[:256].copy(),dtype=torch.float32,device='cuda')
    checks=[]
    for arm in ['no_ipt','with_ipt']:
        ck=torch.load(HERE/'warmstart'/f'{arm}.pt',map_location='cpu',weights_only=True)
        a=Classifier(1815,arm,'mlp','scratch','train').cuda().eval();a.load_state_dict(ck['state'])
        b=Classifier(1815,arm,'ordered_residual','scratch','train').cuda().eval()
        missing,unexpected=b.load_state_dict(ck['state'],strict=False)
        assert not unexpected and all(k.startswith('ordered.') for k in missing)
        with torch.inference_mode():
            za=a(x);zb=b(x);assert torch.equal(za,zb)
            if arm=='no_ipt':
                q=x.clone();q[:,0]=torch.rand_like(q[:,0])*65000
                assert torch.equal(b(x),b(q))
        checks.append(dict(arm=arm,max_abs_initial_difference=float((za-zb).abs().max())))
        del a,b
    dump(HERE/'smoke.json',dict(checks=checks,device=torch.cuda.get_device_name(),torch=str(torch.__version__)))
    # Matched pairs first, then the pure-data factorial.
    for cap in [30000,100000]:
        for readout in ['mlp','ordered_residual']:
            for arm in ['no_ipt','with_ipt']:
                name=f'continue_{readout}_{cap}_{arm}_s1815'
                if (HERE/'runs'/name/'complete.json').exists():continue
                args=[sys.executable,'-u',str(HERE/'train.py'),'--name',name,'--arm',arm,
                    '--readout',readout,'--warmstart',str(HERE/'warmstart'/f'{arm}.pt'),
                    '--source','large','--cap',str(cap),'--steps','12000','--seed','1815',
                    '--batch','128','--lr','0.00005','--bn-mode','train','--device','cuda',
                    '--eval-every','4000','--threads','4']
                print('LAUNCH',name,flush=True)
                subprocess.run(args,cwd=HERE,check=True)
    (HERE/'stage1_complete.json').write_text(json.dumps(dict(completed=True,time=time.time()))+'\n')

if __name__=='__main__':main()

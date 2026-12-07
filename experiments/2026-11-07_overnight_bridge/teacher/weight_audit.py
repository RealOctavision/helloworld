"""Layer-resolved parameter changes from each exact initialization, plus fixed BN buffers."""
import copy
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
import matrix as m
import evaluate as ev
import replicates as rep
import march_only as mar
import extended as ext


def rows(state,ref,named,cohort,seed,model):
    groups=defaultdict(list)
    for k,a in state.items():
        if k not in ref:raise KeyError(k)
        x=ref[k].detach().numpy();y=a.detach().numpy()
        assert x.shape==y.shape
        parts=k.split('.')
        if parts[0]=='backbone' and parts[1]=='cnn_ppi':grp='.'.join(parts[:3])
        elif parts[0]=='backbone':grp='.'.join(parts[:2])
        elif parts[0]=='net':grp='.'.join(parts[:2])
        else:grp=parts[0]
        stat='parameter' if k in named else 'buffer'
        xx=x.astype('f8'); yy=y.astype('f8');delta=yy-xx
        rec=dict(tensor=k,kind=stat,layer=grp,n=x.size,shape='x'.join(map(str,x.shape)) or '1',
            changed=int(np.count_nonzero(x!=y)),initial_l2=float(np.linalg.norm(xx)),final_l2=float(np.linalg.norm(yy)),
            delta_l2=float(np.linalg.norm(delta)),max_abs_delta=float(np.abs(delta).max(initial=0)))
        groups[grp,stat].append(rec)
        yield dict(cell=cohort,seed=seed,model=model,**rec)
        if k=='net.0.weight':
            for name,sl in [('public_global',slice(0,448)),('tuned_global',slice(448,896)),
                            ('public_mid_block1',slice(896,1184)),('public_mid_block2',slice(1184,1440)),
                            ('tuned_mid_block1',slice(1440,1728)),('tuned_mid_block2',slice(1728,1984)),
                            ('raw',slice(1984,None))]:
                dx=delta[:,sl];aa=xx[:,sl];bb=yy[:,sl]
                yield dict(cell=cohort,seed=seed,model=model,tensor='net.0.weight.'+name,kind='column_slice',
                           layer='net.0',n=aa.size,shape='x'.join(map(str,aa.shape)),changed=int((aa!=bb).sum()),
                           initial_l2=float(np.linalg.norm(aa)),final_l2=float(np.linalg.norm(bb)),
                           delta_l2=float(np.linalg.norm(dx)),max_abs_delta=float(np.abs(dx).max(initial=0)))
    for (grp,kind),items in groups.items():
        sumsq=lambda f:float(np.sqrt(sum(a[f]**2 for a in items)))
        yield dict(cell=cohort,seed=seed,model=model,tensor='ALL_'+grp,kind='group_'+kind,layer=grp,
            n=sum(a['n'] for a in items),shape='',changed=sum(a['changed'] for a in items),initial_l2=sumsq('initial_l2'),
            final_l2=sumsq('final_l2'),delta_l2=sumsq('delta_l2'),max_abs_delta=max(a['max_abs_delta'] for a in items))


def main():
    out=m.HERE/'analysis';out.mkdir(exist_ok=True)
    results=[]
    for base in (m.HERE,rep.REPS,mar.DST):
        locks=m.q.read(base/'matrix_lock.json')
        for name,values in locks['cells'].items():
            seed=int(name.split('_s')[-1]);cell=base/'matrix'/name
            init=m.q.lib.make_teacher(20,seed,m.q.PUBLIC)
            ref=init.state_dict();params=set(dict(init.named_parameters()))
            fp=cell/'single.pt';assert m.q.sha(fp)==values['single']
            results.extend(rows(torch.load(fp,weights_only=True),ref,params,name,seed,'single'))
            torch.manual_seed(seed+452);head=m.q.FeatureHead(2134,20)
            ref=head.state_dict();params=set(dict(head.named_parameters()))
            for bank in m.FEATURE_MODES:
                fp=cell/f'{bank}.pt';assert m.q.sha(fp)==values[bank]
                results.extend(rows(torch.load(fp,weights_only=True)['model'],ref,params,name,seed,bank))
    lock=m.q.read(ext.OUT/'champion_lock.json')
    for seed in m.SEEDS:
        teacher=ext.r.rc.Teacher('mixed20',seed)
        ref=teacher.head.state_dict();params=set(dict(teacher.head.named_parameters()))
        for bank in ext.BANKS:
            for s in ext.MARKS:
                fp=ext.head_path(bank,seed,s);assert m.q.sha(fp)==lock['models'][bank][str(seed)][str(s)]
                results.extend(rows(torch.load(fp,weights_only=True),ref,params,bank,seed,f'head_step{s}'))
    for a in results:
        a['relative_l2']=a['delta_l2']/max(a['initial_l2'],1e-12) if a['initial_l2'] else ''
        a['rms_delta']=a['delta_l2']/max(a['n'],1)**.5
    ev.csvwrite(out/'weight_deltas.csv',results)
    m.q.dump(out/'weight_receipt.json',dict(rows=len(results),csv=m.q.sha(out/'weight_deltas.csv'),script=m.q.sha(Path(__file__)),
             interpretation='Exact changes for each parameter/buffer and grouped L2. Rebased on same seed-specific initialization. Masked head columns can shift under AdamW decoupled decay; matrix controls quantify readout impact. No individual parameter causal attribution.'))
    print('audited tensor/group records',len(results),flush=True)


if __name__=='__main__':
    m.setup();main()

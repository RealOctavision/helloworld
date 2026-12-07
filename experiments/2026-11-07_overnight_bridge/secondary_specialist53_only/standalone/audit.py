"""Check source overlap and the fitted soft distributions on the shared label-free inputs."""
import importlib.util
import csv
from train import *

def measure():
    p.core.setup(1)
    split=read(HERE/'inputs.json')
    assert split['file']==sha(HERE/'inputs.npz')
    with np.load(HERE/'inputs.npz') as z:ids=z['id'];x=z['X']
    shape=ROOT/'experiments/2026-10-30_midterm_restart/data.py'
    spec=importlib.util.spec_from_file_location('snapshot_format',shape)
    fmt=importlib.util.module_from_spec(spec);spec.loader.exec_module(fmt)
    own=fmt.exact_keys(fmt.canonical(x))
    manifest_path=STUDY/'cost/exposure_manifest.json'
    manifest=read(manifest_path)
    assert sha(shape)==manifest['canonical_source']
    flags={(s,role):np.zeros(len(ids),bool) for s in [301,302] for role in ('fit','selection')}
    for r in manifest['sources']:
        if r['tag']!='nongoogle13':continue
        f=ROOT/r['path'];assert sha(f)==r['expected_sha']
        with np.load(f) as a:
            select=a['rank']<200 if r['selection']=='rank < 200' else slice(None)
            i=a['id'][select];k=fmt.exact_keys(fmt.canonical(a['X'][select]))
        match=np.isin(ids,i)|fmt.contains(own,k)
        for s in (301,302):
            if r['seed'] in ('both',str(s)):flags[s,r['role']]|=match
    rec={'exposure_source':sha(manifest_path),'rows':len(x),'seed':{}}
    for seed in (501,502):
        with np.load(HERE/f'features_{seed}.npz') as z:
            logits=torch.tensor(z['logits'],dtype=torch.float64)
            ix=z['ix']
        with np.load(HERE/f'expert_{seed}.npz') as z:
            e=torch.from_numpy(z['prob']).double()
        q0=logits.softmax(1);q1=q0.clone();rows=torch.as_tensor(ix[:,None]);cols=torch.as_tensor(CODES[None,:])
        inside=q0[rows,cols];local=.5*inside + .5*inside.sum(1,keepdims=True)*e/e.sum(1,keepdims=True)
        q1[rows,cols]=local
        # eval feeds the full checkpoint once per example, including every nonlocal row.
        net=load(seed,'special')
        with torch.no_grad():
            new,_=parts(net,x)
        raw=q0.argmax(1).numpy();pred=new.argmax(1).numpy()
        hard=raw.copy();hard[ix]=CODES[local.argmax(1).numpy()]
        meta=read(HERE/f'seed_{seed}.json')
        bank={}
        for role in ('fit','selection'):
            f=flags[seed-200,role]
            bank[role]=dict(total_overlapping_rows=int(f.sum()),among_teacher_route=int(f[ix].sum()))
        result={}
        objective=torch.nn.functional
        for g,it in [('all',np.arange(len(ids))),('router_yes',ix),('router_no',np.setdiff1d(np.arange(len(ids)),ix))]:
            oldkl=objective.kl_div(logits[it].log_softmax(1),q1[it],reduction='batchmean').item()
            newkl=objective.kl_div(new[it].double().log_softmax(1),q1[it],reduction='batchmean').item()
            result[g]=dict(n=len(it),parent_KL_to_blended_target=oldkl,student_KL_to_blended_target=newkl,
                           parent_matches_forced_expert=int((raw[it]==hard[it]).sum()),new_matches_forced_expert=int((pred[it]==hard[it]).sum()),
                           expert_changed=int((raw[it]!=hard[it]).sum()),new_matching_expert_on_its_changes=int(((pred[it]==hard[it])&(raw[it]!=hard[it])).sum()),
                           student_deviations_from_agreed=int(((pred[it]!=raw[it])&(hard[it]==raw[it])).sum()))
        rec['seed'][str(seed)]=dict(overlap=bank,performance=result,model_state_sha=meta['arms']['special']['final'])
    write('audit.json',rec)
if __name__=='__main__':measure()

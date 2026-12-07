"""Turn a selected, useful blend into a self-contained inference checkpoint."""
import argparse,shutil
from evaluate import *

def main():
    p=argparse.ArgumentParser();p.add_argument('name');a=p.parse_args();setup(2)
    screen=json.loads((HERE/'blend_screens'/a.name/'selection.json').read_text());chosen=screen['selected']
    run=HERE/'ensembles'/a.name;assert not (run/'best.pt').exists();run.mkdir(parents=True,exist_ok=True)
    weights=chosen['weights'] if 'weights' in chosen else [1-chosen['second_weight'],chosen['second_weight']]
    weights=np.asarray(weights,dtype='f4');models=[];members=[]
    for member in screen['members']:
        path=HERE/'runs'/member['run'];assert sha(path/'best.pt')==member['checkpoint_sha256']
        ck=torch.load(path/'best.pt',map_location='cpu',weights_only=True)
        m=build_neural(ck['config']);m.load_state_dict(ck['state']);models.append(m)
        members.append(dict(**member,config=ck['config']))
    ensemble=LogitEnsemble(models,weights).eval();arm='no_ipt' if all(m['arm']=='no_ipt' for m in members) else 'with_ipt'
    config=dict(architecture='ensemble',members=members,weights=weights.tolist(),arm=arm)
    torch.save(dict(config=config,state=ensemble.state_dict(),step=0),run/'best.pt')
    dump(run/'protocol.json',dict(**config,parameters=sum(p.numel() for p in ensemble.parameters()),
        model_selection=screen['method'],screen_sha256=sha(HERE/'blend_screens'/a.name/'selection.json'),
        test_accessed=False,training='No extra training; combines specified frozen classifiers. Component budgets remain separate.'))
    d=load_arrays();meta=json.loads((DATA/'manifest.json').read_text());bias=dict(bias=chosen['bias'],method='selected weighted logits plus calibration-fitted static class bias',
        checkpoint_sha256=sha(run/'best.pt'),fitted_on='full calibration',chosen_on='full selection',test_accessed=False)
    for split in ['calibration','selection']:
        out=HERE/f'full_{split}'/a.name;out.mkdir(parents=True,exist_ok=True)
        z=sum(w*np.load(HERE/f'full_{split}'/m['run']/'logits.npy',mmap_mode='r') for w,m in zip(weights,members))
        np.save(out/'logits.npy',z);ix=np.load(DATA/f'{split}_indices.npy')
        dump(out/'cache.json',dict(checkpoint_sha256=sha(run/'best.pt'),indices_sha256=sha(DATA/f'{split}_indices.npy'),rows=len(ix),device='cached CPU member-logit combination'))
        pred=(z+np.array(bias['bias'])).argmax(1);np.save(out/'predictions.npy',pred.astype('i2'))
        r=export(out,np.array(d['y'][ix]),pred,np.array(d['month'][ix]),meta['classes'])
        dump(out/'evaluation.json',dict(run=a.name,split=split,checkpoint_sha256=sha(run/'best.pt'),bias_file=str(HERE/'full_selection'/a.name/'selected_bias.json'),
            bias_sha256=None,test_accessed=False))
        if split=='selection':
            assert abs(r['macro_f1']-chosen['macro_f1'])<1e-12
            with torch.inference_mode():actual=ensemble(torch.tensor(np.array(d['X'][ix[:128]],dtype='f4'))).numpy()
            assert np.allclose(actual,z[:128],atol=1e-4,rtol=1e-4)
            dump(out/'selection.json',dict(**screen,run=a.name,checkpoint_sha256=sha(run/'best.pt')))
            dump(out/'selected_bias.json',bias)
    for split in ['calibration','selection']:
        out=HERE/f'full_{split}'/a.name;ev=json.loads((out/'evaluation.json').read_text())
        ev['bias_sha256']=sha(HERE/'full_selection'/a.name/'selected_bias.json');dump(out/'evaluation.json',ev)
    dump(run/'best_metrics.json',dict(calibration=dict(bias=chosen['bias']),selection_macro_f1=chosen['macro_f1']))
    dump(run/'complete.json',dict(checkpoint_sha256=sha(run/'best.pt'),test_accessed=False,selected_full_macro_f1=chosen['macro_f1']))
    (run/'source').mkdir(exist_ok=True)
    for f in ['core.py','evaluate.py','materialize_blend.py']:shutil.copy2(HERE/f,run/'source'/f)
    print('SELF_CONTAINED_BLEND',a.name,arm,chosen['macro_f1']*100,'128 cached predictions verified',flush=True)

if __name__=='__main__':main()

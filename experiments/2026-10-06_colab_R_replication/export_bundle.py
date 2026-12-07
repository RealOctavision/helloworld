"""Export fixed paired R/S repetitions and a small validation-only KD-weight search."""
import json
from pathlib import Path
import shutil
import sys
import zipfile

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / '2026-10-05_service20_label_ablation'
PILOT = HERE.parent / '2026-10-05_colab_R_followup'
sys.path.insert(0, str(SOURCE))
from run_campaign import build, config, load_view
from models import digest


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')


def main():
    bundle = HERE / 'bundle'
    for sub in ['data', 'initial', 'prior']:
        (bundle/sub).mkdir(parents=True, exist_ok=True)
    protocol = json.loads((SOURCE/'protocol.json').read_text())
    manifest = dict(kind='paired_cuda_replication_and_kd_weight_probe', max_training_minutes=60,
        cohorts={c:protocol['cohorts'][c] for c in ['diverse20', 'google20', 'reference6']},
        groups={}, jobs=[], prior={}, files={}, selection='February macro-F1 then negative CE; epochs 26-50',
        limitations=['March has already been studied; retrospective temporal evaluation only',
                    'KD weight search is exploratory seed55 only; no selection on March',
                    'Fixed MPS teacher logits; paired student comparisons use CUDA',
                    'diverse20 is not 20 independent providers',
                    'One fixed test set; seed changes training/validation rows and initialization'])
    for seed in [56, 57]:
        for cohort in ['diverse20', 'google20']:
            for packets in [5, 30]:
                group = f'{cohort}_p{packets}_seed{seed}'
                manifest['groups'][group] = dict(cohort=cohort, packets=packets, seed=seed)
                for arm in ['R', 'S']:
                    manifest['jobs'].append(dict(name=f'{group}_{arm}', group=group, arm=arm,
                        mode='random', alpha=.5 if arm=='R' else 0., phase='replication'))
    for cohort, alphas in [('reference6',[0., .1, .25, .5]), ('google20',[.1, .25])]:
        group = f'{cohort}_p30_seed55'
        manifest['groups'][group] = dict(cohort=cohort, packets=30, seed=55)
        for alpha in alphas:
            tag = str(alpha).replace('.', 'p')
            manifest['jobs'].append(dict(name=f'{group}_KD{tag}', group=group,
                arm='D' if alpha else 'C', mode='public', alpha=alpha, phase='weight_probe'))
    for key, g in manifest['groups'].items():
        cohort, seed, packets = g['cohort'], g['seed'], g['packets']
        for split in ['train', 'validation']:
            source = SOURCE/'data'/f'{cohort}_seed{seed}_{split}.npz'
            a = load_view(source, packets)
            np.savez_compressed(bundle/'data'/f'{key}_{split}.npz', X=a['x'].numpy(), y=a['y'],
                id=a['id'], date=a['date'], manual=a['manual'])
            g[split+'_source_sha256'] = digest(source)
        target = SOURCE/'targets'/f'{key}.npz'
        meta = json.loads(target.with_suffix('.json').read_text())
        assert digest(target) == meta['sha256']
        assert meta['binding']['train_sha256'] == g['train_source_sha256']
        assert meta['binding']['checkpoint_sha256'] == digest(SOURCE/'results'/f'{key}_teacher'/'best.pt')
        assert meta['binding']['classes'] == manifest['cohorts'][cohort]['classes']
        assert meta['binding']['packets'] == packets
        with np.load(target) as t, np.load(bundle/'data'/f'{key}_train.npz') as a:
            assert np.array_equal(t['id'], a['id']) and np.isfinite(t['logits']).all()
            assert t['logits'].shape == (len(a['id']),len(manifest['cohorts'][cohort]['classes']))
        shutil.copyfile(target, bundle/'data'/f'{key}_targets.npz')
        g['teacher'] = meta
        mode = 'random' if seed in [56,57] else 'public'
        cfg = config(cohort, packets, seed, 'S' if mode=='random' else 'C', {})
        initial = bundle/'initial'/f'{cohort}_{mode}_seed{seed}.pt'
        if not initial.exists():
            torch.save(build(cfg).state_dict(), initial)
        g['initial'] = str(initial.relative_to(bundle))
    for cohort in manifest['cohorts']:
        for packets in ([30] if cohort=='reference6' else [5,30]):
            source = SOURCE/'data'/f'{cohort}_test_march.npz'
            a = load_view(source,packets)
            np.savez_compressed(bundle/'data'/f'{cohort}_p{packets}_march.npz',X=a['x'].numpy(),y=a['y'],id=a['id'],date=a['date'])
    old = PILOT/'colab_results/service20_R_pilot'
    frozen = json.loads((old/'frozen_selection.json').read_text())
    for name, expected in frozen.items():
        origin = old/'results'/name
        assert digest(origin/'best.pt') == expected
        out = bundle/'prior'/name
        out.mkdir(exist_ok=True)
        for filename in ['best.pt','metrics.json','config.json']:
            shutil.copyfile(origin/filename,out/filename)
        manifest['prior'][name] = dict(checkpoint_sha256=expected, origin='2026-10-05 T4 seed55 pilot')
    for filename in ['study_model.py','trainer.py','models.py']:
        shutil.copyfile(PILOT/'bundle'/filename,bundle/filename)
    model = (bundle/'study_model.py').read_text().replace('tau=2.0):','tau=2.0, alpha=0.5):')
    model = model.replace('return (0.5 * ce_truth + 0.5 * soft).mean()', 'return ((1.0 - alpha) * ce_truth + alpha * soft).mean()')
    (bundle/'study_model.py').write_text(model)
    trainer = (bundle/'trainer.py').read_text().replace("objective(z,y,target,manual,cfg['arm'])", "objective(z,y,target,manual,cfg['arm'],tau=cfg.get('tau',2.),alpha=cfg.get('kd_alpha',.5))")
    trainer = trainer.replace('Single-seed February development result; CUDA student and fixed MPS teacher; not a final temporal test', 'February selection; CUDA students with fixed MPS teachers; March is retrospective evaluation')
    (bundle/'trainer.py').write_text(trainer)
    shutil.copyfile(HERE/'run_followup.py',bundle/'run_followup.py')
    for sub in ['data','initial','prior']:
        for p in sorted((bundle/sub).rglob('*')):
            if p.is_file():manifest['files'][str(p.relative_to(bundle))] = digest(p)
    for filename in ['study_model.py','trainer.py','models.py','run_followup.py']:
        manifest['files'][filename] = digest(bundle/filename)
    write(bundle/'manifest.json',manifest)
    archive = HERE/'service20_R_replication.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for relative in list(manifest['files'])+['manifest.json']:
            z.write(bundle/relative,'service20_R_replication/'+relative)
    write(HERE/'package.json',dict(bytes=archive.stat().st_size,sha256=digest(archive),new_fits=len(manifest['jobs']),prior_fits=len(manifest['prior'])))
    print((HERE/'package.json').read_text())


if __name__=='__main__':main()

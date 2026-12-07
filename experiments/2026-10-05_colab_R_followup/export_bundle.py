"""Export a small, frozen seed-55 CUDA pilot without touching the MPS campaign."""
import ast
import hashlib
import json
from pathlib import Path
import shutil
import sys
import zipfile

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / '2026-10-05_service20_label_ablation'
sys.path.insert(0, str(SOURCE))
from run_campaign import load_view, build, config, object_sha
from models import digest, parameter_digest


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def main():
    bundle = HERE / 'bundle'
    (bundle / 'data').mkdir(parents=True, exist_ok=True)
    (bundle / 'initial').mkdir(exist_ok=True)
    protocol = json.loads((SOURCE / 'protocol.json').read_text())
    manifest = dict(kind='seed55_cuda_pilot', seeds=[55], packets=[5, 30], arms=['R', 'S', 'D', 'C'],
        source_campaign=str(SOURCE.name), teacher_device='mps', student_device='cuda',
        unique_train_per_class=200, teacher_gt_per_class=40, validation_per_class=10,
        epochs=50, batch=64, updates=25000, parameters=57032,
        selection='February macro-F1 then cross-entropy, epochs 26-50 only',
        limits=['One seed: exploratory, no seed-variance claim',
                'February is development data, not a held-out final test',
                'March evaluation deferred until all pilot checkpoints are frozen',
                'Fixed MPS teacher logits; CUDA comparisons are paired within this pilot',
                'Source cohort construction is class-balanced using original labels',
                'diverse20 has 20 service labels, not 20 independent vendors'],
        cohorts={c:protocol['cohorts'][c] for c in ['diverse20', 'google20']},
        groups={}, inputs={}, files={}, source_sha256={})
    for f in ['protocol.json', 'study_model.py', 'trainer.py', 'run_campaign.py']:
        manifest['source_sha256'][f] = digest(SOURCE / f)
    for cohort in manifest['cohorts']:
        for packets in manifest['packets']:
            key = f'{cohort}_p{packets}_seed55'
            for split in ['train', 'validation']:
                original = SOURCE / 'data' / f'{cohort}_seed55_{split}.npz'
                view = load_view(original, packets)
                dest = bundle / 'data' / f'{key}_{split}.npz'
                np.savez_compressed(dest, X=view['x'].numpy(), y=view['y'],
                    id=view['id'], date=view['date'], manual=view['manual'])
                manifest['inputs'][dest.name] = dict(original_sha256=digest(original),
                    format='already transformed float32 PPI; packet mask already applied', rows=len(view['y']))
            target = SOURCE / 'targets' / (key + '.npz')
            meta = json.loads(target.with_suffix('.json').read_text())
            assert meta['sha256'] == digest(target)
            assert meta['binding']['train_sha256'] == digest(SOURCE / 'data' / f'{cohort}_seed55_train.npz')
            assert meta['binding']['checkpoint_sha256'] == digest(SOURCE / 'results' / (key + '_teacher') / 'best.pt')
            assert meta['binding']['classes'] == manifest['cohorts'][cohort]['classes']
            assert meta['binding']['packets'] == packets
            with np.load(target, allow_pickle=False) as t, np.load(bundle/'data'/f'{key}_train.npz') as d:
                assert np.array_equal(t['id'], d['id'])
                assert t['logits'].shape == (4000,20) and np.isfinite(t['logits']).all()
            shutil.copyfile(target, bundle / 'data' / (key + '_targets.npz'))
            manifest['groups'][key] = dict(cohort=cohort, packets=packets, seed=55, teacher=meta)
    initial = {}
    for arm, mode in [('S', 'random'), ('C', 'public')]:
        cfg = config('diverse20', 5, 55, arm, {})
        model = build(cfg)
        initial[mode] = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        torch.save(initial[mode], bundle / 'initial' / f'{mode}_seed55.pt')
        assert sum(p.numel() for p in model.parameters()) == 57032
    for k in initial['random']:
        if k not in ['size_embedding.weight', 'ipt_embedding.weight']:
            assert torch.equal(initial['random'][k], initial['public'][k]), k
    # Preserve the original model/loss bodies; initialization is loaded from a frozen state.
    tree = ast.parse((SOURCE / 'study_model.py').read_text())
    nodes = [n for n in tree.body if isinstance(n,(ast.FunctionDef, ast.ClassDef)) and
             n.name in ['fixed_ipt_bins', 'CompactClassifier', 'objective']]
    compact = next(n for n in nodes if n.name == 'CompactClassifier')
    init = next(n for n in compact.body if isinstance(n,ast.FunctionDef) and n.name=='__init__')
    init.body = [n for n in init.body if not (isinstance(n,ast.If) and isinstance(n.test,ast.Name) and n.test.id=='pretrained')]
    init.body.append(ast.parse("assert not pretrained, 'Load the exported initial state explicitly'").body[0])
    code = 'import torch\nfrom torch import nn\nfrom torch.nn import functional as F\n\n' + '\n\n'.join(ast.unparse(n) for n in nodes)
    code = code.replace("if arm == 'D':", "if arm in ['D', 'R']:")
    (bundle / 'study_model.py').write_text(code + '\n')
    old_models = ast.parse((SOURCE.parent / '2026-10-05_six_service_campaign/models.py').read_text())
    helpers = [ast.unparse(n) for n in old_models.body if isinstance(n,ast.FunctionDef) and n.name in ['digest','parameter_digest','make_scheduler']]
    helpers += ["def prepare_inputs(raw):\n    return torch.from_numpy(np.ascontiguousarray(raw, dtype=np.float32))",
        "def make_optimizer(model, lr, weight_decay, mode='standard'):\n    groups=[dict(params=[p for p in model.parameters() if p.requires_grad and p.ndim>1],weight_decay=weight_decay),dict(params=[p for p in model.parameters() if p.requires_grad and p.ndim<=1],weight_decay=0.)]\n    return torch.optim.AdamW(groups,lr=lr)"]
    (bundle / 'models.py').write_text('import hashlib\nfrom pathlib import Path\nimport numpy as np\nimport torch\n\n' + '\n\n'.join(helpers) + '\n')
    trainer = (SOURCE / 'trainer.py').read_text()
    trainer = trainer.replace('Sequential MPS stages with atomic epoch checkpoints and a hard deadline.', 'Paired CUDA pilot; atomic epoch checkpoints and explicit GPU RNG resume.')
    trainer = trainer.replace("['study_model.py','trainer.py','prepare_data.py','run_campaign.py']", "['study_model.py','trainer.py','models.py','run_followup.py']")
    trainer = trainer.replace("if device.type=='mps':torch.mps.manual_seed(cfg['seed'])", "if device.type=='mps':torch.mps.manual_seed(cfg['seed'])\n    if device.type=='cuda':torch.cuda.manual_seed_all(cfg['seed'])")
    trainer = trainer.replace("if device.type=='mps':torch.mps.set_rng_state(r['mps_rng'])", "if device.type=='mps':torch.mps.set_rng_state(r['mps_rng'])\n        if device.type=='cuda':torch.cuda.set_rng_state_all(r['cuda_rng'])")
    trainer = trainer.replace("mps_rng=torch.mps.get_rng_state() if device.type=='mps' else None))", "mps_rng=torch.mps.get_rng_state() if device.type=='mps' else None,\n            cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else None))")
    trainer = trainer.replace("Development result; retrospective March evaluation follows frozen selection; MPS is not bitwise deterministic", "Single-seed February development result; CUDA student and fixed MPS teacher; not a final temporal test")
    (bundle / 'trainer.py').write_text(trainer)
    shutil.copyfile(HERE / 'run_followup.py', bundle / 'run_followup.py')
    for p in sorted(bundle.rglob('*')):
        if p.is_file() and p.name != 'manifest.json':
            manifest['files'][str(p.relative_to(bundle))] = digest(p)
    write(bundle / 'manifest.json', manifest)
    with zipfile.ZipFile(HERE / 'service20_R_pilot.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        for p in sorted(bundle.rglob('*')):
            if p.is_file():z.write(p, 'service20_R_pilot/' + str(p.relative_to(bundle)))
    print(json.dumps(dict(bundle_bytes=(HERE/'service20_R_pilot.zip').stat().st_size, files=len(manifest['files']), checks='matched states, source hashes, teacher checkpoint, ID order, input budgets verified')))


if __name__ == '__main__': main()

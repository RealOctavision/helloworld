"""Fixed n5000 CE/KD student checkpoints on full February SIZE stress, CPU."""
import json
from pathlib import Path
import time
import numpy as np
import torch
import generalization_lab as g
import student_lab


def main():
    root=Path(__file__).resolve().parent
    work=root/'current_runtime_results/expanded'
    out=root/'student_scale_stress'
    out.mkdir(exist_ok=True)
    assert not (out/'summary.json').exists()
    torch.set_num_threads(2)
    source=root/'data/validation.npz'
    digest=g.runner.legacy.digest
    manifest=json.loads((work/'data_manifest.json').read_text())
    assert digest(source)==manifest['artifacts']['validation.npz']
    with np.load(source,allow_pickle=False) as archive:
        raw=dict(archive)
    assert len(np.unique(raw['id']))==len(raw['y'])==4000
    assert np.array_equal(np.bincount(raw['y']),[200]*20)
    candidates=[('CE','Followup_b128_ce_a0p5'),('KD','Followup_b128_public5000_a0p5')]
    variants=['baseline','size0.95','size1.05']
    plan=dict(candidates=candidates,variants=variants,seed=42,student_budget=5000,teacher_budget=5000,
        rows=4000,device='cpu',torch_version=torch.__version__,batch=256,validation_sha256=digest(source),
        source_sha256={Path(p).name:digest(p) for p in [__file__,g.__file__,student_lab.__file__,g.runner.__file__,g.runner.legacy.__file__]},
        limit='Predeclared synthetic SIZE stress, one seed, repeated February evaluation; no real deployment robustness claim')
    g.runner.atomic_json(out/'plan.json',plan)
    rows,predictions=[],dict(id=raw['id'],y=raw['y'])
    for label,name in candidates:
        directory=work/'runs/seed42_n5000'/name
        model,config,record=g.load_run(work,directory,'cpu')
        assert config['budget']==5000 and config['seed']==42 and config['batch']==128
        assert record['source_hashes']['validation']==digest(source)
        for key,path in [('student_lab',student_lab.__file__),('runner',g.runner.__file__),('legacy',g.runner.legacy.__file__)]:
            assert record['source_hashes'][key]==digest(path)
        for variant in variants:
            started=time.perf_counter()
            pred=g.scores(model,raw['X'],config,'cpu',variant,batch=256).argmax(1).numpy()
            metrics=g.runner.metrics(raw['y'],pred)
            if variant=='baseline':
                assert abs(metrics['macro_f1']-record['val']['macro_f1'])<1e-12
            predictions[label+'_'+variant]=pred
            rows.append(dict(model=label,variant=variant,metrics=metrics,seconds=time.perf_counter()-started,
                checkpoint_sha256=record['checkpoint_sha256'],saved_gpu_f1=record['val']['macro_f1']))
            print('STUDENT_SCALE_STRESS_RESULT',json.dumps(dict(model=label,variant=variant,f1=metrics['macro_f1'])),flush=True)
        assert digest(directory/'best.pt')==record['checkpoint_sha256']
    np.savez_compressed(out/'predictions.npz',**predictions)
    g.runner.atomic_json(out/'summary.json',dict(status='stage_complete',plan=plan,rows=rows,
        predictions_sha256=digest(out/'predictions.npz'),cpu_baselines_equal_saved_gpu=True,checkpoints_unchanged=True))


if __name__=='__main__':
    main()

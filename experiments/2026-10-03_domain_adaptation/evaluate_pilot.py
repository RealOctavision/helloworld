"""Read the last checkpoints only after both registered paired fits complete."""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import copy
import json
import sys
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'2026-10-03_input_contract'))
import replay as r
from run_deadline_score_probe import ranking_scores


def count(rows, arm):
    known = [x for x in rows if x['y'] >= 0]
    unknown = [x for x in rows if x['y'] < 0]
    return dict(n=len(rows), known=len(known), unknown=len(unknown),
        argmax_correct=sum(x['models'][arm]['argmax_index'] == x['y'] for x in known),
        correct_accepts=sum(x['models'][arm]['prediction_index'] == x['y'] for x in known),
        wrong_accepts=sum(x['models'][arm]['prediction_index'] >= 0 and x['models'][arm]['prediction_index'] != x['y'] for x in known),
        known_rejections=sum(x['models'][arm]['prediction_index'] < 0 for x in known),
        unknown_accepts=sum(x['models'][arm]['prediction_index'] >= 0 for x in unknown),
        unknown_rejections=sum(x['models'][arm]['prediction_index'] < 0 for x in unknown))


def paired(rows, before, after):
    result = dict(argmax_gains=[], argmax_losses=[], correct_accept_gains=[], correct_accept_losses=[],
                  new_unknown_accepts=[], removed_unknown_accepts=[])
    for row in rows:
        a, b = row['models'][before], row['models'][after]
        if row['y'] >= 0:
            for field, suffix in [('argmax_index','argmax'),('prediction_index','correct_accept')]:
                old, new = a[field] == row['y'], b[field] == row['y']
                if new and not old: result[suffix+'_gains'].append(row['id'])
                if old and not new: result[suffix+'_losses'].append(row['id'])
        else:
            if a['prediction_index'] < 0 <= b['prediction_index']: result['new_unknown_accepts'].append(row['id'])
            if b['prediction_index'] < 0 <= a['prediction_index']: result['removed_unknown_accepts'].append(row['id'])
    return dict(counts={k:len(v) for k,v in result.items()}, identities=result)


def main():
    plan_path = HERE/'training_plan.json'
    plan = r.READ(plan_path)
    folder = HERE/plan['output_dir']
    summary = r.READ(folder/'summary.json')
    assert summary['status'] == 'complete', 'Both training arms must complete before readout'
    sources = {Path(__file__), plan_path, folder/'summary.json', folder/'training_register.json'}
    def verify(path, digest):
        assert r.sha256(path) == digest, f'Changed artifact: {path}'
        sources.add(path)
    verify(Path(__file__), plan['evaluator_sha256'])
    assert summary['identity']['training_plan_sha256'] == r.sha256(plan_path)
    for key in ['design_sha256','trainer_sha256','input_manifest_sha256','inputs_sha256']:
        assert summary['identity'][key] == plan[key]
    verify(folder/'training_register.json', summary['identity']['training_register_sha256'])
    verify(HERE/'training_design.json', plan['design_sha256'])
    verify(HERE/'train_pilot.py', plan['trainer_sha256'])
    manifest_path = r.ROOT/plan['input_manifest_path']
    verify(manifest_path, plan['input_manifest_sha256'])
    manifest = r.READ(manifest_path)
    inputs_path = r.ROOT/plan['inputs_path']
    verify(inputs_path, plan['inputs_sha256'])
    assert plan['inputs_sha256'] == manifest['inputs_sha256']
    for path, digest in manifest['source_sha256'].items(): verify(r.ROOT/path, digest)
    protocol_path = r.HERE/'frozen_protocol.json'
    design = r.READ(HERE/'training_design.json')
    verify(protocol_path, design['initial_model']['protocol_sha256'])
    protocol = r.READ(protocol_path)
    for module in [r.g,r.runner,r.runner.legacy,__import__('run_deadline_score_probe')]:
        path = Path(module.__file__)
        verify(path, protocol['sources'][str(path.relative_to(r.ROOT))]['sha256'])
    classes = protocol['class_order']
    assert classes == manifest['class_order']
    calibration = protocol['seeds']['42']['calibration']
    for path, digest in design['sources_sha256'].items(): verify(r.ROOT/path, digest)
    with np.load(inputs_path, allow_pickle=False) as a:
        data = {k:a[k] for k in a.files}
    metadata = manifest['rows']
    assert set(x['split'] for x in metadata) <= {'train','development'}
    assert np.array_equal(data['y'], [x['y'] for x in metadata])
    cohorts = {'native':dict(X=data['X'], y=data['y'], meta=metadata, batch=1)}
    contrast = r.READ(HERE.parent/'2026-10-03_multiclass_rescue/plan.json')
    sources.add(HERE.parent/'2026-10-03_multiclass_rescue/plan.json')
    for name in ['202505','QUIC22_Week47']:
        path = r.ROOT/f'experiments/2026-10-01_autoloop/current_runtime_results/deadline_temporal_gate_cpu_cost/{name}_half_pool.npz'
        verify(path, contrast['source_sha256'][str(path.relative_to(r.ROOT))])
        with np.load(path, allow_pickle=False) as a: pool = {k:a[k] for k in a.files}
        assert len(pool['y']) == 512 and (pool['y'] < 0).sum() == 256
        meta = [dict(id=f'{name}/{str(i)}', y=int(y), service=classes[y] if y >= 0 else 'cached_unknown',
                     role='cached_connection', split='source_reference', workload='source_reference')
                for i,y in zip(pool['id'],pool['y'])]
        cohorts[name] = dict(X=r.cropped(pool['X'],500), y=pool['y'], meta=meta, batch=64, saved=pool)
    outputs = {}
    for name,c in cohorts.items():
        c['tensor'] = torch.from_numpy(r.runner.clip(c['X']))
        outputs[name] = dict(rows=[dict(m, models={}) for m in c['meta']])
    info = protocol['seeds']['42']['models']['original']
    verify(r.ROOT/info['checkpoint_path'], info['checkpoint_sha256'])
    run = r.ROOT/info['run_dir']
    initial, config, _ = r.g.load_run(run.parents[2], run, 'cpu')
    parity = []
    for arm in ['A','B','C']:
        model = copy.deepcopy(initial)
        if arm != 'A':
            metrics = r.READ(folder/arm/'metrics.json')
            assert metrics == summary['arms'][arm]
            assert metrics['identity'] == summary['identity']
            sources.add(folder/arm/'metrics.json')
            path = folder/arm/'last.pt'
            verify(path, metrics['checkpoint_sha256'])
            assert metrics['steps'] == 100
            model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
        model.eval().requires_grad_(False)
        for name,c in cohorts.items():
            x,batch = c['tensor'],c['batch']
            logits = torch.cat([model(x[i:i+batch]) for i in range(0,len(x),batch)])
            assert logits.shape == (len(x),20) and torch.isfinite(logits).all()
            pred = logits.argmax(1).numpy()
            entropy = np.asarray(ranking_scores(logits,calibration['temperature'])['entropy'])
            accepted = entropy >= calibration['accept_threshold']
            final = np.where(accepted,pred,-1)
            z = logits.numpy()
            for i,row in enumerate(outputs[name]['rows']):
                label = row['y']
                row['models'][arm] = dict(argmax_index=int(pred[i]), argmax=classes[pred[i]],
                    entropy_score=float(entropy[i]), accepted=bool(accepted[i]),
                    prediction_index=int(final[i]), prediction=classes[final[i]] if final[i] >= 0 else 'REJECT',
                    true_rank=int(1+(z[i]>z[i,label]).sum()) if label >= 0 else None)
            if arm == 'A' and name != 'native':
                pool = c['saved']
                np.testing.assert_allclose(entropy,pool['entropy'],atol=1e-6,rtol=0)
                assert np.array_equal(accepted,pool['accepted']) and np.array_equal(final,pool['original_pred'])
                parity.append(dict(cohort=name, baseline='frozen_original_seed42', saved_outputs_exact=True,
                    max_entropy_abs_error=float(np.max(np.abs(entropy-pool['entropy'])))))
        del model
    for name,out in outputs.items():
        rows = out['rows']
        groups = {'all':rows}
        for key in ['split','service','role','workload']:
            for value in sorted({x[key] for x in rows}): groups[key+'='+value] = [x for x in rows if x[key] == value]
        if name == 'native':
            for split in ['train','development']:
                for service in sorted({x['service'] for x in rows}):
                    groups[f'{split}/{service}'] = [x for x in rows if x['split']==split and x['service']==service]
            out['session_groups'] = {sid:dict(split=rs[0]['split'], service=rs[0]['service'], n=len(rs),
                counts={arm:count(rs,arm) for arm in ['A','B','C']})
                for sid in sorted({x['capture_id'] for x in rows})
                for rs in [[x for x in rows if x['capture_id']==sid]]}
        out['summaries'] = {group:{arm:count(rs,arm) for arm in ['A','B','C']} for group,rs in groups.items()}
        out['paired'] = {group:{f'{a}_to_{b}':paired(rs,a,b) for a,b in [('A','B'),('B','C'),('A','C')]}
                         for group,rs in groups.items()}
        print(json.dumps(dict(cohort=name,summaries={g:v for g,v in out['summaries'].items() if g in ['all','split=development','split=train']})),flush=True)
    result = dict(status='development_evaluation_complete', completed_utc=datetime.now(timezone.utc).isoformat(),
        new_neural_fits=2, optimization_steps_per_arm=100, model_seed=42, gate_changes=0, calibration_fits=0,
        test_readout_performed=False, policy_adopted=False, calibration=calibration, class_order=classes,
        parity=parity, cohorts=outputs,
        limitations=design['limitations']+manifest['limitations']+[
            'All native metrics are training or development diagnostics, no held-out test has been read.',
            'B/C share per-slot labels, common source inputs, OE, optimizer, step count and initialization. C replaces16 source examples with native examples; source unique-example budget differs.',
            'Outside native documents have different loading policy from fullpage known inputs; preserve role/workload, not deployment prevalence.',
            'Connection counts within one video capture are correlated; report capture session grouping.'],
        sources_sha256={str(p.relative_to(r.ROOT)):r.sha256(p) for p in sorted(sources)})
    r.runner.atomic_json(HERE/'readout.json',result)


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with torch.inference_mode(),torch.backends.nnpack.flags(enabled=False): main()

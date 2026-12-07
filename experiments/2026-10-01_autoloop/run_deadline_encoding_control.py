"""Same-shape control using untrained constructor PLE tables, with unchanged trained-teacher logit KD."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
import torch
import runner
import student_lab as s
import student_width4
import student_teacher_encoding as encoding
import generalization_lab as g
import run_student_outlier_exposure as oe
from run_deadline_student_distillation import materialize, READ
from run_deadline_teacher_ensemble import candidates,HISTORICAL_SHA,EXCLUSIONS_SHA,evaluate_scores
from run_teacher_outlier_exposure import MONTH_HASHES
from run_frozen_rejector import read_npz
from run_monthly_open_set import input_keys


def untrained_encoder(seed=42):
    # Explicit M1 and no encoder_path/pretrained weights: only deterministic constructor PLE tables are used.
    return s.teacher_lab.make_model(dict(model='M1',tap='pooled',seed=seed),pretrained=False).eval().requires_grad_(False)


def self_check():
    torch.set_num_threads(1)
    a=encoding.teacher_state(untrained_encoder(42)); b=encoding.teacher_state(untrained_encoder(43))
    assert all(torch.equal(a[k],b[k]) for k in a), 'Constructor tables depend on random seed'
    sizes=torch.arange(1501)[:,None];start=100*torch.arange(20)[None,:]
    expected=(sizes-start).clamp(0,100).float()/100
    assert torch.equal(a['size_embedding.weight'],expected), 'Unexpected size PLE initialization'
    assert torch.count_nonzero(a['size_embedding.weight'][:,15:])==0
    assert a['ipt_bins'][0]==0 and a['ipt_bins'][-1]==2**32
    assert (a['ipt_embedding.weight']>=0).all() and (a['ipt_embedding.weight']<=1).all()
    print('PASS: no pretrained initialization, seed-independent PLE tables, all1501 size rows and IPT boundary/range checks')


def main(root):
    root = root.resolve(); report = root/'deadline_encoding_control'; work = report/'work'
    work.mkdir(parents=True, exist_ok=True)
    previous = READ(root/'deadline_student_distillation/summary.json')
    ensemble = READ(root/'deadline_teacher_ensemble/summary.json')
    learned_path=root/'deadline_encoding_student/summary.json'; learned=READ(learned_path)
    assert previous['status'] == ensemble['status'] == learned['status'] == 'stage_complete'
    learned_row=learned['rows'][0]
    assert runner.legacy.digest(Path(learned_row['run_dir'])/'best.pt')==learned_row['record']['checkpoint_sha256']
    cpu_path=root/'deadline_encoding_student/cpu_comparison.json'
    assert runner.legacy.digest(cpu_path)==learned['cpu_comparison_sha256']
    reference = next(r for r in previous['rows'] if r['config']['name'] == 'Deadline_student_KD_new')
    initial_path = Path(previous['plan']['initial_checkpoint'])
    assert runner.legacy.digest(initial_path) == reference['config']['continuation_checkpoint_sha256']
    old_work = root/'deadline_student_distillation/work'
    for name in ['train_seed42.npz', 'validation.npz', 'january_rejector_train.npz', 'data_manifest.json']:
        source = old_work/name; target = work/name
        if name.endswith('.npz'):
            assert runner.legacy.digest(source) == previous['plan']['inputs'][name]['cropped_sha256']
        if target.exists(): assert runner.legacy.digest(target) == runner.legacy.digest(source)
        else: shutil.copyfile(source, target)
    manifest = READ(work/'data_manifest.json'); runner.legacy.CLASSES = manifest['classes']
    selected = candidates(root)[:1]
    assert [m['checkpoint_sha256'] for m in selected] == [m['checkpoint_sha256'] for m in ensemble['plan']['members'][:1]]
    hashes = {**MONTH_HASHES, '202410': HISTORICAL_SHA}; evaluation_inputs = {}
    for month, sha in hashes.items():
        source = root/f'evaluation/open_set_{month}.npz'; assert runner.legacy.digest(source) == sha
        evaluation_inputs[month] = materialize(source, report/f'evaluation/open_set_{month}_1000ms.npz')
    exclusions_path = root/'deadline_teacher_ensemble/historical_exclusions.json'
    assert runner.legacy.digest(exclusions_path) == EXCLUSIONS_SHA
    exclusions = READ(exclusions_path)
    paths = [Path(__file__), Path(oe.__file__), Path(s.__file__), Path(s.teacher_lab.__file__), Path(g.__file__),
        Path(runner.__file__), Path(runner.legacy.__file__), Path(student_width4.__file__), Path(encoding.__file__),
        Path(__import__('run_deadline_student_distillation').__file__), Path(__import__('run_deadline_teacher_ensemble').__file__),
        Path(__import__('run_one_second_input').__file__), Path(__import__('run_monthly_open_set').__file__),
        Path(__import__('analyze_matched_coverage').__file__), initial_path, exclusions_path,
        *[work/name for name in ['data_manifest.json', 'train_seed42.npz', 'validation.npz', 'january_rejector_train.npz']],
        *[Path(m['run_dir'])/'best.pt' for m in selected],learned_path,cpu_path,
        Path(__import__('cesnet_models.models',fromlist=['']).__file__),
        Path(__import__('cesnet_models.architectures.multimodal_cesnet_enhanced',fromlist=['']).__file__)]
    identity = {str(p.relative_to(root)) if p.is_relative_to(root) else p.name: runner.legacy.digest(p) for p in paths}
    base = {k:v for k,v in reference['config'].items() if not k.startswith('teacher_')}
    base.update(continuation_driver_sha256=runner.legacy.digest(__file__))
    with encoding.enabled():
        configs=[s.settings(dict(base,name='Deadline_student_encoding_PLE',encoding_source='untrained_constructor_PLE',input_encoding='frozen_teacher',encoding_variant_sha256=encoding.source_sha256()))]
    omit={'name','continuation_driver_sha256','encoding_source'}
    assert {k:v for k,v in configs[0].items() if k not in omit}=={k:v for k,v in learned_row['config'].items() if k not in omit}, 'Training recipes differ'
    plan=dict(configs=configs,source_and_data_sha256=identity,evaluation_inputs=evaluation_inputs,
        initial_checkpoint=str(initial_path),teacher=ensemble['plan']['members'][0],
        baseline_run=reference['run_dir'],baseline_checkpoint_sha256=reference['record']['checkpoint_sha256'],
        learned_encoding_run=learned_row['run_dir'],learned_encoding_checkpoint_sha256=learned_row['record']['checkpoint_sha256'],
        protocol='One20epoch continuation using the unchanged OE training helper, fixed teacher raw logit targets, same January100kknown+10koutside, same initial convolution and mean-head weights. Use the same embedding-student architecture, replacing learned size/IPT tables with deterministic PLE tables from the untrained official constructor. Logit KD still uses the same trained teacher. The input_encoding marker selects the existing architecture format; encoding_source identifies the actual table source.',
        architecture='Preserve continuous inputs and mean pooling. Add32 PLE embedding/direction channels through a bias-free kernel5 convolution. Frozen embedding weights32020; added trainable weights20480; total355112.',
        checkpoint_selection=previous['plan']['checkpoint_selection'],
        calibration='1000msFebruaryvalidation fits temperature and90%knownretentionthreshold, fixed across allfour cohorts.',
        cpu_benchmark=dict(reference=str(cpu_path),sha256=runner.legacy.digest(cpu_path),note='Same architecture cost measured in the learned-table study; no fresh CPU timing for this PLE checkpoint.'),
        limitations=['Single-seed adaptive sameCESNET comparison; previously observed evaluation months, not independent validation.',
            'Previously KD-trained base and trained-teacher logits remain. Only fixed input tables change. Same nominal parameter count, but PLE size has five always-zero columns, so effective representation differs.',
            ensemble['plan']['limitations'][1]])
    if (report/'plan.json').exists(): assert READ(report/'plan.json') == plan
    else: runner.atomic_json(report/'plan.json', plan)
    assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
    torch.set_num_threads(2); torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    raw,val,tx,vx,ty,vy = runner.training_data(work,42,5000,'cuda')
    negative_data = read_npz(work/'january_rejector_train.npz'); mask = negative_data['y'] < 0
    assert len(raw['y']) == 100000 and len(val['y']) == 4000 and mask.sum() == 10000
    assert np.char.startswith(raw['date'],'202501').all() and np.char.startswith(val['date'],'202502').all()
    assert np.char.startswith(negative_data['date'][mask],'202501').all()
    assert all(not np.intersect1d(negative_data['id'][mask], a['id']).size for a in [raw,val])
    negative = torch.from_numpy(runner.clip(negative_data['X'][mask])).cuda()
    negative_keys=input_keys(negative_data['X'][mask]);member=selected[0];run=Path(member['run_dir'])
    teacher,_,record=g.load_run(run.parents[2],run,'cuda');teacher.requires_grad_(False)
    assert record['checkpoint_sha256']==member['checkpoint_sha256']
    targets,_=s.teacher_targets(teacher,tx);learned_encoding=encoding.teacher_state(teacher);del teacher
    constructor=untrained_encoder().cuda();frozen_encoding=encoding.teacher_state(constructor)
    assert torch.equal(frozen_encoding['ipt_bins'],learned_encoding['ipt_bins'])
    assert all(not torch.equal(frozen_encoding[k],learned_encoding[k]) for k in ['size_embedding.weight','ipt_embedding.weight'])
    target_meta=dict(encoding_source='untrained_constructor_PLE',teacher_sha256=member['checkpoint_sha256'],shape=list(targets.shape),
        logits_sha256=hashlib.sha256(targets.cpu().numpy().astype('<f4').tobytes()).hexdigest(),
        training_ids_sha256=hashlib.sha256(raw['id'].astype('<u4').tobytes()).hexdigest(),
        encoding_tensors={k:dict(shape=list(v.shape),sha256=hashlib.sha256(v.numpy().tobytes()).hexdigest()) for k,v in frozen_encoding.items()})
    assert target_meta['logits_sha256']==previous['targets']['new']['logits_sha256']
    assert target_meta['training_ids_sha256']==previous['targets']['new']['training_ids_sha256']
    assert all(target_meta[k]==learned['targets'][k] for k in ['teacher_sha256','shape','logits_sha256','training_ids_sha256'])
    target_meta['constant_zero_columns']={k:torch.where((v==0).all(dim=0))[0].tolist() for k,v in frozen_encoding.items() if v.ndim==2}
    runner.atomic_json(report/'targets.json',target_meta)
    original_initial=torch.load(initial_path,weights_only=True,map_location='cpu');initial=encoding.extend_state(original_initial,frozen_encoding)
    with encoding.enabled():
        old=s.make_model(reference['config']).cuda();old.load_state_dict(original_initial,strict=True)
        new=s.make_model(configs[0]).cuda();new.load_state_dict(initial,strict=True)
        for split,x in [('validation',vx),('train_probe',tx[:128])]:
            left=runner.logits(old,x);right=runner.logits(new,x)
            assert torch.equal(left,right),'Initial encoding logits differ on '+split
        initial_agreement=dict(validation_rows=len(vx),train_probe_rows=128,exact_logits=True,added_encoding_weights_zero=True,constructor_encoding_probe_rows=128)
        encoding.verify_encoding(new,constructor,tx[:128]);del constructor
        runner.atomic_json(report/'initial_agreement.json',initial_agreement)
        del old,new
    print('ENCODING_CONTROL_INITIAL_AGREEMENT',json.dumps(initial_agreement),flush=True)
    rows=[]
    names=READ(root/'evaluation/open_set_manifest.json')['app_names']
    with encoding.enabled():
        for config in configs:
            runner.atomic_json(report/'progress.json',dict(status='training',current=config['name'],completed=len(rows)))
            record=oe.train(work,config,initial,(tx,ty,vx,vy,negative),targets,identity)
            record['selection']=plan['checkpoint_selection']; out=runner.output_dir(work,config); runner.atomic_json(out/'metrics.json',record)
            assert record['inference_parameters']==355112
            stored=torch.load(out/'best.pt',weights_only=True,map_location='cpu')
            assert all(torch.equal(stored[k],v) for k,v in frozen_encoding.items()),'Frozen teacher tables changed'
            del stored
            months={}; calibration=None
            for month in hashes:
                runner.atomic_json(report/'progress.json',dict(status='evaluating',current=dict(model=config['name'],month=month),completed=len(rows)))
                path=report/f'evaluation/open_set_{month}_1000ms.npz'; data=read_npz(path)
                assert not np.intersect1d(data['id'],negative_data['id'][mask]).size
                result=g.evaluate(work,out,path,variants=['baseline'],save_predictions=True)
                directory=out/'generalization'/path.stem; cal=READ(directory/'calibration.json')
                if calibration is None: calibration=cal
                else: assert cal==calibration
                pred=read_npz(directory/'baseline_predictions.npz')
                assert all(np.array_equal(pred[k],data[k]) for k in ['id','y'])
                masks={'all':np.ones(len(data['y']),bool),'without_exact_negative_training_inputs':~np.isin(input_keys(data['X']),negative_keys)}
                if month=='202410': masks['without_prior_exact_development_inputs']=~np.isin(data['id'],exclusions['matched_ids'])
                groups=evaluate_scores(data,pred['pred'],pred['confidence'],cal['rejection_threshold'],names,masks)
                months[month]=dict(results=result,groups=groups)
                a=groups['all'];print('ENCODING_CONTROL_MONTH',json.dumps(dict(label=config['name'],month=month,f1=a['metrics']['natural']['macro_f1'],operating=a['operating'],named_far=a['breakdown']['named_unknown_apps']['accept_rate'])),flush=True)
            rows.append(dict(config=config,record=record,run_dir=str(out),calibration=calibration,months=months))
            runner.atomic_json(report/'summary.json',dict(status='running',plan=plan,targets=target_meta,rows=rows))
    assert len(rows)==1
    runner.atomic_json(report/'summary.json',dict(status='stage_complete',plan=plan,targets=target_meta,rows=rows,cpu_reference=plan['cpu_benchmark']))
    runner.atomic_json(report/'progress.json',dict(status='stage_complete',completed=1))
    print('ENCODING_CONTROL_COMPLETE',1,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path);parser.add_argument('--self-check',action='store_true');args=parser.parse_args()
    if args.self_check:self_check()
    elif args.root:main(args.root)
    else:parser.error('--root or --self-check required')

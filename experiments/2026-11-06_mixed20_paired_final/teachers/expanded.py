"""Prepare one previously trained expanded teacher's scores on the school splits."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SIDE = ROOT / 'side_experiments'
REPLAY = SIDE / '2026-11-05_temporal_robustness'
TRANSFER = SIDE / '2026-11-05_mixed_nongoogle_transfer'
SCHOOL = ROOT / 'experiments/2026-10-30_midterm_restart/prepared/google_included20'
STUDENT = ROOT / 'experiments/2026-11-01_student_improvements'
TEACHER_SEED = 301
sys.path.insert(0, str(REPLAY))
import replay_core


def read_json(path):
    return json.loads(path.read_text())


def dump_json(path, data):
    temp = path.with_suffix('.json.tmp')
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temp.replace(path)


def save_npz(path, **data):
    temp = path.with_suffix('.tmp.npz')
    np.savez_compressed(temp, **data)
    temp.replace(path)


def file_hash(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def simple_metrics(y, labels):
    return replay_core.metric(y.astype('int64'), labels.astype('int64'), 20)


def save_resources(teacher):
    base = teacher.old.base
    parts = dict(public_backbone=base.extractor.pub.backbone,
                 supervised_backbone=base.deep.backbone,
                 base_neural_class_head=base.deep.head,
                 base_multilayer_readout=base.head,
                 temporal_multilayer_readout=teacher.head)
    result = {name:sum(p.numel() for p in part.parameters()) for name,part in parts.items()}
    result['total_required_neural_parameters'] = sum(result.values())
    result['fixed_projection_coefficients'] = sum(v.numel() for v in base.extractor.proj.values())
    tree_record = read_json(TRANSFER / 'mixed20/tree_301.json')
    tree_path = TRANSFER / 'mixed20' / tree_record['file']
    with np.load(tree_path) as tree:
        result.update(tree_count=len(tree['root']),tree_nodes=len(tree['feature']),
                      tree_split_nodes=int((tree['feature'] >= 0).sum()),
                      tree_serialized_bytes=tree_path.stat().st_size)
    dump_json(HERE / 'expanded_resources.json',result)


def generate_targets(teacher):
    target_dir = HERE / 'targets'
    target_dir.mkdir(exist_ok=True)
    meta = read_json(STUDENT / 'protocol.json')
    classes = read_json(TRANSFER / 'mixed20/data.json')['classes']
    assert classes == meta['cohorts']['google_included20']['classes']
    assert classes == read_json(REPLAY / 'protocol.json')['cohorts']['mixed20']['classes']
    report = {'class_order': classes, 'teacher_seed': TEACHER_SEED,
              'teacher_selection': 'fixed publicized temporal recipe, lowest original teacher seed',
              'sources': {}, 'outputs': {}}
    selected = read_json(REPLAY / 'mixed20/teacher_selected.json')
    feature = read_json(TRANSFER / 'mixed20/teacher_301.json')
    tree = read_json(TRANSFER / 'mixed20/tree_301.json')
    source_paths = [
        REPLAY / 'mixed20/teacher_selected.json',
        REPLAY / 'mixed20/teacher_301_3000.pt',
        REPLAY / 'mixed20/confirmation_lock.json',
        TRANSFER / 'mixed20/lock.json',
        TRANSFER / 'mixed20/teacher_selection.json',
        TRANSFER / 'mixed20/neural_301.pt',
        TRANSFER / 'mixed20/feature_301.pt',
        TRANSFER / 'mixed20' / tree['file'],
        ROOT / 'research/2026-09-22_plan_support/models/30pktTCNET_256_CESNET_QUIC22_Week46_Domains.pth',
        REPLAY / 'replay_core.py', TRANSFER / 'serving.py', TRANSFER / 'tree.py', TRANSFER / 'common.py']
    report['sources'] = {str(p.relative_to(ROOT)):file_hash(p) for p in source_paths}
    report['base_fit_n'] = feature['fit_n']
    report['replay_weight'] = selected['mix']
    report['original_teacher_tree_weight'] = read_json(TRANSFER / 'mixed20/lock.json')['teacher_tree_alpha']
    for split in [f's{s}' for s in range(201,206)] + ['validation']:
        source = STUDENT / 'inputs' / f'google_included20_{split}.npz'
        school_path = SCHOOL / (f'main_seed{split[1:]}.npz' if split != 'validation' else 'validation.npz')
        with np.load(source) as d, np.load(school_path) as original:
            ids, y, x = d['id'], d['y'], d['X']
            mask = original['rank'] < 200 if split != 'validation' else slice(None)
            assert all(np.array_equal(original[k][mask], v) for k,v in [('id',ids),('y',y),('X',x)])
            assert x.shape == (4000,3,30)
            probs = teacher.prob(x).astype('float32')
            assert probs.shape == (4000,20) and np.isfinite(probs).all()
            assert np.all(probs >= 0) and np.allclose(probs.sum(1),1,atol=2e-6)
            out = target_dir / f'{split}.npz'
            save_npz(out, id=ids, y=y, probs=probs)
            entry = {'source':str(source.relative_to(ROOT)), 'source_sha256':file_hash(source),
                     'school_split_sha256':file_hash(school_path), 'sha256':file_hash(out),
                     'metrics':simple_metrics(y,probs.argmax(1)), 'min_probability':float(probs.min())}
            if split != 'validation':
                old = d['teacher_logits']
                entry['old_cached_training'] = simple_metrics(y,old.argmax(1))
                with torch.inference_mode():
                    import common
                    m2, ckpt = common.old_teacher('mixed20',int(split[1:])+100,20)
                    indexes = np.array([np.flatnonzero(y==c)[0] for c in range(20)])
                    logits = m2(torch.as_tensor(x[indexes],dtype=torch.float32)).numpy()
                old_reference = old[indexes]
                entry['old_fit_parity_n'] = len(indexes)
                entry['old_fit_max_logit_delta'] = float(np.abs(old_reference-logits).max())
                entry['old_checkpoint_sha256'] = file_hash(ckpt)
                assert np.allclose(logits,old_reference,atol=.002,rtol=.0002)
                assert np.array_equal(logits.argmax(1),old_reference.argmax(1))
            report['outputs'][split] = entry
            dump_json(HERE / 'expanded_manifest.json',report)
            print('targets',split,len(y),entry['sha256'],flush=True)


def evaluate(teacher):
    evaluation = {}
    out_dir = HERE / 'evaluation'
    out_dir.mkdir(exist_ok=True)
    tag = REPLAY / 'mixed20/confirmation'
    for month in [202504,202505]:
        archive = tag / f'{month}_reference_{TEACHER_SEED}.npz'
        before = tag / f'{month}_reference_{TEACHER_SEED}.json'
        archived = read_json(before)
        assert archived['prediction_sha256'] == file_hash(archive)
        source = SCHOOL / f'evaluation_{month}.npz'
        common_source = STUDENT / 'evaluation_inputs' / f'google_included20_{month}.npz'
        assert file_hash(common_source) == archived['source_sha256']
        with np.load(source) as school, np.load(archive) as saved, np.load(common_source) as common:
            ids, y, x = school['id'],school['y'],school['X']
            cid, cy, pred = saved['id'],saved['y'],saved['teacher']
            assert len(np.unique(ids))==len(ids) and len(np.unique(cid))==len(cid)
            order = np.argsort(ids)
            positions = order[np.searchsorted(ids[order],cid)]
            assert np.array_equal(ids[positions],cid) and np.array_equal(y[positions],cy)
            assert np.array_equal(common['id'],cid) and np.array_equal(common['y'],cy)
            assert np.array_equal(common['X'],x[positions])
            parity = np.concatenate([np.flatnonzero(cy==c)[::max(1,int((cy==c).sum()//6))][:6] for c in range(20)])
            assert np.array_equal(teacher.prob(x[positions[parity]]).argmax(1), pred[parity])
            flag = np.zeros(len(ids),dtype=bool)
            flag[positions] = True
            full = np.empty(len(ids),dtype='uint8')
            full[positions] = pred
            full[~flag] = teacher.prob(x[~flag]).argmax(1)
            path = out_dir / f'expanded_full_{month}.npz'
            save_npz(path,id=ids,y=y,pred=full,common=flag,day=school['day'])
            evaluation[str(month)] = dict(source=str(source.relative_to(ROOT)),source_sha256=file_hash(source),
                archive=str(archive.relative_to(ROOT)),archive_sha256=file_hash(archive),
                output=str(path.relative_to(ROOT)), output_sha256=file_hash(path),
                full_n=len(ids),common_n=len(cid),archive_spot_parity_n=len(parity),
                missing_reinferred=int((~flag).sum()),full=simple_metrics(y,full),common=simple_metrics(cy,pred))
            dump_json(HERE / 'expanded_evaluation.json',evaluation)
            print('evaluation',month,'rows',len(ids),'missing rows',int((~flag).sum()),flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action',choices=['targets','evaluate','resources','all'])
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.nnpack.set_flags(False)
    teacher = replay_core.Teacher('mixed20',TEACHER_SEED)
    save_resources(teacher)
    if args.action in ['all','targets']:
        generate_targets(teacher)
    if args.action in ['all','evaluate']:
        evaluate(teacher)


if __name__ == '__main__':
    main()

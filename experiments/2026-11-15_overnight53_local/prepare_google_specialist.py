"""Prepare an isolated Google-family follow-up; preserve all 53-class artifacts."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / 'google_specialist'

def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')

def main():
    assert not (OUT / 'PROTOCOL.json').exists(), 'Preserve the follow-up protocol'
    OUT.mkdir(exist_ok=True)
    parent = json.loads((HERE / 'data/manifest.json').read_text())
    old_classes = parent['classes']
    ids = [i for i, n in enumerate(old_classes) if n.startswith('google-') or n in
           ['youtube', 'firebase-crashlytics', 'chrome-remotedesktop']]
    assert len(ids) == 25
    mapping = np.full(53, -1, dtype='i2'); mapping[ids] = np.arange(len(ids))
    classes = [old_classes[i] for i in ids]
    counts = {}
    for source in ['data', 'medium']:
        src, dst = HERE / source, OUT / source
        dst.mkdir(exist_ok=True)
        meta = json.loads((src / 'manifest.json').read_text())
        for key in ['X', 'id', 'month', 'split']:
            (dst / f'{key}.npy').symlink_to(src / f'{key}.npy')
        old_y = np.load(src / 'y.npy', mmap_mode='r')
        new_y = mapping[old_y]
        np.save(dst / 'y.npy', new_y)
        files = ['train_cap30000.npy'] if source == 'medium' else [
            'train_indices.npy', 'calibration_indices.npy', 'selection_indices.npy',
            'test_indices.npy', 'calibration_probe.npy', 'selection_probe.npy']
        record = {}
        for fn in files:
            ix = np.load(src / fn); keep = ix[new_y[ix] >= 0]
            np.save(dst / fn, keep)
            record[fn] = dict(rows=len(keep), support=np.bincount(new_y[keep], minlength=25).tolist(),
                              parent_indices_sha256=sha(src / fn), indices_sha256=sha(dst / fn))
        if source == 'data':
            meta['counts'] = {key: dict(rows=record[f'{key}_indices.npy']['rows'],
                support=record[f'{key}_indices.npy']['support'])
                for key in ['train', 'calibration', 'selection', 'test']}
        else:
            meta['train_support'] = [meta['train_support'][i] for i in ids]
            meta['train_population_rows'] = sum(meta['train_support'])
            meta['rows'] = record['train_cap30000.npy']['rows']
        meta.update(classes=classes, original_class_ids=ids, label_mapping='non-Google rows=-1; never sampled',
                    parent_manifest_sha256=sha(src / 'manifest.json'), followup=record)
        save(dst / 'manifest.json', meta); counts[source] = record
    # Reuse the already evaluated implementation in a separate directory.
    sources = {}
    for fn in ['core.py', 'train.py', 'evaluate.py', 'fit_bias.py', 'calibrate_full.py', 'fit_length_bias.py']:
        text = (HERE / fn).read_text()
        if fn == 'core.py':
            assert "ROOT=HERE.parents[1]" in text and "DATA=HERE/'data';C=53" in text
            text = text.replace('ROOT=HERE.parents[1]', 'ROOT=HERE.parents[2]')
            text = text.replace("DATA=HERE/'data';C=53", "DATA=HERE/'data';C=25")
        text = text.replace('natural53', 'natural25').replace('53-class', '25-class').replace('macro_f1_53_pct', 'macro_f1_25_pct')
        (OUT / fn).write_text(text)
        sources[fn] = dict(parent_sha256=sha(HERE / fn), followup_sha256=sha(OUT / fn))
    protocol = dict(created_utc=datetime.now(timezone.utc).isoformat(),
        purpose='Requested post-hoc Google-family specialist comparison, not a new blind 53-class test',
        original_class_ids=ids, classes=classes, includes_google_background=True,
        train='Exactly the Google rows of the existing medium cap30000 training set; no new rows or split changes',
        model='Same public-initialized CNN backbone and MLP head, final head has25 outputs instead of53',
        arms=['no_ipt', 'with_ipt'], seed=815, steps=22640, eval_every=5660,
        batch=128, lr=0.0005, bn_mode='train', device='mps', threads=4,
        budget='Approximately matched expected training draws per Google class:22640/25 vs48000/53; not matched total updates',
        draw_ratio_vs_53=22640*53/(48000*25),
        optimizer='Same AdamW wd0.01,500-update warmup,cosine to1%,clip5,class-uniform sampler',
        selection='Checkpoint on existing Google-filtered selection probe; same full calibration/class/length bias fitting and selection rules',
        test='Freeze both specialists and their biases before scoring the Google-filtered existing test. This test was already used for the53-class study.',
        baseline='Frozen53-class models with the same Google candidate restriction (oracle routing); also retain unrestricted53-class diagnostics',
        interpretation='Requires Google membership known in advance. Does not establish a deployable router or53-class improvement.',
        no_test_tuning=True, counts=counts, sources=sources)
    save(OUT / 'PROTOCOL.json', protocol)
    (OUT / 'PROTOCOL_KO.md').write_text(
        '# 구글 전용 후속 실험\n\n구글 계열24서비스와google-background를 합친25종을 구분한다. '
        'YouTube, Firebase Crashlytics, Chrome Remote Desktop을 포함한다. 기존53종 실험의 분할과 Google 학습행을 그대로 사용한다.\n\n'
        '공개 초기화 CNN+MLP, 시간 유무 두 모델을 새로 학습한다. 서비스당 최대3만행, batch128, LR5e-4, BN적응, seed815는 같다. '
        '클래스별 기대 표본 노출을 맞추기 위해22640 update를 사용한다(기존53종48000 update와의 비율0.999933). '
        '전체 update 수를 맞춘 실험은 아니다. 학습 중 비구글 음성 표본이 없어지고 출력 수가25개가 되므로 순수 구조 효과와 구분한다.\n\n'
        'Google 여부를 안다고 가정한 기존53종 모델의 후보 제한 결과와 비교한다. 전용 모델과 보정은 selection에서 고정한 뒤 기존test의 Google부분을 평가한다. '
        '기존test를 재사용한 요청 후속 분석이므로 새로운 블라인드 검증으로 부르지 않는다. 이 결과로 기존53종 최종 모델을 교체하지 않는다.\n')
    print(json.dumps({'classes': classes, 'train_rows': counts['medium']['train_cap30000.npy']['rows'],
                      'test_rows': counts['data']['test_indices.npy']['rows'], 'steps':22640}, ensure_ascii=False))

if __name__ == '__main__':
    main()

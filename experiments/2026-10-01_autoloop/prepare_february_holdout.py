"""Reserve unevaluated February source IDs; never load a classifier or score it."""
import hashlib
import json
from pathlib import Path
import numpy as np
from prepare_open_set import runner, pilot_prepare, SOURCE, SOURCE_SHA
from prepare_loop_data import artifact_summary

root = Path(__file__).resolve().parent
out = root/'february_holdout'
manifest_path = out/'data_manifest.json'
assert not manifest_path.exists(), 'Keep the frozen holdout; do not resample'
out.mkdir(exist_ok=True)
assert not list(out.iterdir()), 'Refusing to overwrite unmanifested files'
original = json.loads((root/'data_manifest.json').read_text())
assert original['source_sha256'] == SOURCE_SHA and original['source_sha256_verified_during_preparation']
assert SOURCE.stat().st_size == original['source_bytes'] == 3544625537
classes,codes = original['classes'],original['codes']
excluded,train_hashes,exclusions = [],set(),{}
for name,expected in original['artifacts'].items():
    path = root/'data'/name
    assert pilot_prepare.sha256(path) == expected
    with np.load(path,allow_pickle=False) as archive:
        excluded.append(archive['id'])
        exclusions[name] = len(archive['id'])
        if name.startswith('train_seed') or name == 'validation.npz':
            train_hashes.update(hashlib.sha256(row.astype('<i4',copy=False).tobytes()).digest() for row in archive['X'])
excluded = np.unique(np.concatenate(excluded))
raw,quality_counts = runner.raw_month(SOURCE,'202502',codes)
labels = np.asarray([codes.index(int(code)) for code in raw['app']],dtype=np.int64)
available = ~np.isin(raw['id'],excluded)
rng = np.random.default_rng(20261007)
chosen = []
support = []
for label in range(len(classes)):
    candidates = np.flatnonzero(available & (labels == label))
    assert len(candidates) >= 200, f'Insufficient unseen February rows for {classes[label]}'
    support.append(len(candidates))
    chosen.extend(rng.permutation(candidates)[:1000])
chosen = np.asarray(chosen,dtype=np.int64)
arrays = {k:v[chosen] for k,v in raw.items()}
arrays['y'] = labels[chosen]
arrays['seen_development_raw_ppi'] = np.asarray([
    hashlib.sha256(row.astype('<i4',copy=False).tobytes()).digest() in train_hashes for row in arrays['X']],dtype=bool)
assert len(np.unique(arrays['id'])) == len(chosen) and not np.intersect1d(arrays['id'],excluded).size
assert np.char.startswith(arrays['date'],'202502').all() and pilot_prepare.quality(arrays['X'])[0].all()
assert np.array_equal(np.asarray(codes)[arrays['y']],arrays['app'])
path = out/'february_reserved.npz'
np.savez_compressed(path,**arrays)
with np.load(path,allow_pickle=False) as saved:
    assert set(saved.files) == set(arrays) and all(np.array_equal(saved[k],v) for k,v in arrays.items())
manifest = dict(status='reserved_not_evaluated',classes=classes,codes=codes,summary=artifact_summary(arrays),
    sampling=dict(seed=20261007,cap_per_class=1000,available_per_class=support,
        selected_per_class=np.bincount(arrays['y'],minlength=20).tolist(),method='Fixed class-stratified random sampling after excluding all existing loop-data source IDs'),
    excluded_artifact_rows=exclusions,source_id_overlap=0,
    exact_raw_ppi_seen_in_january_or_validation=int(arrays['seen_development_raw_ppi'].sum()),
    exact_raw_ppi_novel_rows=int((~arrays['seen_development_raw_ppi']).sum()),
    quality_counts=quality_counts,source_sha256=SOURCE_SHA,source_bytes=SOURCE.stat().st_size,
    source_integrity='Source hash verified in original preparation; unchanged expected file size checked here',
    source_manifest_sha256=pilot_prepare.sha256(root/'data_manifest.json'),
    prepare_sha256=pilot_prepare.sha256(__file__),
    reused_sources={Path(p).name:pilot_prepare.sha256(p) for p in [runner.__file__,pilot_prepare.__file__,__import__('prepare_loop_data').__file__]},
    npz_sha256=pilot_prepare.sha256(path),npz_bytes=path.stat().st_size,
    candidate_policy=dict(teacher_seeds=[42,43,44],teacher_roles=['clean','mix25'],
        existing_student_seeds=[42,43,44],existing_student_roles=['CE','KD'],
        fresh_student_seed=42,fresh_student_roles=['CE','KD_clean_teacher','KD_mix25_teacher'],
        expected_candidates=15,report_all=True),
    rules=['Freeze all candidate recipes and February-selected checkpoints before computing predictions on this reserve.',
        'Report all reserved candidates and both all-row and exact-raw-PPI-novel subsets; do not select using reserve scores.',
        'New source IDs from the existing validation month, not a new month, capture site or population.',
        'Raw PPI equality is only a diagnostic; near duplicates and public-pretraining overlap are not excluded.',
        'After first evaluation this becomes observed data and cannot be presented as untouched for later adaptations.'])
runner.atomic_json(manifest_path,manifest)
print(json.dumps(dict(status=manifest['status'],rows=len(chosen),selected_per_class=manifest['sampling']['selected_per_class'],
    exact_raw_ppi_seen=manifest['exact_raw_ppi_seen_in_january_or_validation'],bytes=manifest['npz_bytes'],
    sha256=manifest['npz_sha256'])),flush=True)

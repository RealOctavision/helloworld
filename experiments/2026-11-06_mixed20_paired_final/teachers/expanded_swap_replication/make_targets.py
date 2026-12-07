"""Produce the fixed historical teacher301's targets on the five new January draws only."""
from datetime import datetime,timezone
from pathlib import Path
import sys
import numpy as np
import torch
from threadpoolctl import threadpool_limits

OUT=Path(__file__).resolve().parent
TEACHER=OUT.parent
EXP=TEACHER.parent
ROOT=EXP.parents[1]
REP=EXP/'factorial_replication'
NEW=EXP/'factorized_control/new_seed_replication'
sys.path.insert(0,str(TEACHER))
import expanded as src
SEEDS=tuple(range(206,211))


def main():
    lock=OUT/'target_design_lock.json'
    if lock.exists():raise FileExistsError(lock)
    protocol=src.read_json(REP/'protocol.json'); originals=src.read_json(TEACHER/'expanded_manifest.json'); classes=originals['class_order']
    assert classes==src.read_json(src.SCHOOL.parents[1]/'config.json')['cohorts']['google_included20']['classes']
    assert protocol['seeds']==list(SEEDS) and all(src.file_hash(ROOT/p)==h for p,h in originals['sources'].items())
    for seed in SEEDS:
        a=REP/'inputs'/f'google_included20_s{seed}.npz';b=NEW/'inputs'/f's{seed}.npz'
        assert src.file_hash(a)==protocol['input_source'][str(seed)]['joined_train'] and src.file_hash(b)==protocol['input_source'][str(seed)]['source']
        with np.load(a) as current,np.load(b) as old:
            assert all(np.array_equal(current[k],old[k]) for k in ['X','y','id']) and np.array_equal(np.bincount(current['y']),np.full(20,200))
    src.dump_json(lock,dict(utc=datetime.now(timezone.utc).isoformat(),policy_sha256=src.file_hash(OUT/'target_and_readout_design.md'),source_sha256=src.file_hash(Path(__file__)),factorial_protocol_sha256=src.file_hash(REP/'protocol.json'),expanded_manifest_sha256=src.file_hash(TEACHER/'expanded_manifest.json'),historical_sources=originals['sources'],current_sources=protocol['input_source'],class_order=classes,teacher_seed=301))
    teacher=src.replay_core.Teacher('mixed20',301)
    fit_refs=src.read_json(EXP/'review/teacher_exposure.json')['teacher_fit']['archives']; known_ids=set()
    for path in fit_refs:
        with np.load(ROOT/path) as d: known_ids.update(map(int,d['id']))
    hist={}
    for s in range(201,206):
        with np.load(TEACHER/'targets'/f's{s}.npz') as d:
            for row,y,p in zip(d['id'],d['y'],d['probs'],strict=True):hist[int(row)]=(int(y),p)
    records={}
    for s in SEEDS:
        original=REP/'inputs'/f'google_included20_s{s}.npz'; out=OUT/'targets'/f's{s}.npz'
        with np.load(original) as d: x,y,ids=d['X'],d['y'],d['id']
        p=teacher.prob(x).astype('float32'); assert len(np.unique(ids))==len(ids)==4000 and p.shape==(4000,20) and np.isfinite(p).all() and np.all(p>=0) and np.allclose(p.sum(1),1,atol=2e-6)
        overlapping=[i for i,k in enumerate(ids) if int(k) in hist]; ys,ps=zip(*(hist[int(ids[i])] for i in overlapping)); assert np.array_equal(ys,y[overlapping]); err=np.abs(np.asarray(ps)-p[overlapping]).max(); assert err<.0002 and np.array_equal(np.asarray(ps).argmax(1),p[overlapping].argmax(1))
        src.save_npz(out,id=ids,y=y,probs=p)
        records[str(s)]=dict(path=str(out.relative_to(ROOT)),sha256=src.file_hash(out),source_sha256=src.file_hash(original),expanded_fit_id_matches=sum(int(k) in known_ids for k in ids),historical_fit_prediction_comparison=len(overlapping),max_abs_prob_difference=float(err),top1_agreement_same_ID=1.0)
        src.dump_json(OUT/'target_manifest.json',dict(design_lock_sha256=src.file_hash(lock),targets=records));print(s,records[str(s)],flush=True)

if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.backends.nnpack.set_flags(False)
    with threadpool_limits(limits=1):main()

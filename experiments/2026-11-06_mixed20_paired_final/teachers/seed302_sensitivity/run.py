"""Evaluate a second previously published expanded teacher on the same paired B student."""
import argparse
import csv
import json
import os
import sys
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import numpy as np


HERE = Path(__file__).resolve().parent
PRIMARY = HERE.parent.parent
ROOT = PRIMARY.parents[1]
TRAIN = PRIMARY / 'training'
sys.path.insert(0, str(PRIMARY / 'teachers'))
sys.path.insert(0, str(TRAIN))
sys.path.insert(0, str(PRIMARY / 'evaluation'))
import expanded
import fit
import readout

SEEDS = range(201,206)
SOURCE = 302
ARM = 'B_newKD'


def freeze():
    local = HERE / 'training'
    local.mkdir(exist_ok=True)
    for name in ['protocol.json','fit.py','model.py']:
        path = local / name
        if not path.exists():
            path.symlink_to(os.path.relpath(TRAIN / name,local))
        assert expanded.file_hash(path) == expanded.file_hash(TRAIN / name)
    meta = dict(
        status='registered before s302 targets, s302 student fits and readout; original T=1 campaign results may be known',
        selection='Run the other archived deployment seed, no averaging of teacher logits, no teacher or student tuning.',
        predeclared_student_seeds=list(SEEDS), teacher_seed=SOURCE, arm=ARM, T=1, alpha=.5,
        selection_student='same February macro-F1, then lower CE, then earlier epoch',
        training='byte-identical parent fit/model/protocol accessed via symlinks; only target path and output dir redirected',
        primary_sha256={k:expanded.file_hash(TRAIN/k) for k in ['fit.py','model.py','protocol.json']},
        model_choices_sha256=expanded.file_hash(expanded.REPLAY/'mixed20/teacher_selected.json'),
        selection_parent='teacher before and after expanded monthly replay were selected using both old 301/302 teachers',
        readout='all 5 paired students at T=1. Report April and May FULL ordinary F1 changes 302-old and 302-301, common additionally.',
        no_extra_data_for_student=True, primary_paths_unchanged=True)
    path = HERE/'protocol.json'
    if path.exists():
        assert expanded.read_json(path)==meta
    else:
        expanded.dump_json(path,meta)


def generate():
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.nnpack.set_flags(False)
    freeze()
    t = expanded.replay_core.Teacher('mixed20',SOURCE)
    folder = HERE/'targets'
    folder.mkdir(exist_ok=True)
    manifest = {'sources':{},'target_files':{}}
    sel = expanded.read_json(expanded.REPLAY / 'mixed20/teacher_selected.json')
    tree_meta = expanded.read_json(expanded.TRANSFER / f'mixed20/tree_{SOURCE}.json')
    files = [expanded.REPLAY / f'mixed20/teacher_{SOURCE}_{sel["step"]}.pt',
             expanded.REPLAY / 'mixed20/teacher_selected.json',
             expanded.TRANSFER / f'mixed20/feature_{SOURCE}.pt',
             expanded.TRANSFER / f'mixed20/neural_{SOURCE}.pt',
             expanded.TRANSFER / 'mixed20'/tree_meta['file']]
    assert expanded.file_hash(files[0])==sel['sha256'][str(SOURCE)]
    manifest['sources'] = {str(p.relative_to(ROOT)):expanded.file_hash(p) for p in files}
    for seed in SEEDS:
        path=fit.INPUTS / f'google_included20_s{seed}.npz'
        rows=fit.read_input(path)
        with np.load(expanded.SCHOOL / f'main_seed{seed}.npz') as official:
            take = official['rank']<200
            assert all(np.array_equal(official[k][take],rows[k]) for k in ['id','X','y'])
        probs=t.prob(rows['X']).astype('f4')
        assert probs.shape==(4000,20) and np.all(np.isfinite(probs)) and np.allclose(probs.sum(1),1)
        output=folder/f's{seed}.npz'
        expanded.save_npz(output,id=rows['id'],y=rows['y'],probs=probs)
        manifest['target_files'][str(seed)]=dict(input_sha256=expanded.file_hash(path),sha256=expanded.file_hash(output))
    expanded.dump_json(HERE/'manifest.json',manifest)
    expanded.HERE=HERE
    expanded.TEACHER_SEED=SOURCE
    expanded.evaluate(t)
    base = t.old.base
    parts = [base.extractor.pub.backbone,base.deep.backbone,base.deep.head,base.head,t.head]
    with np.load(files[-1]) as z:
        resources=dict(neural_parameters=sum(v.numel() for m in parts for v in m.parameters()),
            fixed_projections=sum(v.numel() for v in base.extractor.proj.values()),
            trees=len(z['root']),nodes=len(z['feature']),split_nodes=int((z['feature']>=0).sum()),
            tree_bytes=files[-1].stat().st_size)
    expanded.dump_json(HERE/'resources.json',resources)


def train(seed):
    freeze()
    fit.HERE=HERE/'training'
    fit.TEACHERS=HERE
    output=fit.HERE/'runs'/f'{ARM}_s{seed}'/'metrics.json'
    if not output.exists():
        fit.train(seed, ARM)
    current=expanded.read_json(output)
    prior=expanded.read_json(TRAIN/'runs'/f'{ARM}_s{seed}'/'metrics.json')
    for key in ['protocol_sha256','initial_state_sha256','batch_order_sha256','steps','parameters',
                'train_ids_sha256','validation_ids_sha256']:
        assert current[key]==prior[key],(key,seed)
    assert current['target']['sha256']==expanded.read_json(HERE/'manifest.json')['target_files'][str(seed)]['sha256']


def evaluate():
    readout.EXPERIMENT=HERE
    readout.PRED=HERE/'predictions'
    metadata={m:readout.full_meta(m) for m in readout.MONTHS}
    x={}
    for m in readout.MONTHS:
        with np.load(readout.PREP/f'evaluation_{m}.npz') as d:x[m]=d['X']
    args=SimpleNamespace(threads=1,batch=256,runs=[(ARM,s) for s in SEEDS],meta=metadata,x=x)
    readout.student_batch(args)


def summary():
    metrics=[]
    for month in readout.MONTHS:
        meta=readout.full_meta(month)
        for seed in SEEDS:
            readout.PRED=HERE/'predictions'
            p302,_=readout.get_prediction(ARM,seed,month,meta)
            readout.PRED=PRIMARY/'evaluation/predictions'
            p301,_=readout.get_prediction(ARM,seed,month,meta)
            old,_=readout.get_prediction('B_oldKD',seed,month,meta)
            for split,mask in [('school_full',np.ones(len(p302),dtype=bool)),('common',meta['common'])]:
                old_v, v301, v302 = [100*expanded.simple_metrics(meta['y'][mask],p[mask])['natural']
                                     for p in [old,p301,p302]]
                metrics.append(dict(month=int(month),split=split,seed=seed,rows=int(mask.sum()),
                        old_kd_f1=old_v,teacher301_kd_f1=v301,teacher302_kd_f1=v302,
                        delta302_old_pp=v302-old_v,delta302_301_pp=v302-v301))
    with (HERE/'student_pair_scores.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(metrics[0]));writer.writeheader();writer.writerows(metrics)
    groups = {}
    for m in readout.MONTHS:
        groups[m]={}
        for pop in ['school_full','common']:
            sub=[r for r in metrics if r['month']==int(m) and r['split']==pop]
            groups[m][pop]={k:mean(r[k] for r in sub) for k in
                ['old_kd_f1','teacher301_kd_f1','teacher302_kd_f1','delta302_old_pp','delta302_301_pp']}
            print(m,pop,groups[m][pop],flush=True)
    expanded.dump_json(HERE/'summary.json',groups)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['freeze','targets','train','evaluate','summary'])
    parser.add_argument('--seed',type=int,choices=SEEDS)
    a=parser.parse_args()
    if a.stage=='train':train(a.seed)
    elif a.stage=='freeze':freeze()
    elif a.stage=='targets':generate()
    elif a.stage=='evaluate':evaluate()
    elif a.stage=='summary':summary()

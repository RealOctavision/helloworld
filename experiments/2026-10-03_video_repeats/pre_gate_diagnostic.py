"""Read frozen classifiers before rejection; preserve registered inputs and gates."""
from pathlib import Path
from datetime import datetime, timezone
from collections import Counter
import json, sys
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'2026-10-03_input_contract'))
import replay as r
from run_deadline_score_probe import ranking_scores


def logits_rows(logits,y,c,classes):
    assert logits.shape==(len(y),len(classes)) and torch.isfinite(logits).all()
    p=(logits/c['temperature']).softmax(1).numpy()
    scores=ranking_scores(logits,c['temperature']);z=logits.numpy();pred=z.argmax(1)
    results=[]
    for i,label in enumerate(y):
        accepted=bool(scores['entropy'][i]>=c['accept_threshold'])
        top=np.argsort(-p[i],kind='stable')[:3]
        results.append(dict(true_index=int(label),true_class=classes[int(label)],
            true_class_rank=int(1+(z[i]>z[i,label]).sum()),
            argmax_index=int(pred[i]),argmax=classes[int(pred[i])],argmax_correct=bool(pred[i]==label),
            true_class_probability=float(p[i,label]),top1_top2_probability_margin=float(scores['margin'][i]),
            entropy_score=float(scores['entropy'][i]),normalized_entropy=float(1-scores['entropy'][i]),
            accepted_at_saved_gate=accepted,post_rejection_prediction=classes[int(pred[i])] if accepted else 'REJECT',
            top3=[dict(label=classes[int(j)],probability=float(p[i,j])) for j in top]))
    return results


def summarize(rows):
    n=len(rows);correct=[r for r in rows if r['argmax_correct']];accepted=[r for r in rows if r['accepted_at_saved_gate']]
    return dict(n=n,argmax_correct=len(correct),argmax_wrong=n-len(correct),accepted=len(accepted),
        accepted_correct=sum(r['argmax_correct'] for r in accepted),accepted_wrong=sum(not r['argmax_correct'] for r in accepted),
        rejected_but_argmax_correct=sum(r['argmax_correct'] and not r['accepted_at_saved_gate'] for r in rows),
        rejected_and_argmax_wrong=sum(not r['argmax_correct'] and not r['accepted_at_saved_gate'] for r in rows),
        true_rank_counts=dict(Counter(str(r['true_class_rank']) for r in rows)),
        true_rank_median=float(np.median([r['true_class_rank'] for r in rows])) if n else None,
        true_rank_max=max((r['true_class_rank'] for r in rows),default=None),
        true_class_probability_median=float(np.median([r['true_class_probability'] for r in rows])) if n else None,
        argmax_counts=dict(Counter(r['argmax'] for r in rows)))


def main():
    plan_path=HERE/'pre_gate_plan.json';plan=r.READ(plan_path);sources={plan_path,Path(__file__)}
    def verify(path,expected):
        assert r.sha256(path)==expected,f'Changed source: {path}'
        sources.add(path)
    protocol_path=r.HERE/'frozen_protocol.json';verify(protocol_path,plan['protocol_sha256']);protocol=r.READ(protocol_path);classes=protocol['class_order']
    for module in [r,r.g,r.runner,__import__('benchmark_deadline_temporal_gate'),__import__('run_deadline_score_probe'),
            __import__('run_deadline_latency_budget'),__import__('run_one_second_input'),__import__('teacher_lab'),r.runner.legacy]:
        p=Path(module.__file__);relative=str(p.relative_to(r.ROOT))
        if relative in protocol['sources']:verify(p,protocol['sources'][relative]['sha256'])
        else:sources.add(p)
    items=[]
    for relative,sha in plan['input_sources_sha256'].items():
        path=r.ROOT/relative;verify(path,sha);d=r.READ(path)
        assert d['seeds']==plan['seeds']
        items.extend(d['inputs'])
    keys=lambda x:(x['experiment'],x.get('folder'),x['role'],x['session_id'],x['input_sha256'])
    assert [keys(x) for x in items]==[keys(x) for x in plan['capture_inputs']]
    assert len(items)==18
    x=np.array([x['raw_ppi'] for x in items],dtype=np.int32)
    assert all(x['expected_endpoint_class']=='youtube' for x in items);y=np.full(len(items),classes.index('youtube'),np.int64)
    input_x=torch.from_numpy(r.runner.clip(x))
    pool_path=r.ROOT/plan['reference_pool'];verify(pool_path,plan['reference_pool_sha256'])
    pool_plan_path=pool_path.parent/'plan.json';sources.add(pool_plan_path);pool_plan=r.READ(pool_plan_path)
    assert next(c['pool_sha256'] for c in pool_plan['cases'] if c['name']=='202505_known')==plan['reference_pool_sha256']
    with np.load(pool_path,allow_pickle=False) as a:pool={k:a[k] for k in a.files}
    assert len(pool['y'])==512 and ((pool['y']>=0)&(pool['y']<len(classes))).all()
    reference_x=torch.from_numpy(r.runner.clip(r.cropped(pool['X'],500)))
    captures=[{k:item[k] for k in ['experiment','folder','role','session_id','playback_verified','expected_endpoint_class','input_sha256']} for item in items]
    for item in captures:item['models']={}
    references=[dict(id=int(i),source_index=int(k),true_index=int(y),true_class=classes[int(y)],models={})
        for i,k,y in zip(pool['id'],pool['source_indices'],pool['y'])]
    parity=[];summaries={};models_verified={};calibrations={}
    for seed in plan['seeds']:
        summaries[seed]={};models_verified[seed]={};calibrations[seed]={}
        for role in plan['models']:
            ref=protocol['seeds'][seed];info=ref['models'][role]
            for key in ['checkpoint_path','config_source','metrics_source','class_order_source']:
                relative=info[key];verify(r.ROOT/relative,protocol['sources'][relative]['sha256'])
            assert r.READ(r.ROOT/info['class_order_source'])['classes']==classes
            run=r.ROOT/info['run_dir'];model,config,record=r.g.load_run(run.parents[2],run,'cpu')
            assert config['drop'] is None and r.runner.legacy.CLASSES==classes
            assert record['checkpoint_sha256']==info['checkpoint_sha256'];model.requires_grad_(False)
            c=ref['calibration' if role=='original' else 'temporal_calibration'];calibrations[seed][role]=c
            # Match the saved independent batch1 forwards exactly for capture parity.
            logits=torch.cat([model(input_x[i:i+1]) for i in range(len(items))])
            rows=logits_rows(logits,y,c,classes);errors=[]
            for i,row in enumerate(rows):
                expected=items[i]['seeds'][seed][role]
                error=abs(row['entropy_score']-expected['entropy_score']);errors.append(error)
                assert error<=1e-6,(seed,role,i,error)
                assert row['accepted_at_saved_gate']==expected['accepted']
                assert row['post_rejection_prediction']==expected['prediction']
                captures[i]['models'].setdefault(seed,{})[role]=row
            parity.append(dict(seed=seed,model=role,rows=len(rows),max_entropy_abs_error=max(errors),
                acceptance_exact=True,post_rejection_labels_exact=True))
            reference_logits=torch.cat([model(reference_x[i:i+64]) for i in range(0,len(references),64)])
            rr=logits_rows(reference_logits,pool['y'],c,classes)
            for i,row in enumerate(rr):references[i]['models'].setdefault(seed,{})[role]=row
            groups={}
            for playback in [False,True]:
                for scope in ['main_document','media_endpoint']:
                    label=('verified_playback' if playback else 'initial_unverified')+'_'+scope
                    groups[label]=summarize([row for i,row in enumerate(rows) if items[i]['playback_verified']==playback and items[i]['role']==scope])
            groups['may_reference_all_known']=summarize(rr)
            groups['may_reference_youtube']=summarize([row for row in rr if row['true_class']=='youtube'])
            summaries[seed][role]=groups
            models_verified[seed][role]=dict(checkpoint_sha256=info['checkpoint_sha256'],class_order_exact=True,parameters=sum(p.numel() for p in model.parameters()))
            if seed=='42' and role=='original':
                assert np.array_equal([x['accepted_at_saved_gate'] for x in rr],pool['accepted'])
                assert np.array_equal([x['argmax_index'] if x['accepted_at_saved_gate'] else -1 for x in rr],pool['original_pred'])
                error=float(np.max(np.abs(np.array([x['entropy_score'] for x in rr])-pool['entropy'])))
                np.testing.assert_allclose([x['entropy_score'] for x in rr],pool['entropy'],atol=1e-6,rtol=0)
                parity.append(dict(seed=seed,model=role,reference='existing May pool saved seed42 original predictions',rows=512,
                    max_entropy_abs_error=error,acceptance_exact=True,post_rejection_labels_exact=True))
            print(seed,role,'verified_media',groups['verified_playback_media_endpoint'],flush=True)
            del model
    result=dict(status='diagnostic_complete',completed_utc=datetime.now(timezone.utc).isoformat(),
        plan_sha256=r.sha256(plan_path),new_fits=0,new_calibration_fits=0,gate_changes=0,seed_selection=False,
        capture_inputs=len(captures),reference_inputs=len(references),capture_model_outputs=108,reference_model_outputs=3072,
        parity=parity,models_verified=models_verified,calibrations=calibrations,class_order=classes,
        metrics_definition=dict(true_rank='1 + number of logits strictly greater than true-class logit; ties share rank',
            argmax='First maximum logit index in frozen class order',true_class_probability='Softmax(logits / frozen model-specific temperature) for savedtrue class; not proof of calibration on newdomain',
            top1_top2_probability_margin='Difference of two largest temperature-scaledsoftmax probabilities',
            entropy_score='1 - H(softmax)/log(20); fixed model-specific threshold; not correctness probability'),
        summaries=summaries,captures=captures,may_reference=references,
        limitations=plan['limitations']+['Models are assessed independently before routing; temporal acceptance is its own frozen gate, not q30 acceptance.',
            'Mayreference all-known512 cannot establish unknown-rejection performance. No decision threshold was optimized or suggested from these data.'],
        sources_sha256={str(p.relative_to(r.ROOT)):r.sha256(p) for p in sorted(sources)})
    r.runner.atomic_json(HERE/'pre_gate_diagnostic.json',result)
    print('SAVED',HERE/'pre_gate_diagnostic.json',flush=True)

if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    with torch.inference_mode(),torch.backends.nnpack.flags(enabled=False):main()

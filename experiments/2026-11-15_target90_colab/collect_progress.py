from pathlib import Path
import json,csv
HERE=Path(__file__).resolve().parent
classes=json.loads((HERE/'data/manifest.json').read_text())['classes']
overall=[];services=[];months=[];records={}
for run in sorted((HERE/'runs').iterdir()):
    chosen=HERE/'full_selection'/run.name/'length_results/metrics.json'
    if not chosen.exists():continue
    cfg=json.loads((run/'protocol.json').read_text());m=json.loads(chosen.read_text())
    ov=m['overall'];records[run.name]=(cfg,ov)
    scope='whole_flow' if cfg.get('stats_mode')=='full' else 'first30'
    overall.append([run.name,scope,cfg['arm'],cfg['train_rows'],cfg['cap'],cfg['steps'],cfg.get('readout'),cfg.get('stats_mode',''),cfg.get('architecture','cnn'),cfg['steps']+(48000 if cfg.get('warmstart') else 0),cfg.get('stats_training_updates',0),cfg.get('stats_training_rounds',0),cfg.get('tree_training_rounds',0),cfg.get('budget_note',''),100*ov['macro_f1'],100*ov['accuracy']])
    for j,c in enumerate(classes):services.append([run.name,scope,cfg['arm'],c,ov['support'][j],100*ov['precision'][j],100*ov['recall'][j],100*ov['f1'][j]])
    for month,mm in m['by_month'].items():months.append([run.name,scope,cfg['arm'],month,mm['rows'],sum(s>0 for s in mm['support']),100*mm['macro_f1'],100*mm['supported_macro_f1'],100*mm['accuracy']])
for filename,header,rows in [
    ('selection_overview.csv',['model','observation','arm','train_rows','cap','updates','readout','stats_mode','architecture','cnn_nominal_total_updates','extra_statistics_neural_updates','extra_statistics_boost_rounds','extra_residual_boost_rounds','budget_note','macro_f1_53_pct','accuracy_pct'],overall),
    ('selection_services.csv',['model','observation','arm','service','support','precision_pct','recall_pct','f1_pct'],services),
    ('selection_months.csv',['model','observation','arm','month','rows','supported_classes','macro_f1_53_pct','supported_macro_f1_pct','accuracy_pct'],months)]:
    with (HERE/filename).open('w') as f:w=csv.writer(f);w.writerow(header);w.writerows(rows)
pairs=[]
keys=['steps','batch','seed','lr','sampler_power','bn_mode','warmstart_sha256']
for arm in ['no_ipt','with_ipt']:
    for head in ['mlp','ordered_residual']:
        a=f'continue_{head}_30000_{arm}_s1815';b=f'continue_{head}_100000_{arm}_s1815'
        if not all(k in records for k in [a,b]):continue
        ca,ma=records[a];cb,mb=records[b]
        assert all(ca[k]==cb[k] for k in keys)
        pairs.append(dict(effect='more_data_same_updates',arm=arm,control=a,candidate=b,delta_pp=100*(mb['macro_f1']-ma['macro_f1'])))
    for cap in [30000,100000]:
        a=f'continue_mlp_{cap}_{arm}_s1815';b=f'continue_ordered_residual_{cap}_{arm}_s1815'
        if not all(k in records for k in [a,b]):continue
        ca,ma=records[a];cb,mb=records[b]
        assert all(ca[k]==cb[k] for k in keys+['train_indices_sha256'])
        aa=json.loads((HERE/'runs'/a/'complete.json').read_text());bb=json.loads((HERE/'runs'/b/'complete.json').read_text())
        assert aa['batch_order_sha256']==bb['batch_order_sha256']
        pairs.append(dict(effect='ordered_branch_same_data_updates',arm=arm,control=a,candidate=b,delta_pp=100*(mb['macro_f1']-ma['macro_f1'])))
(HERE/'controlled_selection_effects.json').write_text(json.dumps(pairs,indent=2)+'\n')
for row in overall:print(row[0],round(row[-2],4))
print('CONTROLLED_EFFECTS',json.dumps(pairs))
# Additional paired comparisons; never attribute added training to architecture alone.
for arm in ['no_ipt','with_ipt']:
    designs=[('whole_flow_input_same_joint_model',f'flow_zero_30000_{arm}_s1815',f'flow_full_30000_{arm}_s1815',keys+['flow_lr','train_indices_sha256']),
       ('position_readout_same_fresh_data_updates',f'fresh_mlp_100000_{arm}_s815',f'fresh_position_100000_{arm}_s815',keys+['train_indices_sha256']),
       ('whole_flow_input_same_residual_boosting',f'tree_residual_first30_30000_{arm}_s3815',f'tree_residual_whole_flow_30000_{arm}_s3815',keys+['tree_training_rounds','tree_train_indices_sha256','base_checkpoint_sha256'])]
    for effect,a,b,check in designs:
        if not all(k in records for k in [a,b]):continue
        ca,ma=records[a];cb,mb=records[b];assert all(ca[k]==cb[k] for k in check)
        if effect=='whole_flow_input_same_residual_boosting':assert ca['tree_params']==cb['tree_params']
        else:
            aa=json.loads((HERE/'runs'/a/'complete.json').read_text());bb=json.loads((HERE/'runs'/b/'complete.json').read_text());assert aa['batch_order_sha256']==bb['batch_order_sha256']
        pairs.append(dict(effect=effect,arm=arm,control=a,candidate=b,delta_pp=100*(mb['macro_f1']-ma['macro_f1'])))
(HERE/'controlled_selection_effects.json').write_text(json.dumps(pairs,indent=2)+'\n')

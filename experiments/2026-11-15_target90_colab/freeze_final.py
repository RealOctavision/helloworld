"""Choose on selection only, before transferring/scoring test arrays."""
from pathlib import Path
import json,hashlib,datetime
HERE=Path(__file__).resolve().parent
def sha(p):return hashlib.file_digest(Path(p).open('rb'),'sha256').hexdigest()
assert (HERE/'fresh_complete.json').exists() and (HERE/'flow_complete.json').exists()
for name in ['blend_complete.json','fresh_blend_complete.json','tree_complete.json','stats_tree_complete.json']:
    assert (HERE/name).exists(),name
assert not (HERE/'frozen_final.json').exists()
records=[];candidates=[]
for run in sorted((HERE/'runs').iterdir()):
    s=HERE/'full_selection'/run.name/'length_selection.json'
    if not (run/'complete.json').exists() or not s.exists():continue
    cfg=json.loads((run/'protocol.json').read_text());v=json.loads(s.read_text())['selected']['macro_f1']
    arch=cfg.get('architecture','cnn')
    rank=7 if arch=='stats_tree_blend' else 6 if arch=='tree_residual' else (5 if isinstance(cfg.get('stats_weight'),list) else 4) if arch=='stats_blend' else 3 if 'stats_mode' in cfg else {'mlp':0,'position':1,'ordered_residual':2}.get(cfg.get('readout'),2)
    candidates.append(dict(run=run.name,arm=cfg['arm'],scope='whole_flow' if cfg.get('stats_mode')=='full' else 'first30',
        validation_macro_f1=v,stats_mode=cfg.get('stats_mode'),simplicity_rank=rank))
def add(tag,checkpoint,bias_file,scope,arm,selection=None):
    records.append(dict(tag=tag,checkpoint=str(checkpoint.relative_to(HERE)),checkpoint_sha256=sha(checkpoint),
        bias_file=str(bias_file.relative_to(HERE)),bias_sha256=sha(bias_file),scope=scope,arm=arm,
        validation_macro_f1=selection))
for scope in ['first30','whole_flow']:
    for arm in ['no_ipt','with_ipt']:
        eligible=[r for r in candidates if r['scope']==scope and r['arm']==arm]
        maximum=max(r['validation_macro_f1'] for r in eligible)
        near=[r for r in eligible if r['validation_macro_f1']>=maximum-.0005]
        best=min(near,key=lambda r:(r['simplicity_rank'],-r['validation_macro_f1'],r['run']))
        add(f'{scope}_{arm}',HERE/'runs'/best['run']/'best.pt',HERE/'full_selection'/best['run']/'length_bias.json',scope,arm,best['validation_macro_f1'])
for arm in ['no_ipt','with_ipt']:
    for kind in ['single','ensemble']:
        track=f'single_{arm}' if kind=='single' else arm;p=HERE/'references'/track
        add(f'reference_{kind}_{arm}',p/'model.pt',p/'bias.json','first30',arm)
frozen=dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),selection_only=True,
    excluded_optional_family=dict(family='classwise NN expert gates',reason='Second runtime loss left no recovered gate checkpoints. Entire six-candidate family excluded before test transfer; recovered36 candidates retained. Earlier logged gate improvements0.01-0.02pp were below recovered statistics-tree candidates. No test used for this decision.'),
    primary_metric='ordinary unweighted fixed53 Macro-F1',target=.9,candidates=records,
    selection_rule='within0.05 percentage points of best selection Macro-F1, prefer simpler:MLP,position,ordered,flowbranch,scalarNNblend,classwiseNNblend,residualtree,statstreeblend; fixed before test upload',
    selection_candidates=candidates,cohorts=json.loads((HERE/'prepared_cohorts.json').read_text()),
    source_sha256={n:sha(HERE/n) for n in ['core.py','evaluate.py','flow_core.py','stats_model.py','hybrid_core.py','residual_tree.py','final_eval.py']},
    limitations=['Same-corpus all-month interpolation, not future-month or external-site generalization',
        'XS reference test was already reported; M confirmation excludes XS IDs but may share test input groups',
        'Whole-flow models require longer observation than the first30 models'])
(HERE/'frozen_final.json').write_text(json.dumps(frozen,indent=2)+'\n')
(HERE/'frozen_final.sha256').write_text(sha(HERE/'frozen_final.json')+'\n')
print(json.dumps(records,indent=2))

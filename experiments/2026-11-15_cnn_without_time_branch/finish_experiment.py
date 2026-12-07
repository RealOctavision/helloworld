"""Matched calibration/selection, immutable test scoring, then paired cost measurement."""
import subprocess, sys
from datetime import datetime, timezone
from core import *


def run(script, *args):
    subprocess.run([sys.executable,'-B','-u',str(HERE/script),*map(str,args)],check=True)


def main():
    experiment = json.loads((HERE/'PROTOCOL.json').read_text())
    baseline = Path(experiment['baseline_run'])
    candidate = HERE/'runs/physical_no_ipt_mlp_medium30k_s815'
    original = json.loads((baseline/'complete.json').read_text())
    completed = json.loads((candidate/'complete.json').read_text())
    before = json.loads((baseline/'protocol.json').read_text())
    after = json.loads((candidate/'protocol.json').read_text())
    keys = ['seed','steps','batch','cap','lr','eval_every','device','sampler_power','time_aug',
            'initial','bn_mode','time_mode','source','readout','threads','train_rows',
            'train_indices_sha256','train_manifest_sha256','manifest_sha256','public_sha256',
            'sample_prior','calibration_rows','selection_rows']
    for k in keys: assert before[k] == after[k], k
    assert original['batch_order_sha256'] == completed['batch_order_sha256']
    dump(HERE/'matching_verification.json',{'matched_fields':keys,'all_match':True,
        'same_batch_order':True,'batch_order_sha256':completed['batch_order_sha256'],
        'baseline_checkpoint_unchanged':sha(baseline/'best.pt')==experiment['baseline_checkpoint_sha256'],
        'baseline_updates':original['completed_steps'],'candidate_updates':completed['completed_steps']})
    selected = HERE/'full_selection'/candidate.name
    if not (selected/'selection.json').exists():
        run('calibrate_full.py',candidate,'--device','mps','--threads',4)
    if not (selected/'length_selection.json').exists():run('fit_length_bias.py',candidate)
    ordinary = json.loads((selected/'selection.json').read_text())['selected']['macro_f1']
    length = json.loads((selected/'length_selection.json').read_text())['selected']['macro_f1']
    use_length = length > ordinary
    bias = selected/('length_bias.json' if use_length else 'selected_bias.json')
    freeze = HERE/'frozen_selection.json'
    if not freeze.exists():
        dump(freeze,{'created_utc':datetime.now(timezone.utc).isoformat(),
            'purpose':'Requested post-hoc architectural comparison on existing test; no test-based tuning',
            'rule':'Same class/length bias candidate procedures as baseline; highest full-selection F1, class wins ties',
            'candidates':[{'run':candidate.name,'run_path':str(candidate),'checkpoint_sha256':sha(candidate/'best.pt'),
                'bias_file':str(bias),'bias_sha256':sha(bias),'data_manifest_sha256':sha(DATA/'manifest.json'),
                'selection_macro_f1':max(ordinary,length),'decision':'length' if use_length else 'class'}]})
    if not (HERE/'full_test'/candidate.name/'evaluation.json').exists():
        run('evaluate.py',candidate,'--split','test','--device','mps','--threads',4,'--bias-file',bias,'--freeze',freeze)
    if not (HERE/'converted/comparison.json').exists(): run('conversion_control.py')
    if not (HERE/'benchmark.json').exists(): run('benchmark_pair.py')
    run('report.py')


if __name__=='__main__':main()

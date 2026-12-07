"""One focused check: recovery must keep the failed recipe and its control distinct."""
import json
from pathlib import Path
import resume_transfer


def check():
    selected = json.loads((Path(__file__).parent / 'teacher_results/teacher_summary.json').read_text())['selected']['config']
    plan = dict(name='P_masked_public', objective='masked', init='public')
    original = dict(selected, name='Transfer_P_masked_public', tap='pooled',
                    encoder_path='/tmp/encoder.pt', budget=1000, batch=256)
    recovered = resume_transfer.transfer_config(selected, plan, '/tmp/encoder.pt', 1000)
    assert recovered['name'] != original['name'], 'Recovery would overwrite failed artifacts'
    assert recovered['lr'] < original['lr']
    changed = {k for k in original if original[k] != recovered[k]}
    assert changed == {'lr', 'name'}, changed
    control = resume_transfer.recovery_control(recovered)
    assert 'encoder_path' not in control and control['budget'] == recovered['budget']
    assert all(control[k] == recovered[k] for k in ['lr', 'tap', 'batch', 'bn_freeze', 'seed'])
    normal = resume_transfer.transfer_config(selected, plan, '/tmp/encoder.pt', 200)
    assert normal['lr'] == selected['lr'] and normal['name'] == 'Transfer_P_masked_public'
    print('RECOVERY_RECIPE_AND_MATCHED_CONTROL_CHECK_PASSED')


if __name__ == '__main__':
    check()

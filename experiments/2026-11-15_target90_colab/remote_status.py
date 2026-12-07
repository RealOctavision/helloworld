from pathlib import Path
import json,subprocess
root=Path('/content/target90')
if (root/'campaign.log').exists() and not (root/'stage1_complete.json').exists():
    lines=(root/'campaign.log').read_text().splitlines()
    print('\n'.join([s for s in lines if s.startswith(('VALID','DONE','LAUNCH','Traceback','AssertionError'))][-8:]))
    print('\n'.join(lines[-3:]))
print(subprocess.run(['nvidia-smi','--query-gpu=name,utilization.gpu,memory.used','--format=csv,noheader'],capture_output=True,text=True).stdout)
for p in sorted((root/'runs').glob('*/complete.json')):
    if p.parent.name.startswith('continue_') and (root/'stage1_complete.json').exists():continue
    d=json.loads(p.read_text());print(p.parent.name,round(100*d['best_selection_macro_f1'],4),round(d['elapsed_seconds'],1))
print('STAGE1_COMPLETE', (root/'stage1_complete.json').exists())
if (root/'full_selection.log').exists() and not (root/'full_selection_complete.json').exists():print('FULL_SELECTION_LOG\n'+(root/'full_selection.log').read_text()[-1600:])
print('FULL_SELECTION_COMPLETE',(root/'full_selection_complete.json').exists())
if (root/'flow.log').exists():
    lines=(root/'flow.log').read_text().splitlines()
    print('FLOW\n'+'\n'.join([s for s in lines if s.startswith(('VALID','DONE','FLOW_LAUNCH','FULL_SELECTED','LENGTH_BIAS'))][-7:]+lines[-2:]))
print('FLOW_SMOKE',(root/'flow_smoke.json').exists(),'FLOW_COMPLETE',(root/'flow_complete.json').exists())
if (root/'fresh.log').exists():
    lines=(root/'fresh.log').read_text().splitlines()
    print('FRESH\n'+'\n'.join([s for s in lines if s.startswith(('VALID','DONE','FRESH_LAUNCH','FULL_SELECTED','LENGTH_BIAS'))][-5:]+lines[-2:]))

import pathlib,json,os
root=pathlib.Path('/content/external_ipt')
for f in ['training/status.json']:
    p=root/f
    if p.exists():print(p.read_text())
if (root/'job.log').exists():print('\n'.join((root/'job.log').read_text().splitlines()[-5:]))
if (root/'pid').exists():
    try:os.kill(int((root/'pid').read_text()),0);print('process_exists=True')
    except ProcessLookupError:print('process_exists=False')

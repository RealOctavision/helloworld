"""Apply the shared tree scores to the locally trained seed and finish the paired analysis."""
import json
from pathlib import Path
from finish_local import ROOT,wait,run

if __name__=='__main__':
    wait(ROOT/'815/joint.json')
    wait(ROOT/'tree_cache/received.json')
    run('score_815','score51.py','seed','--device','mps','--seed','815')
    run('rank_815','rank51.py','fit','--seed','815')
    for seed in ('816','817'):
        wait(ROOT/seed/'remote_receipt.json')
    run('comparison','compare.py')
    run('write_report','report.py')

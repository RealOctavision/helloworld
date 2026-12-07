"""Materialize inference-only inputs for development leaders before opening the reserved labels."""
from shared import *
from selection import CUTOFF,choose
from graph_scan import scan
from slim import package_for
from unscored import prepare
import datetime,sys
def graph_steps(name):
    tag=name.rsplit('-balanced',1)[0];path=P/'runs'/tag/'lock.json'
    if tag.startswith('fold_'):return [(tag[5:],False)]
    if not path.is_file():return []
    cfg=json.loads(path.read_text())
    if tag.startswith(('cycle_','motif_','fusion_','mask_','calfamily_','chooser_','domain_')):
        return [(cfg['anchor'],True)]+[(s,False) for s in cfg.get('members',[])]
    if tag.startswith(('repair_','hidden_','complement_')):return [(cfg['anchor'],False)]
    if tag.startswith('blend_'):return [(s,False) for s in cfg['members']]
    return []
def once():
    choose(False);lock=json.loads((P/'development_snapshot.json').read_text())
    for k in ('canonical','header_only'):
        who=lock[k]
        for name,edges in graph_steps(who):scan('blind',name,edges)
    for k in ('student','compact'):prepare(lock[k][5:])
    # All public benchmark numbers remain secondary to the 240,000 development flows.
    for k in ('canonical','header_only'):
        who=lock[k];dst=P/'scores/test'/(who+'.json')
        if not dst.exists() and (k=='canonical' or (P/'cache/test/tls_ready.json').exists()):
            local_evaluation().run('test',[who])
if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):
        while datetime.datetime.now(datetime.timezone.utc)<CUTOFF-datetime.timedelta(minutes=2):
            once()
            if len(sys.argv)>1:break
            time.sleep(270)

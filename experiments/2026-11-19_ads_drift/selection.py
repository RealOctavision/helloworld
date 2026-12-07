"""Freeze development winners before any reserved-cohort evaluation."""
from shared import *
from student_dev import assess
import datetime,hashlib,os,time
CUTOFF=datetime.datetime.fromisoformat(json.loads((P/'selection_rules.json').read_text())['selection_cutoff_utc'].replace('Z','+00:00'))

def choose(commit=False):
    now=datetime.datetime.now(datetime.timezone.utc)
    if commit and now<CUTOFF:raise ValueError('The registered development window is still open')
    final=P/'final_lock.json'
    if final.exists():
        print('existing frozen selection',json.loads(final.read_text())['canonical']);return
    cutoff=min(now,CUTOFF).timestamp();records=[];ref=P/'cache/valid';y=read(ref,'y')
    base=measure(y,read(ref,'score').argmax(1))
    records.append(dict(model='base',extended=False,acc=base['accuracy'],f1=base['macro_f1'],file='original frozen output'))
    def record(path,name):
        if path.stat().st_mtime>cutoff:return
        try:cfg=json.loads(path.read_text())
        except json.JSONDecodeError:return
        if not isinstance(cfg,dict) or name=='tri_hdr_host':return
        head=any(k in name for k in ('tls','header','hdr'))
        for key in ('choice','balanced'):
            if key not in cfg or ('acc' not in cfg[key]) or (key=='balanced' and not name.startswith(('fold_','duel_','repair_'))):continue
            x=cfg[key];tag=name+('-balanced' if key=='balanced' else '')
            records.append(dict(model=tag,extended=head,acc=x['acc'],f1=x.get('f1'),
                file=str(path.relative_to(P)),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    for f in (P/'runs').glob('*/lock.json'):record(f,f.parent.name)
    for f in (P/'runs').glob('*.json'):record(f,f.stem)
    for f in (P/'signature').glob('rank_*.json'):record(f,'retrieve_'+f.stem[5:])
    for f in (P/'neighbours').glob('*/*.json'):
        if f.stem in ('knn','param'):record(f,'near_'+f.parent.name+'_'+f.stem)
    # Rank-only feasibility: a model below the established canonical winner
    # cannot change either decision even if its missing F1 were perfect.
    ev=local_evaluation()
    guaranteed=max(r['acc'] for r in records if not r['extended'] and r['f1'] is not None and r['f1']>=base['macro_f1'])
    for r in records:
        if r['f1'] is None and r['acc']>=guaranteed:
            m=measure(y,ev.prediction('valid',r['model']));assert abs(r['acc']-m['accuracy'])<1.e-6
            r['f1']=m['macro_f1']
    eligible=[r for r in records if r['f1'] is not None and r['f1']>=base['macro_f1']]
    def winner(pool):
        values=sorted(pool,key=lambda a:(a['acc'],a['f1']),reverse=True)
        best=values[0]
        tied=[r for r in values if (r['acc'],r['f1'])==(best['acc'],best['f1'])]
        if len(tied)>1:
            def footprint(r):
                path=P/r['file'];folder=path.parent
                if r['model']=='base':return 0
                if path.name=='lock.json':
                    cfg=json.loads(path.read_text());size=sum(f.stat().st_size for f in folder.iterdir() if f.suffix in ('.txt','.pt','.json'))
                    if 'anchor' in cfg and r['model'].startswith(('cycle_','repair_','mask_')):
                        anchor=P/'runs'/('fold_'+cfg['anchor']);size+=sum(f.stat().st_size for f in anchor.glob('*.txt'))+(anchor/'lock.json').stat().st_size
                    if 'members' in cfg:
                        for m in cfg['members']:size+=sum(f.stat().st_size for f in (P/'runs'/('fold_'+m)).glob('*.txt'))
                    if r['model'].startswith('complement_'):
                        from slim import package_for
                        size+=package_for(cfg['student']).stat().st_size
                        size+=sum(f.stat().st_size for f in (P/'runs'/('fold_'+cfg['anchor'])).glob('*.txt'))
                    return size
                return path.stat().st_size
            best=min(tied,key=footprint)
        return best['model']
    # Tuned-package completion already includes a full reload and a complete
    # 240,000-flow development run; collecting its identity is cheap.
    for path in (P/'slim').glob('*.done.json'):
        if path.stat().st_mtime>cutoff:continue
        if 'full_dev_accuracy' in json.loads(path.read_text()):assess(path.name.split('.')[0])
    small=[]
    for f in (P/'slim').glob('*.package_dev.json'):
        q=json.loads(f.read_text())
        if f.stat().st_mtime>cutoff:
            complete=f.with_name(f.name.replace('.package_dev.json','.done.json'))
            if not complete.exists() or complete.stat().st_mtime>cutoff or 'full_dev_accuracy' not in json.loads(complete.read_text()):continue
        if q['bytes']<2500000:small.append(q)
    assert small
    small.sort(key=lambda a:(a['acc'],a['f1'],-a['bytes']),reverse=True)
    out=dict(locked_at=now.isoformat(),cutoff=CUTOFF.isoformat(),selection_source='valid only',n=len(y),
        canonical=winner([r for r in eligible if not r['extended']]),extended=winner(eligible),
        header_only=winner([r for r in eligible if r['extended']]),student=small[0]['model'],
        compact=next(r['model'] for r in small if r['bytes']<850000),
        controls=['base','fold_basic','fold_aligned','slim_distilled_hard','slim_distilled_original','slim_old'],
        candidates=sorted(records,key=lambda a:-a['acc']),packages=small)
    if commit:
        with final.open('x') as handle:json.dump(out,handle,ensure_ascii=False,indent=2)
    else:dump(P/'development_snapshot.json',out)
    print({k:out[k] for k in ('canonical','extended','student','compact')},len(records),flush=True)
if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):choose('commit' in sys.argv)

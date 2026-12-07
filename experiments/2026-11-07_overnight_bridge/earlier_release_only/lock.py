import tarfile
from datetime import datetime,timezone
from w47_utils import *

def main():
    assert sha(HERE/'PROTOCOL.md')==PROTOCOL
    files={}
    def bind(p,expected=None):
        p=Path(p);p=p if p.is_absolute() else ROOT/p
        actual=sha(p)
        if expected:assert actual==expected,(p,actual,expected)
        files[str(p.relative_to(ROOT))]=actual
    members={}
    with tarfile.open(ARCHIVE) as t:
        for n in ['cohort_raw.npz','cohort_manifest.json','policy.json','servicemap.csv','stats-week.json','references.json','download_receipts.json','README.md']:
            key='cross_period_quic22/'+n
            digest=hashlib.file_digest(t.extractfile(key),'sha256').hexdigest()
            bind(VINTAGE/n,digest);members[key]=digest
        key='code/prepare_quic22_week47.py';members[key]=hashlib.file_digest(t.extractfile(key),'sha256').hexdigest()
    src=load(VINTAGE/'cohort_manifest.json');refs=load(VINTAGE/'references.json')
    assert src['cohort_sha256']==sha(SOURCE) and src['source_sha256']==members[key]
    assert sha(VINTAGE/'policy.json')==refs['policy_sha256'] and src['policy']==load(VINTAGE/'policy.json')
    bind(ARCHIVE);bind(HERE/'PROTOCOL.md');bind(MIX/'classes.json');bind(SIDE/'2026-11-05_all_services/inventory.json')
    bind(ROOT/'research/2026-09-22_plan_support/data/servicemap.csv')
    pool=D/'teacher/extended/deployment';deployment=load(pool/'receipt.json')
    chosen=load(D/'pair_policy/selected.json');assert chosen['selected']['natural']=='macro/0.03'
    bind(D/'pair_policy/selected.json');bind(pool/'receipt.json');bind(MIX/'receipt.json')
    bind(D/'teacher/extended/champion_lock.json')
    for s in [301,302]:
        r=next(x for x in deployment['rows'] if x['seed']==s and x['family']=='champion')
        bind(pool/f'champion_{s}.zip',r['archive_sha'])
        bind(MIX/f'student_{s}.pt',next(x for x in load(MIX/'receipt.json')['verification'] if x['seed']==s)['model_sha'])
        path=D/f'pair_policy/deployed/champion_{s}.joblib'
        bind(path,chosen['files'][str(path.relative_to(ROOT))])
    bind(D/'teacher/package_teacher.py');bind(D/'errors/models.py',chosen['files'][str((D/'errors/models.py').relative_to(ROOT))])
    bind(SP/'teacher/FROZEN.json');bind(SP/'students/selected.json');bind(D/'all53/readout.py')
    f=load(SP/'teacher/FROZEN.json')
    for path,sha256 in f['source_sha256'].items():
        # Data files refer to past model building only; current predictor consumes weights and code.
        if Path(path).suffix in ('.pt','.pth','.py','.txt'):bind(path,sha256)
    for s in [501,502]:
        p=D/f'all53/student447_{s}.json';bind(p)
        base=load(p)['base'];bind(base['path'],base['sha256'])
        head=load(SP/'students/selected.json')['models']['student447']['runs'][str(s)]
        bind(head['head_path'],head['head_sha256'])
    bind(OLD/'evaluation/secondary_binding.json');bind(OLD/'evaluation/secondary_index/index_manifest.json')
    group=load(MIX/'classes.json');assert len(group)==len(set(group))==20 and len(set(names('all53')))==53
    dump(HERE/'lock.json',dict(protocol=PROTOCOL,created=datetime.now(timezone.utc).isoformat(),files=files,archive_members=members,
        roles=dict(mixed20=['champion_zip','expanded_KD_443528_torchscript'],all53=['teacher_fusion','student447_archived']),
        acquisition='Only archived W47 and historical model ingredients. No score or holdout calls.'))
    print('Locked',len(files),'artifacts')

if __name__=='__main__':main()

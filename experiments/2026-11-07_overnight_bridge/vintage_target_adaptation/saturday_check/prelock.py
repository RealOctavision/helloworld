from pathlib import Path
import sys
from datetime import datetime,timezone
K=Path(__file__).resolve().parent
sys.path.insert(0,str(K.parent))
from vintage_utils import *

def main():
    f={}
    def keep(p,s=None):
        v=sha(p);assert not s or v==s,(p,s,v)
        f[str(p.relative_to(ROOT))]=v
    base=load(C/'lock.json');mid=C/'middle_followup';pres=C/'preserve_source_only'
    ml=load(mid/'models_lock.json');pl=load(pres/'models_lock.json');output=load(C/'fit_receipt.json')
    for n in ['fit_receipt.json','lock.json','purchase_rows.npz','test_rows.npz']:keep(C/n)
    keep(C/'fitted_rules.npz',output['files']['fitted_rules.npz'])
    for sd in [301,302]:
        for r in ['champion','expanded_KD']:
            p=ckpt(r,sd);keep(p,base['files'][str(p.relative_to(ROOT))])
    for row in ml['trained']:keep(mid/f"{row['arm']}_s{row['seed']}.pt",row['sha'])
    for n,h in pl['artifacts'].items():keep(pres/n,h)
    for sd in [301,302]:keep(pres/f'replay_inputs_s{sd}.npz')
    for p in [mid/'models_lock.json',mid/'PLAN.md',pres/'models_lock.json',pres/'PLAN.md',MIX/'classes.json',
        W/'exposure_sources.csv',VINTAGE/'archive_members.json',VINTAGE/'zenodo_record.json',SOURCE,
        OLD/'evaluation/secondary_index/index_manifest.json',K/'PROTOCOL.md',K/'access_receipt.json',
        K/'member_header.bin',K/'header_http.txt']:keep(p)
    tasks= ['raw_teacher','marginal_teacher','residual_teacher','raw_student','marginal_student','residual_student','head_ce','block_ce','block_kd','midpoint','replay']
    target=K/'weights_lock.json'
    if target.exists():assert load(target)['files']==f
    else:dump(target,dict(frozen_utc=datetime.now(timezone.utc).isoformat(),new_task_user_authorization='토요일 하루 추가 다운로드 허용',
        files=f,models=tasks,seeds=[301,302],source_raw_freeze=base['utc'],w44_output_freeze=output['fit_frozen_utc'],ABC_freeze=ml['finished'],
        preservation_freeze=pl['utc'],used_new_target_labels=0,used_new_target_scores=0))
    print('Saturday frozen',len(f),sha(target))
if __name__=='__main__':main()

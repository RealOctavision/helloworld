"""Join post-hoc numerical motifs to every existing seed's frozen predictions."""
from pathlib import Path
import sys,json,csv
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];DIAG=ROOT/'experiments/2026-11-01_flow_diagnosis'
sys.path.insert(0,str(DIAG));from ppi_motif_checks import motifs,DEFS
def main():
    p=json.loads((HERE/'protocol.json').read_text());cache=np.load(DIAG/'cache_rows.npy',mmap_mode='r');raw=np.load(ROOT/'experiments/2026-10-28_data_audit/ppi.npy',mmap_mode='r');rows=[]
    for co,c in p['cohorts'].items():
        for month in ['202501','202504','202505']:
            d=np.load(DIAG/'evaluation_joins'/f'{co}_{month}.npz');x=raw[cache[d['feature_row']]];masks,_,_=motifs(x);y=d['y'];pred=d['predictions'];correct=pred==y[None,None,:]
            for rule,m in masks.items():
                for label,service in enumerate(c['classes']):
                    for present in [True,False]:
                        ix=(y==label)&(m if present else ~m);n=int(ix.sum())
                        if not n:continue
                        for si,seed in enumerate(p['seeds']):
                            rows.append(dict(cohort=co,month=month,service=service,rule=rule,present=present,seed=seed,n=n,
                              M2_recall=float(correct[2,si,ix].mean()),M3_recall=float(correct[3,si,ix].mean()),M5_recall=float(correct[5,si,ix].mean()),
                              teacher_correct_M3_wrong=float((correct[2,si,ix]&~correct[3,si,ix]).mean()),teacher_correct_M5_wrong=float((correct[2,si,ix]&~correct[5,si,ix]).mean())))
    with (HERE/'motif_existing_models.csv').open('w',newline='',encoding='utf-8-sig')as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
    (HERE/'motif_definition.json').write_text(json.dumps(dict(rules=DEFS,method='Fixed post-hoc numerical motifs; present/absent conditional performance is association, not proof of causal feature use.'),ensure_ascii=False,indent=2))
    out=[]
    for co,rule,service in [('non_google13','spotify_unity_prefix','spotify'),('non_google13','meta_prefix','facebook-graph'),('google_only20','google_common4','google-www'),('non_google13','forward_sum1320_late3','tiktok'),('non_google13','periodic5sec_short','apple-privaterelay')]:
        for month in ['202501','202504']:
            rr=[r for r in rows if(r['cohort'],r['rule'],r['service'],r['month'],r['present'])==(co,rule,service,month,True)]
            if rr:out.append(dict(service=service,month=month,rule=rule,n=rr[0]['n'],**{k:float(np.mean([r[k]for r in rr]))for k in ['M2_recall','M3_recall','M5_recall','teacher_correct_M3_wrong']}))
    (HERE/'motif_highlights.json').write_text(json.dumps(out,ensure_ascii=False,indent=2));print(json.dumps(out,ensure_ascii=False))
if __name__=='__main__':main()

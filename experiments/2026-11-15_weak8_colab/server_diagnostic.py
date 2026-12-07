"""Read-only endpoint-sharing association on the ALREADY EXAMINED reference.
Anonymous endpoint identifiers stay in memory and are never classifier inputs.
"""
from pathlib import Path
import numpy as np,tables,json,time
H=Path(__file__).resolve().parent;P=H.parent/'2026-11-15_target90_colab';ROOT=H.parents[1]
def main():
    start=time.monotonic();d=P/'confirmation';ids=np.load(d/'id.npy');y=np.load(d/'y.npy');pred=np.load(P/'final_test/confirmation/whole_flow_with_ipt/predictions.npy');classes=json.loads((H/'assets/classes_manifest.json').read_text())['classes'];weak=[49,20,9,30,13,45,10,8]
    order=np.argsort(ids);sorted_ids=ids[order];hosts=np.empty(len(ids),dtype='S10');seen=np.zeros(len(ids),bool)
    with tables.open_file(ROOT/'side_experiments/2026-11-06_overnight53/data/source/CESNET-QUICEXT-25-M.h5') as f:
        for j,node in enumerate(sorted(f.root.flows._f_iter_nodes(),key=lambda v:v.name)):
            for lo in range(0,node.nrows,262144):
                r=node.read(lo,min(lo+262144,node.nrows));rid=r['ID'];pos=np.searchsorted(sorted_ids,rid);ok=(pos<len(ids))&(sorted_ids[np.minimum(pos,len(ids)-1)]==rid)
                ix=order[pos[ok]];assert not seen[ix].any();assert np.array_equal(y[ix],r['APP'][ok]);hosts[ix]=r['DST_IP'][ok];seen[ix]=True
            if j%60==0:print('HOST_ALIGN',j,int(seen.sum()),round(time.monotonic()-start,1),flush=True)
    assert seen.all();names,g=np.unique(hosts,return_inverse=True);known=(hosts!=b'')&(hosts!=b'0');n=len(names)
    counts=np.bincount(g.astype('i8')*53+y,minlength=n*53).reshape(n,53);diversity=(counts>0).sum(1);out={}
    for c in weak:
        mask=(y==c)&known;wrong=mask&(pred!=c);correct=mask&(pred==c)
        coexists=counts[g,pred]>0
        row=dict(rows=int(mask.sum()),unique_destination_identifiers=int(len(np.unique(g[mask]))),multi_label_destination_pct=float(100*(diversity[g[mask]]>1).mean()),wrong_multi_label_destination_pct=float(100*(diversity[g[wrong]]>1).mean()),correct_multi_label_destination_pct=float(100*(diversity[g[correct]]>1).mean()),wrong_predicted_label_also_seen_at_destination_pct=float(100*coexists[wrong].mean()),confusers=[])
        for other in np.argsort(-np.bincount(pred[wrong],minlength=53))[:5]:
            m=wrong&(pred==other)
            if m.any():row['confusers'].append(dict(service=classes[other],errors=int(m.sum()),other_label_also_seen_at_same_destination_pct=float(100*coexists[m].mean())))
        out[classes[c]]=row
    result=dict(cohort='previously examined original M reference',rows=len(ids),features_used_for_training=False,identifiers_exported=False,definition='same anonymous DST_IP observed with multiple APP labels within the reference; no individual address is saved',limitation='Association only. Shared hosting does not prove the cause of prediction errors; the destination can serve different apps at different times.',services=out,elapsed=time.monotonic()-start)
    (H/'server_diagnostic.json').write_text(json.dumps(result,indent=2)+'\n');print('HOST_DIAGNOSTIC_COMPLETE',json.dumps(out),flush=True)
if __name__=='__main__':main()

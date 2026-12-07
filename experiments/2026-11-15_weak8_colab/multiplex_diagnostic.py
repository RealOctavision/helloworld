"""Read-only association, old reference only; mux is NEVER a model input."""
from pathlib import Path
import numpy as np,tables,json,time
H=Path(__file__).resolve().parent;P=H.parent/'2026-11-15_target90_colab';ROOT=H.parents[1]
def main():
 t=time.monotonic();ids=np.load(P/'confirmation/id.npy');y=np.load(P/'confirmation/y.npy');pred=np.load(P/'final_test/confirmation/whole_flow_with_ipt/predictions.npy');classes=json.loads((H/'assets/classes_manifest.json').read_text())['classes'];order=np.argsort(ids);ordered=ids[order];seen=np.zeros(len(ids),bool);mux=np.zeros(len(ids),'u1')
 with tables.open_file(ROOT/'side_experiments/2026-11-06_overnight53/data/source/CESNET-QUICEXT-25-M.h5') as f:
  for j,node in enumerate(sorted(f.root.flows._f_iter_nodes(),key=lambda n:n.name)):
   for lo in range(0,node.nrows,262144):
    r=node.read(lo,min(lo+262144,node.nrows));pos=np.searchsorted(ordered,r['ID']);ok=(pos<len(ids))&(ordered[np.minimum(pos,len(ids)-1)]==r['ID']);ix=order[pos[ok]]
    assert not seen[ix].any() and np.array_equal(y[ix],r['APP'][ok]);mux[ix]=r['QUIC_MULTIPLEXED'][ok];seen[ix]=True
   if j%90==0:print('MUX_SCAN',j,int(seen.sum()),round(time.monotonic()-t,1),flush=True)
 assert seen.all();out={}
 for c in [49,20,9,30,13,45,10,8]:
  rows=y==c;wrong=rows&(pred!=c);right=rows&(pred==c)
  out[classes[c]]=dict(rows=int(rows.sum()),wrong_rows=int(wrong.sum()),wrong_mux_positive=int(np.sum(wrong&(mux>0))),wrong_mux_positive_pct=float(100*np.mean(mux[wrong]>0)),correct_rows=int(right.sum()),correct_mux_positive=int(np.sum(right&(mux>0))),correct_mux_positive_pct=float(100*np.mean(mux[right]>0)))
 result=dict(cohort='already examined original M reference',rows=len(ids),all_mux_positive=int(np.sum(mux>0)),all_mux_positive_pct=float(100*np.mean(mux>0)),services=out,used_for_prediction=False,warning='Extractor-defined counter; current code consults SNI and CID relationships. Not evidence of HTTP/3 stream coalescing or a causal explanation.',elapsed=time.monotonic()-t)
 (H/'multiplex_diagnostic.json').write_text(json.dumps(result,indent=2)+'\n');print('MUX_DIAGNOSTIC_COMPLETE',json.dumps(result),flush=True)
if __name__=='__main__':main()

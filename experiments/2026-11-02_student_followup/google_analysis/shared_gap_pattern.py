"""Post-hoc follow-up of explicitly inspected real failure sequences.

Five consecutive valid IPT gaps, first >=40ms, four ratios in[1.8,2.2].
This numerical pattern is not a packet-type/retransmission decoder.
"""
from analyze_google import *

def main():
    names=json.loads((OLD/'manifest.json').read_text())['cohorts']['google_only20']['classes'];out=[];examples=[]
    for mo in MONTHS:
        z=dict(np.load(IMP/'evaluation_inputs'/f'google_only20_{mo}.npz'));j=dict(np.load(OLD/'evaluation_joins'/f'google_only20_{mo}.npz'))
        x,y=z['X'],z['y'];ipt=x[:,0];valid=x[:,1]!=0;n=len(y);pred=j['predictions'];cor=pred==y[None,None,:]
        windows=[]
        for start in range(1,26):
            a=ipt[:,start:start+5];v=valid[:,start:start+5];rat=a[:,1:]/np.maximum(a[:,:-1],1)
            windows.append(v.all(1)&(a[:,0]>=40)&((rat>=1.8)&(rat<=2.2)).all(1))
        windows=np.stack(windows,1);mask=windows.any(1);position=windows.argmax(1)+1
        for lab,s in enumerate(names):
            ii=np.flatnonzero(y==lab);hit=ii[mask[ii]];miss=ii[~mask[ii]]
            for present,ix in [(True,hit),(False,miss)]:
                if not len(ix):continue
                out.append(dict(service=s,month=mo,present=present,n=len(ix),service_n=len(ii),fraction=len(ix)/len(ii),
                    M2_recall=ratio(cor[2][:,ix]),M3_recall=ratio(cor[3][:,ix]),both_wrong=ratio(~cor[2][:,ix]&~cor[3][:,ix])))
            if len(hit):
                ix=hit[~cor[2,0,hit]&~cor[3,0,hit]]
                if not len(ix):ix=hit
                k=int(ix[np.argmin(z['id'][ix])]);p=int(position[k]);ln=int(valid[k].sum())
                examples.append(dict(service=s,month=mo,source_id=int(z['id'][k]),start_packet=p+1,gaps_ms=ipt[k,p:p+5].tolist(),
                    signed_sizes=(x[k,1,:ln]*x[k,2,:ln]).tolist(),ipt_ms=ipt[k,:ln].tolist(),M2=names[int(pred[2,0,k])],M3=names[int(pred[3,0,k])],
                    selection='lowest sourceID among seed201 teacher-and-student errors; if none lowest sourceID among motif matches'))
    save('shared_gap_pattern.csv',out);dump('shared_gap_examples.json',examples)
    dump('shared_gap_definition.json',dict(rule='Five consecutive valid stored IPT values, first>=40ms, each next/previous ratio in[1.8,2.2]. Starts after first packet; first occurrence per flow.',
       origin='Observed while reading selected April errors: sourceIDs165723004,169754559,166522369,168774007.',
       interpretation='Numerically increasing gaps shared across service labels. Exponential retransmission/backoff is a plausible transport-level explanation but unverified without packet headers/payload or packet-type metadata.',
       warning='Post-hoc exploratory condition and conditional error association; neither service-specific rule nor causal error proof. Canonical IPT clips at65000ms.',new_fits=0))
    print(json.dumps([r for r in out if r['present'] and r['month']=='202504'],ensure_ascii=False,indent=2))

if __name__=='__main__':main()

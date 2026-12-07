"""Choose a 500-flow review set using only bytes, predictions and the top-250 labels."""
import numpy as np


def limited_swaps(byte, pred, top_order, tie_order, pilot_labels, classes, tolerance_pp=.25):
    base=top_order[:500]
    pilot=base[:250]
    wrong=pilot_labels!=pred[pilot]
    overall=(wrong.sum()+.5)/(len(pilot)+1)
    by_class=np.bincount(pred[pilot],minlength=classes)
    rates=(np.bincount(pred[pilot],weights=wrong,minlength=classes)+4*overall)/(by_class+4)
    priority=byte*rates[pred]
    others=tie_order[~np.isin(tie_order,pilot)]
    proposal=others[np.argsort(-priority[others],kind="stable")[:250]]
    incoming=proposal[~np.isin(proposal,base)]
    outgoing=tie_order[np.isin(tie_order,base[250:])&~np.isin(tie_order,proposal)]
    outgoing=outgoing[np.argsort(priority[outgoing],kind="stable")]
    assert len(incoming)==len(outgoing)
    in_bytes=out_bytes=0.
    group_diff=np.zeros(classes)
    total=byte.sum()
    bounds={"service_bound":[0.], "simple_bound":[0.]}
    for add,drop in zip(incoming,outgoing):
        in_bytes+=byte[add]
        out_bytes+=byte[drop]
        group_diff[pred[add]]+=byte[add]
        group_diff[pred[drop]]-=byte[drop]
        combined=in_bytes+out_bytes
        bounds["service_bound"].append(50*(combined+np.abs(group_diff).sum())/total)
        bounds["simple_bound"].append(100*combined/total)
    result={}
    for name,curve in bounds.items():
        assert np.all(np.diff(curve)>=-1e-12)
        n=int(np.searchsorted(curve,tolerance_pp,side="right")-1)
        choice=np.r_[base[~np.isin(base,outgoing[:n])],incoming[:n]]
        assert len(choice)==500 and np.isin(pilot,choice).all()
        result[name]=(choice,n,curve[n])
    assert result["service_bound"][1]>=result["simple_bound"][1]
    return result

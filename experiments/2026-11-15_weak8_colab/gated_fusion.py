"""Calibration-only weak-class mixture weights; all53 still compete at inference.

No ground-truth class or routing is consulted when making predictions.
"""
import numpy as np
from fit_bias import scalar_f1
WEAK=[49,20,9,30,13,45,10,8]
def fit_weights(cnn,tree,y,bias,initial):
    weights=np.full(53,initial,dtype='f4');difference=tree-cnn
    scores=(1-initial)*cnn+initial*tree+bias
    trace=[]
    for sweep in range(2):
        for c in WEAK:
            saved=scores[:,c].copy();scores[:,c]=-np.inf;other=scores.argmax(1);threshold=scores[np.arange(len(y)),other];scores[:,c]=saved
            column_bias=bias[:,c] if np.ndim(bias)==2 else bias[c]
            candidates=[]
            for w in sorted(set([0.,.25,.5,.75,1.,float(weights[c])])):
                column=cnn[:,c]+w*difference[:,c]+column_bias
                pred=np.where(column>threshold,c,other)
                candidates.append((scalar_f1(y,pred),w))
            score,w=max(candidates,key=lambda r:(r[0],-abs(r[1]-initial)))
            weights[c]=w;scores[:,c]=cnn[:,c]+w*difference[:,c]+column_bias
        trace.append(dict(sweep=sweep,calibration_macro_f1=scalar_f1(y,scores.argmax(1)),weights=weights.tolist()))
    return weights,trace

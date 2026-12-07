"""Independent computation check of frozen CSV cells from saved decisions, no new rule or scoring choice."""
from vintage_utils import *
from collections import Counter
from sklearn.metrics import f1_score,accuracy_score
from datetime import datetime,timezone
import csv
def main():
    rec=load(C/'score_receipt.json');fit=load(C/'fit_receipt.json')
    for k,v in {**rec['inputs'],**rec['outputs']}.items(): assert sha(C/k)==v,k
    for k,v in fit['files'].items(): assert sha(C/k)==v,k
    for split in ['purchase','test']:
        p=load(C/(split+'_selection.json'));l=load(C/(split+'_label_receipt.json'));i=load(C/(split+'_inference.json'))
        assert p['x_id_rank_row_sha']==sha(C/(split+'_rows.npz')) and l['selection']==i['selection']==sha(C/(split+'_selection.json'))
        assert not i['test_label_file_present']
    selected=load(C/'test_selection.json');test=load(C/'test_label_receipt.json');opened=load(C/'score_open.json')
    assert (load(C/'lock.json')['utc']<load(C/'purchase_label_receipt.json')['utc']<
        fit['fit_frozen_utc']<selected['utc']<test['utc']<=opened['opened_utc']<=rec['completed_utc'])
    assert sha(C/'fit_receipt.json')==test['fit_receipt_before_disclosure']
    mix=names('mixed20')
    with np.load(C/'purchases.npz') as a:
        paid=a['y'];ap=a['app'];ids=a['id']
    with np.load(C/'test_panel.npz') as a:
        out=a['y'];actual=a['app'];i2=a['id'];ins=out>=0
    assert np.array_equal(np.array([mix.index(t) if t in mix else -1 for t in ap]),paid)
    assert np.array_equal(np.array([mix.index(t) if t in mix else -1 for t in actual]),out)
    assert not np.isin(ids,i2).any()
    buys=[]
    for b in [256,1024]:
        observed=Counter(ap[:b]);pos=paid[:b]>=0
        for t,count in sorted(observed.items()):
            buys.append(dict(budget=b,service=t,scope=t in mix,count=count))
        assert int(pos.sum())==sum(fit['fits'][f'champion_301_{b}']['counts'])
    table(C/'purchased_services_all.csv',buys)
    with np.load(C/'heldout_predictions.npz') as h, (C/'summary.csv').open() as f:
        y=h['y'].astype('i8');np.testing.assert_array_equal(y,out[ins]);np.testing.assert_array_equal(h['id'],i2[ins])
        support=np.bincount(y,minlength=20);observed=np.flatnonzero(support);weights=1./support[y]
        maxdiff=0.;checked=0
        for row in csv.DictReader(f):
            name='_'.join(row[k] for k in ['role','seed','rule','budget'])
            pred=h['pred_'+name];cm=h['cm_'+name]
            np.testing.assert_array_equal(cm,np.bincount(y*20+pred,minlength=400).reshape(20,20))
            for met,val in {'accuracy':accuracy_score(y,pred),'balanced_accuracy':accuracy_score(y,pred,sample_weight=weights),
                'macro_f1':f1_score(y,pred,labels=observed,average='macro',zero_division=0),
                'balanced_macro_f1':f1_score(y,pred,labels=observed,sample_weight=weights,average='macro',zero_division=0)}.items():
                err=abs(float(row[met])-val);assert err<1e-10
                maxdiff=max(maxdiff,err);checked+=1
    official={x['Tag'] for x in csv.DictReader((VINTAGE/'servicemap.csv').open())}
    extnames=sorted(set(ap)|set(actual))
    verified={'utc':datetime.now(timezone.utc).isoformat(),'paid_and_target_labels_exact_string_crosswalk':True,
        'frozen_fit_before_test_preparation':True,'fully_disjoint_same_release_ids':True,'frozen_fit_before_all_test_labels':True,
        'all_seed_rule_metric_cells':checked,'metric_absolute_max_error':float(maxdiff),
        'nobroadcaster_20_outputs':True,'distinct_target_APP_tags':len(set(actual)),'acq_referenced_tags_without_domain_mapping':sorted(set(extnames)-official),
        'target_outscope_most_common':dict(Counter(actual[~ins].tolist()).most_common(6)),
        'raw_input_range_body_bytes':sum(load(C/(w+'_source.json'))['http_body_bytes'] for w in ['W44','W45'])+1024+200}
    dump(C/'verification.json',verified);print(json.dumps(verified,indent=2))
if __name__=='__main__':main()

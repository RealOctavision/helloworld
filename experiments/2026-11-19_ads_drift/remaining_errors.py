"""Measure which of the remaining errors the shortlisted model can still recover."""
from shared import *
from sequence import source
def run(part,model):
    if part=='blind':assert (P/'final_lock.json').exists()
    root=P/'cache'/part;b=read(root,'score');y=read(root,'y').astype('i4');p=read(root,model+'_pred')
    wrong=y!=p;cm=np.bincount(y*53+p,minlength=2809).reshape(53,53);cm[np.arange(53),np.arange(53)]=0
    q=cm.ravel();order=np.argsort(-q);top=[dict(truth=LABELS[k//53],predicted=LABELS[k%53],errors=int(q[k])) for k in order[:20]]
    before=b.argmax(1);rr=np.arange(len(y));good=before==y;made=p==y
    label=GROUP.tolist();pair=lambda v:((y==label[0])&(v==label[1]))|((y==label[2])&(v==label[0]))|((y==label[1])&(v==label[0]))
    old=pair(before);new=pair(p)
    inside={k:0 for k in [1,2,3,4,6,8]};short_by_target=np.zeros((53,2),'i8');all_correctable=0
    for lo in range(0,len(b),8192):
        sl=slice(lo,lo+8192);rank=np.argsort(-b[sl],axis=1,kind='stable')[:,:8];inall=rank==y[sl,None]
        for k in inside:inside[k]+=int((inall[:,:k].any(1)&wrong[sl]).sum())
        inc=inall[:,:4].any(1);all_correctable+=int(inc.sum())
        for col,v in enumerate([inc&wrong[sl],~inc&wrong[sl]]):short_by_target[:,col]+=np.bincount(y[sl][v],minlength=53)
    dump(P/'scores'/part/(model+'_remaining.json'),dict(rows=len(y),wrong=int(wrong.sum()),current_three=int(new.sum()),remaining_six=int(cm[np.ix_(GROUP,GROUP)].sum()),
        old_three_corrected=int((old&made).sum()),old_three_to_different_wrong=int((old&~made&~new).sum()),new_three_from_previously_correct=int((new&good).sum()),
        new_three_from_different_wrong=int((new&~good&~old).sum()),old_and_still_three=int((old&new).sum()),original_cap_four=float(all_correctable/len(y)),
        remaining_with_truth_in_original_topk=inside,per_class_remaining_truth_in_or_out_top4=short_by_target,top_remaining_pairs=top))
if __name__=='__main__':
    lock=json.loads((P/'final_lock.json').read_text())
    run(sys.argv[1],lock['canonical'] if len(sys.argv)<3 else sys.argv[2])

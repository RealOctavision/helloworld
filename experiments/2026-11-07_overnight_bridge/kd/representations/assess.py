"""Evaluate every fixed input contrast plus the single development-selected method."""
import sys
import time
from pathlib import Path
from repr_model import (AREA, LOSSES, OUT, SEEDS, VIEWS, Deployment, Extractor, ResidualHead,
                        checkpoint, load_representation, np, predict, rc, torch)
from setup_kd import HIST, ROOT, atomic_npz, setup, timestamp
from fit import key
# confirm imports the school's historical metadata reader, which also has the name readout.
from fixed_assessment import POPS, cohort_data, fmetrics, save_csv, summarize

RESULT=AREA/"results"
ORDINARY_TEACHER=2547814


def reference_heads(source,ids,lock):
    models={}
    for name in ids:
        if name=="B":
            continue
        spec=lock["methods"][name]
        view,loss,step,alpha=[spec[k] for k in ("view","loss","step","alpha")]
        path=checkpoint(source,view,loss,step)
        assert rc.sha(path)==lock["sources"][str(source)]["checkpoints"][f"{view}_{loss}_{step}"]
        head=ResidualHead(view)
        head.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
        models[name]=(head.eval(),alpha)
    return models


@torch.inference_mode()
def predictions(source,methods,x,lock):
    norms=AREA/f"checkpoints/norm_s{source}.pt"
    assert rc.sha(norms)==lock["sources"][str(source)]["normalizer_sha256"]
    stats=torch.load(norms,map_location="cpu",weights_only=True)
    heads=reference_heads(source,methods,lock)
    feats=Extractor(source,"RM").eval()
    result={name:np.empty(len(x),dtype="u1") for name in ("B",*heads)}
    for i in range(0,len(x),256):
        xx=torch.as_tensor(x[i:i+256],dtype=torch.float32)
        f=feats(xx)
        b=f[:,:20]
        standard=(f-stats["mean"])/stats["std"]
        result["B"][i:i+len(xx)]=b.contiguous().softmax(1).argmax(1).numpy()
        for name,(head,alpha) in heads.items():
            result[name][i:i+len(xx)]=(b+alpha*head(standard)).softmax(1).argmax(1).numpy()
    for name in methods:
        xx=x[:256]
        live=predict(load_representation(source,name),xx)
        np.testing.assert_array_equal(live,result[name][:len(xx)])
    return result


def contrasts(selected):
    tests={"selected-B":((selected,1),("B",-1)),"teacher-selected":(("teacher",1),(selected,-1)),
           "teacher-B":(("teacher",1),("B",-1))}
    for loss in LOSSES:
        label={v:key(v,loss,1500,.5) for v in VIEWS}
        for a,b in (("R","L"),("M","L"),("RM","R"),("RM","M")):
            tests[f"{loss}_{a}-{b}"]=((label[a],1),(label[b],-1))
        tests[f"{loss}_interaction"]=((label["RM"],1),(label["R"],-1),(label["M"],-1),(label["L"],1))
    for v in VIEWS:
        tests[f"{v}_KD-CE"]=((key(v,"KD",1500,.5),1),(key(v,"CE",1500,.5),-1))
    return tests


def evaluate():
    lock=rc.read(AREA/"lock.json")
    receipt=rc.read(OUT/"results/receipt.json")
    assert receipt["representation_lock_sha256"]==rc.sha(AREA/"lock.json")
    assert rc.sha(AREA/"PROTOCOL.md")==lock["protocol_sha256"]
    names=list(dict.fromkeys([*lock["fixed_contrasts"],lock["selected"]]))
    tests=contrasts(lock["selected"])
    classes=rc.read(HIST/"protocol.json")["cohorts"]["mixed20"]["classes"]
    RESULT.mkdir(exist_ok=True)
    scores=[];services=[];effects=[];confidence=[];pred_hashes={};all_cms={}
    for pop in POPS:
        x,y,ids,days,prior=cohort_data(pop)
        matrices={}
        for source in SEEDS:
            refp=OUT/f"results/{pop}_s{source}.npz"
            assert rc.sha(refp)==receipt["predictions_sha256"][refp.name]
            with np.load(refp) as ref:
                np.testing.assert_array_equal(ref["id"],ids)
                np.testing.assert_array_equal(ref["y"],y)
                teacher,expected_b=ref["teacher"],ref["KD"]
            save=RESULT/f"{pop}_s{source}.npz"
            pred=predictions(source,names,x,lock)
            pred["teacher"]=teacher
            np.testing.assert_array_equal(pred["B"],expected_b)
            atomic_npz(save,**pred)
            pred_hashes[save.name]=rc.sha(save)
            all_scores={}
            for name,p in pred.items():
                s,cm,cmd,weights=summarize(y,p,prior,days)
                all_cms[f"{pop}_s{source}_{name}"]=cm
                matrices.setdefault(name,[]).append(cmd)
                all_scores[name]=s
                nat=fmetrics(cm*weights[:,None]); cnt=cm.sum(1)
                uf=fmetrics(cm/np.maximum(cnt,1)[:,None])
                for i,svc in enumerate(classes):
                    services.append(dict(population=pop,source=source,arm=name,service=svc,support=int(cnt[i]),
                        false_alarms_sample=int(cm[:,i].sum()-cm[i,i]),natural_f1=100*nat["f1"][i],
                        uniform_f1=100*uf["f1"][i],precision=100*nat["precision"][i],recall=100*nat["recall"][i]))
            for name,s in all_scores.items():
                params=443528 if name=="B" else (ORDINARY_TEACHER if name=="teacher" else 461236)
                gap=all_scores["teacher"]["natural"]-s["natural"]
                scores.append(dict(population=pop,source=source,arm=name,rows=len(y),nn_parameters=params,**s,
                             teacher_gap_pp=gap,passes_kpi=(ORDINARY_TEACHER/params>=5 and gap<=2) if name!="teacher" else ""))
            for name,terms in tests.items():
                e=dict(population=pop,source=source,comparison=name,
                       **{m+"_pp":sum(all_scores[k][m]*w for k,w in terms) for m in ("natural","uniform","accuracy")})
                if len(terms)==2:
                    a,b=(pred[t[0]] for t in terms)
                    e.update(disagree=int((a!=b).sum()),a_correct_b_wrong=int(((a==y)&(b!=y)).sum()),
                             b_correct_a_wrong=int(((b==y)&(a!=y)).sum()))
                else:
                    e.update(disagree="",a_correct_b_wrong="",b_correct_a_wrong="")
                effects.append(e)
            print(pop,source,"B",round(all_scores["B"]["natural"],3),"selected",lock["selected"],
                  round(all_scores[lock["selected"]]["natural"],3),"teacher",round(all_scores["teacher"]["natural"],3),flush=True)
        nd=cmd.shape[0]
        draws=np.random.default_rng(20261107).multinomial(nd,np.ones(nd)/nd,2000)
        sampled={}
        for name,day_cms in matrices.items():
            cm=np.stack(day_cms)
            g=[]
            for block in np.array_split(draws,8):
                b=np.einsum("br,srij->bsij",block,cm,optimize=True)*weights[None,None,:,None]
                g.append(100*fmetrics(b)["f1"].mean(axis=(1,2)))
            sampled[name]=np.concatenate(g)
        for name,terms in tests.items():
            dif=sum(sampled[k]*w for k,w in terms)
            point=np.mean([row["natural_pp"] for row in effects if row["population"]==pop and row["comparison"]==name])
            lo,hi=np.percentile(dif,[2.5,97.5])
            confidence.append(dict(population=pop,comparison=name,natural_effect_pp=point,day_low=lo,day_high=hi,days=nd))
    for name,data in (("scores",scores),("services",services),("effects",effects),("day_sensitivity",confidence)):
        save_csv(RESULT/f"{name}.csv",data)
    atomic_npz(RESULT/"confusions.npz",services=np.asarray(classes),**all_cms)
    rc.dump(RESULT/"receipt.json",dict(completed=timestamp(),lock_sha256=rc.sha(AREA/"lock.json"),
            base_receipt_sha256=rc.sha(OUT/"results/receipt.json"),predictions_sha256=pred_hashes,
            row_order="Identical to the hashed base hard prediction bank for the corresponding site and source.",
            code_sha256=rc.sha(Path(__file__)),tables_sha256={p.name:rc.sha(p) for p in sorted(RESULT.glob("*.csv"))}))


if __name__=="__main__":
    setup()
    evaluate()

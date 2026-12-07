"""Package and compare the fixed Google specialists, including predicted routing."""
import csv,json,shutil,subprocess,sys,time
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;G=HERE/'google_specialist';OUT=HERE/'controls_google'
sys.path.insert(0,str(G))
from core import setup,sha,infer
from evaluate import load_model,corrected_predictions

def read(p):return json.loads(Path(p).read_text())
def save(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def csvout(p,rows):
    with Path(p).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def cm(y,p,n):return np.bincount(y.astype('i8')*n+p,minlength=n*n).reshape(n,n)
def stats(c):
    tp=np.diag(c);support=c.sum(1);pred=c.sum(0);div=lambda a,b:np.divide(a,b,out=np.zeros_like(a,dtype='f8'),where=b>0)
    return dict(macro_f1=float(div(2*tp,support+pred).mean()),accuracy=float(tp.sum()/c.sum()),
        precision=div(tp,pred).tolist(),recall=div(tp,support).tolist(),f1=div(2*tp,support+pred).tolist(),support=support.tolist(),confusion=c.tolist(),rows=int(c.sum()))
def export(p,y,pred,months,classes):
    p.mkdir(exist_ok=True);rr={};services=[];overall=[]
    for subset,keep in [('all',np.ones(len(y),bool)),*[(str(m),months==m) for m in np.unique(months)]]:
        r=stats(cm(y[keep],pred[keep],len(classes)));rr[subset]=r
        overall.append(dict(subset=subset,rows=r['rows'],macro_f1_pct=100*r['macro_f1'],accuracy_pct=100*r['accuracy']))
        for c,n in enumerate(classes):services.append(dict(subset=subset,service=n,support=r['support'][c],precision_pct=100*r['precision'][c],recall_pct=100*r['recall'][c],f1_pct=100*r['f1'][c]))
    save(p/'metrics.json',rr);csvout(p/'services.csv',services);csvout(p/'overall.csv',overall);return rr
def table(headers,rows):return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|',*['| '+' | '.join(map(str,r))+' |' for r in rows]])

def main():
    assert (G/'complete.json').exists();setup(2)
    frozen=read(G/'frozen_selection.json');gp=read(G/'PROTOCOL.json');classes=gp['classes'];ids=np.array(gp['original_class_ids'])
    parentclasses=read(HERE/'data/manifest.json')['classes'];x=np.load(HERE/'data/X.npy',mmap_mode='r')
    ix=np.load(HERE/'data/test_indices.npy');y=np.load(HERE/'data/y.npy',mmap_mode='r')[ix];months=np.load(HERE/'data/month.npy',mmap_mode='r')[ix]
    gi=np.load(G/'data/test_indices.npy');gy=np.load(G/'data/y.npy',mmap_mode='r')[gi]
    assert np.array_equal(gi,ix[np.isin(y,ids)])
    bundle=G/'model_bundle';bundle.mkdir(exist_ok=True);manifest=dict(classes=classes,models={},google_membership_required=True)
    for fn in ['core.py','evaluate.py']:shutil.copy2(G/fn,bundle/fn)
    shutil.copy2(HERE/'bundle_predict.py',bundle/'predict.py');shutil.copy2(HERE/'model_bundle/requirements.txt',bundle/'requirements.txt')
    for arm in gp['arms']:
        name=f'google25_mlp30k_{arm}_s815';rec=next(r for r in frozen['candidates'] if r['run']==name);dest=bundle/arm;dest.mkdir(exist_ok=True)
        shutil.copy2(G/'runs'/name/'best.pt',dest/'checkpoint.pt');shutil.copy2(rec['bias_file'],dest/'bias.json')
        for fn in ['overall.csv','services.csv']:shutil.copy2(G/'full_test'/name/fn,dest/fn)
        manifest['models'][arm]=dict(run=name,checkpoint=f'{arm}/checkpoint.pt',bias=f'{arm}/bias.json',checkpoint_sha256=sha(dest/'checkpoint.pt'),bias_sha256=sha(dest/'bias.json'))
    save(bundle/'bundle.json',manifest)
    (bundle/'README.md').write_text('# 구글 계열25종 전용 CNN\n\nGoogle24서비스와google-background를 구분한다. Google 여부를 이미 알고 있는 입력만 받아야 하며, 비구글 거절 모델이 아니다. '
        '시간 제외/포함 모델을 모두 저장했다. 53종 주모델을 대체하도록 배포한 것은 아니다.\n\n'
        '입력은N×3×30 NumPy 배열, 채널은IPT(ms),DIR(+1/-1,패딩0),UDP페이로드 크기(byte)다. 첫IPT는0, 부족한 패킷은0으로 패딩한다. '
        '범위와 전처리는 기존53종 모델과 같다.\n\n```sh\npython -m pip install -r requirements.txt\npython predict.py input.npy --track no_ipt --output predictions.csv\npython predict.py input.npy --track with_ipt --device mps --output predictions_time.csv\n```\n\n'
        '별도새학습, 서비스당최대3만개,656601행,22640update. 기존53종48000update와 클래스별 기대 표본 노출을 근사적으로 맞췄다. '
        '평가는 기존test의Google부분530540행이며 새로운 독립시험은 아니다. '
        'CNNbackbone/공개 초기화는CESNET 연구 기반이다. [모델 구현](https://github.com/CESNET/cesnet-models), '
        '[공개 데이터](https://zenodo.org/records/17249078), [특징 정의](https://cesnet.github.io/cesnet-datazoo/features/).\n')
    # Verify the exported code itself in separate processes on selection rows.
    selection=np.load(G/'data/selection_indices.npy');positions=np.random.default_rng(20261115).choice(len(selection),1024,replace=False)
    inputs=G/'export_verification_input.npy';np.save(inputs,np.asarray(x[selection[positions]]));verified=[]
    for arm in gp['arms']:
        output=G/f'export_verification_{arm}.csv'
        subprocess.run([sys.executable,str(bundle/'predict.py'),str(inputs),'--track',arm,'--device','mps','--output',str(output)],check=True)
        pred=np.array([int(r['class_id']) for r in csv.DictReader(output.open())])
        expected=np.load(G/'full_selection'/f'google25_mlp30k_{arm}_s815'/'length_results/predictions.npy')[positions]
        assert np.array_equal(pred,expected)
        verified.append(dict(arm=arm,rows=1024,predictions_match=True))
    save(G/'bundle_verification.json',dict(records=verified,fresh_process=True,source='selection only'))
    summaries=[];service_rows=[];confusions=[];route_metrics={};pair_predictions={}
    for arm in gp['arms']:
        parent=f'public_trainbn_mlp_medium30k_{arm}_s815';special=f'google25_mlp30k_{arm}_s815'
        baseline=read(G/'comparison_baselines'/parent/'test_metrics.json')
        sm=read(G/'full_test'/special/'metrics.json');sm={'all':sm['overall'],**sm['by_month']}
        newpred=np.load(G/'full_test'/special/'predictions.npy');oldpred=np.load(G/'comparison_baselines'/parent/'test_predictions.npy')
        pair_predictions[arm]=(oldpred,newpred)
        from sklearn.metrics import f1_score
        assert abs(f1_score(gy,newpred,labels=np.arange(25),average='macro',zero_division=0)-sm['all']['macro_f1'])<1e-12
        for mode,results in [('frozen53_google_recalibrated',baseline),('trained_google25',sm)]:
            for subset,r in results.items():
                summaries.append(dict(arm=arm,mode=mode,subset=subset,rows=r['rows'],macro_f1_pct=100*r['macro_f1'],accuracy_pct=100*r['accuracy'],
                    service24_macro_f1_pct=float(np.mean(np.array(r['f1'])[:-1])*100)))
                for j,n in enumerate(classes):service_rows.append(dict(arm=arm,mode=mode,subset=subset,service=n,support=r['support'][j],precision_pct=100*r['precision'][j],recall_pct=100*r['recall'][j],f1_pct=100*r['f1'][j]))
            errors=np.array(results['all']['confusion']);np.fill_diagonal(errors,0)
            for j,n in enumerate(classes):
                for k in np.argsort(-errors[j],kind='stable')[:3]:
                    if errors[j,k]:confusions.append(dict(arm=arm,mode=mode,service=n,predicted_service=classes[k],rows=int(errors[j,k])))
        # Registered routing uses predictions only, never true Google membership.
        basepred=np.load(HERE/'full_test'/parent/'predictions.npy');gate=np.isin(basepred,ids)
        # Same gate with conditional decision fitting, but no extra neural model.
        parent_z=np.load(HERE/'full_test'/parent/'logits.npy',mmap_mode='r')[gate][:,ids]
        adjusted=corrected_predictions(parent_z,read(G/'comparison_baselines'/parent/'frozen_bias.json'),x,ix[gate])
        biasroute=basepred.copy();biasroute[gate]=ids[adjusted]
        br=export(G/f'routing_bias_only_{arm}',y,biasroute,months,parentclasses)
        np.save(G/f'routing_bias_only_{arm}'/'predictions.npy',biasroute)
        model,cfg,_=load_model(G/'runs'/special,'mps');rec=next(r for r in frozen['candidates'] if r['run']==special)
        started=time.monotonic();z=infer(model,x,ix[gate],'mps');local=corrected_predictions(z,read(rec['bias_file']),x,ix[gate])
        routed=basepred.copy();routed[gate]=ids[local]
        folder=G/f'routing_{arm}';rr=export(folder,y,routed,months,parentclasses);np.save(folder/'predictions.npy',routed)
        save(folder/'routing.json',dict(rule='Route iff the fixed53-class CNN predicts a Google-family class; no true-label gate',routed_rows=int(gate.sum()),
            extra_inference_seconds=time.monotonic()-started,registered_rule_sha256=sha(G/'ROUTING_PROTOCOL.md')))
        assert abs(f1_score(y,routed,labels=np.arange(53),average='macro',zero_division=0)-rr['all']['macro_f1'])<1e-12
        route_metrics[arm]=dict(base_macro_f1_pct=100*read(HERE/'full_test'/parent/'metrics.json')['overall']['macro_f1'],
            bias_only_routed_macro_f1_pct=100*br['all']['macro_f1'],
            routed_macro_f1_pct=100*rr['all']['macro_f1'],routed_accuracy_pct=100*rr['all']['accuracy'])
        print('GOOGLE_COMPARISON',arm,'baseline',100*baseline['all']['macro_f1'],'specialist',100*sm['all']['macro_f1'],'routed53',100*rr['all']['macro_f1'],flush=True)
    csvout(OUT/'google_specialist_summary.csv',summaries);csvout(OUT/'google_specialist_services.csv',service_rows);csvout(OUT/'google_specialist_confusions.csv',confusions)
    save(OUT/'routing_summary.json',route_metrics)
    # Paired day uncertainty, conditional on the existing Google test.
    gd=np.load(HERE/'data/day.npy',mmap_mode='r')[gi];ud,di=np.unique(gd,return_inverse=True)
    rng=np.random.default_rng(20261115);weights=rng.multinomial(len(ud),np.full(len(ud),1/len(ud)),1000).astype('f8');cis=[]
    for arm,(a,b) in pair_predictions.items():
        vals=[]
        for pred in [a,b]:
            cms=np.bincount(di*625+gy.astype('i8')*25+pred,minlength=len(ud)*625).reshape(len(ud),625)
            cc=(weights@cms.astype('f8')).reshape(1000,25,25);tp=np.diagonal(cc,axis1=-2,axis2=-1);den=cc.sum(-1)+cc.sum(-2)
            vals.append(np.divide(2*tp,den,out=np.zeros_like(tp),where=den>0).mean(1)*100)
        point=100*(stats(cm(gy,b,25))['macro_f1']-stats(cm(gy,a,25))['macro_f1'])
        cis.append(dict(arm=arm,delta_pp=point,paired_day_ci95_pp=np.quantile(vals[1]-vals[0],[.025,.975]).tolist()))
    save(OUT/'google_specialist_paired_ci.json',dict(rows=cis,days=len(ud),replicates=1000,interpretation='Within-corpus day sampling, one training seed; not an independent confirmation.'))
    plot(service_rows,classes)
    save(G/'followup_complete.json',dict(parent_freeze_sha256=sha(HERE/'frozen_selection.json'),specialist_freeze_sha256=sha(G/'frozen_selection.json'),
        bundle_verified=True,routing=route_metrics,conditional_ci=cis))
    print('FOLLOWUP_COMPARISON_COMPLETE',flush=True)

def plot(rows,classes):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cols=[('no_ipt','frozen53_google_recalibrated'),('no_ipt','trained_google25'),('with_ipt','frozen53_google_recalibrated'),('with_ipt','trained_google25')]
    lookup={(r['arm'],r['mode'],r['service']):r['f1_pct'] for r in rows if r['subset']=='all'}
    values=np.array([[lookup[(arm,mode,n)] for arm,mode in cols] for n in classes]);order=np.argsort(values[:,0])
    fig,ax=plt.subplots(figsize=(9,10));im=ax.imshow(values[order],aspect='auto',vmin=0,vmax=100,cmap='YlGnBu')
    ax.set_yticks(np.arange(len(classes)),[classes[i] for i in order]);ax.set_xticks(np.arange(4),['53-model\nNo IPT','Google-only\nNo IPT','53-model\nWith IPT','Google-only\nWith IPT'])
    for i,j in enumerate(order):
        for k in range(4):ax.text(k,i,f'{values[j,k]:.1f}',ha='center',va='center',fontsize=9,color='white' if values[j,k]>70 else 'black')
    ax.set_title('Google-only test: 24 services + Google background\nOracle membership; Google-calibrated decisions')
    fig.colorbar(im,ax=ax,fraction=.035,pad=.025,label='Service F1 (%)');fig.tight_layout();fig.savefig(OUT/'google_specialist_services.png',dpi=160);plt.close(fig)

if __name__=='__main__':main()

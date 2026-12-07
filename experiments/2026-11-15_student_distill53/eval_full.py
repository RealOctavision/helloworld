"""Full natural selection split (918,341 flows), same decision rule for teacher and students.

Rule A: train-prior shift, strength chosen on full calibration (992,158 flows).
Rule B: additive class biases fitted on full calibration only (teacher campaign's fit_bias.fit, no shrink tuning).
Test split is not read.
"""
import argparse
from common import *
from fit_bias import fit

p=argparse.ArgumentParser();p.add_argument('students',nargs='*');p.add_argument('--device',default='mps');a=p.parse_args()
setup(4);d=core.load_arrays();calix=np.load(DATA/'calibration_indices.npy');selix=np.load(DATA/'selection_indices.npy')
cy=np.array(d['y'][calix]);sy=np.array(d['y'][selix])
prior=np.array(json.loads((BASE/'medium/manifest.json').read_text())['train_support'],dtype='f8');prior/=prior.sum();uniform=np.full(C,1/C)

def score(name,cal,sel,params):
    corr=calibration(cal,cy,prior,uniform);start=np.array(corr['bias']);a_=metric(sy,(sel+start).argmax(1))
    bias,_=fit(cal,cy,start);b_=metric(sy,(sel+bias).argmax(1))
    r=dict(name=name,parameters=params,prior_rule_f1=100*a_['macro_f1'],class_bias_f1=100*b_['macro_f1'],class_bias_accuracy=100*b_['accuracy'],f1_per_class=b_['f1'])
    print(name,params,round(r['prior_rule_f1'],2),round(r['class_bias_f1'],2),round(r['class_bias_accuracy'],2),flush=True);return r

rows=[];T={}
for run in ['public_trainbn_mlp_medium30k_no_ipt_s815','graph_medium10k_no_ipt_s815','scratchcnn_medium30k_no_ipt_s815']:
    T[run]=(np.load(BASE/'full_calibration'/run/'logits.npy'),np.load(BASE/'full_selection'/run/'logits.npy'))
c,g=T['public_trainbn_mlp_medium30k_no_ipt_s815'],T['graph_medium10k_no_ipt_s815']
rows.append(score('teacher_cnn_mlp',*c,816074));rows.append(score('teacher_cnn+graph',.75*c[0]+.25*g[0],.75*c[1]+.25*g[1],1517267))
rows.append(score('scratch_cnn_full_size',*T['scratchcnn_medium30k_no_ipt_s815'],710410))
for name in a.students:
    run=OUT/'runs'/name;ck=torch.load(run/'best.pt',map_location='cpu',weights_only=True);cfg=ck['config']
    m=core.Classifier(cfg['seed'],cfg['arm'],'mlp','scratch') if cfg.get('model')=='teacher_cnn' else Student(tuple(int(v) for v in cfg['channels'].split(',')),cfg['hidden'],cfg['seed'],cfg['arm'])
    m.load_state_dict(ck['state']);m.to(a.device)
    cal=infer(m,d['X'],calix,a.device,batch=4096);sel=infer(m,d['X'],selix,a.device,batch=4096)
    np.save(run/'full_selection_logits.npy',sel.astype('f2'));rows.append(score(name,cal,sel,count(m)))
dump(OUT/'full_selection_results.json',rows)

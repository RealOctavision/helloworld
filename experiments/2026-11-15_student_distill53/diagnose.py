"""Inference-only diagnostics on the selection probe (230,207 flows). No training, no test split.

1 per-class gap teacher vs student   2 weight precision (fp16 / int8 weights)
3 CPU latency                        4 fewer observed packets (later packets blanked)
"""
import argparse,copy
from common import *
from evaluate import load_model

p=argparse.ArgumentParser();p.add_argument('--device',default='mps');a=p.parse_args();setup(2)
d=core.load_arrays();valix=np.load(DATA/'selection_probe.npy');vy=np.array(d['y'][valix]);VX=np.array(d['X'][valix],dtype='f4')
classes=json.loads((DATA/'manifest.json').read_text())['classes'];out={}

def student(name):
    ck=torch.load(OUT/'runs'/name/'best.pt',map_location='cpu',weights_only=True);c=ck['config']
    m=Student(tuple(int(v) for v in c['channels'].split(',')),c['hidden'],c['seed'],c['arm']);m.load_state_dict(ck['state']);return m.eval(),np.array(ck['correction']['bias'])
def teacher(run):
    m,_,_=load_model(BASE/run,'cpu');return m.eval(),np.array(json.loads((BASE/run/'best_metrics.json').read_text())['calibration']['bias'])
@torch.inference_mode()
def logits(m,x,device=a.device,batch=4096):
    m=m.to(device).eval();r=np.concatenate([m(torch.as_tensor(x[i:i+batch],device=device)).cpu().numpy() for i in range(0,len(x),batch)]);m.to('cpu');return r
f1=lambda z,b:100*metric(vy,(z+b).argmax(1))['macro_f1']

M={'teacher_cnn_816k':teacher('runs/public_trainbn_mlp_medium30k_no_ipt_s815'),
   'student_235k_kd':student('s235k_kd_ens_T2_large_96k_no_ipt_s815'),
   'student_136k_kd':student('s136k_kd_ens_T2_large_192k_no_ipt_s815')}

# 1 per-class gap (full selection, class-bias rule, from eval_full)
rows={r['name']:r for r in json.loads((OUT/'full_selection_results_round3.json').read_text())}
t=np.array(rows['teacher_cnn+graph']['f1_per_class'])*100;s=np.array(rows['s235k_kd_ens_T2_large_96k_no_ipt_s815']['f1_per_class'])*100
support=np.bincount(np.array(d['y'][np.load(DATA/'selection_indices.npy')]),minlength=C)
order=np.argsort(s-t);out['per_class']=[dict(service=classes[c],support=int(support[c]),teacher=round(t[c],1),student=round(s[c],1)) for c in order]
print('largest student losses');[print(' ',r) for r in out['per_class'][:8]]
print('teacher weakest');[print(' ',dict(service=classes[c],support=int(support[c]),teacher=round(t[c],1),student=round(s[c],1))) for c in np.argsort(t)[:8]]
print('classes with student gap >3pp:',int((t-s>3).sum()),' mean gap of the other classes:',round(float((t-s)[t-s<=3].mean()),2),flush=True)

# 2 weight precision
def quantized(m,mode):
    q=copy.deepcopy(m)
    for n,w in q.state_dict().items():
        if not w.is_floating_point() or w.ndim<2:continue      # conv / linear / embedding weights only
        if mode=='fp16':w.copy_(w.half().float())
        else:
            scale=w.abs().flatten(1).amax(1).clamp(min=1e-12)/127;shape=(-1,)+(1,)*(w.ndim-1)
            w.copy_((w/scale.view(shape)).round().clamp(-127,127)*scale.view(shape))
    return q
out['precision']={}
for name in ['student_235k_kd','student_136k_kd']:
    m,b=M[name];base=logits(m,VX);r=dict(fp32=round(f1(base,b),2))
    for mode in ['fp16','int8']:
        z=logits(quantized(m,mode),VX);r[mode]=round(f1(z,b),2);r[mode+'_same_decision_pct']=round(100*float(((z+b).argmax(1)==(base+b).argmax(1)).mean()),2)
    n=count(m);r['bytes']=dict(fp32=4*n,fp16=2*n,int8=n);out['precision'][name]=r;print('precision',name,r,flush=True)

# 3 CPU latency (2 threads, forward only, median of 30 after warmup)
def timing(m,batch):
    x=torch.as_tensor(VX[:batch]);m=m.to('cpu').eval();ts=[]
    with torch.inference_mode():
        for i in range(40):
            t0=time.perf_counter();m(x);ts.append(time.perf_counter()-t0)
    return float(np.median(ts[10:]))
ens,_,_=load_model(BASE/'ensembles/mlp30_graph_no_s815','cpu');out['cpu']={}
for name,m in [('teacher_cnn+graph_1517k',ens),*[(k,v[0]) for k,v in M.items()]]:
    one=timing(m,1);many=timing(m,256);out['cpu'][name]=dict(single_ms=round(1000*one,3),flows_per_second_batch256=round(256/many))
    print('cpu',name,out['cpu'][name],flush=True)

# 4 fewer packets: keep the first N observed packets, blank the rest (models not retrained for this)
valid=(VX[:,1]!=0).sum(1);out['length']={f'<= {n}':round(100*float((valid<=n).mean()),1) for n in [5,10,15,20,29]};print('observed packets in first30',out['length'])
out['truncate']={}
for name in ['teacher_cnn_816k','student_235k_kd']:
    m,b=M[name];r={}
    for n in [5,10,15,20,30]:
        x=VX.copy();x[:,:,n:]=0;r[n]=round(f1(logits(m,x),b),2)
    out['truncate'][name]=r;print('truncate',name,r,flush=True)
dump(OUT/'diagnose.json',out)

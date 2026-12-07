"""Prepare E9 source-only fresh teacher/CE/KD bundle; CPU smoke8updates only."""
from pathlib import Path
from datetime import datetime,timezone
import sys,json,hashlib,shutil,subprocess,zipfile,difflib,math
import numpy as np
import torch
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];E9=HERE/'e9';sys.path.insert(0,str(E9))
from models import make_student,make_teacher
from train_campaign import digest,dump,state_digest,array_digest,validate_protocol
PUBLIC=ROOT/'research/2026-09-22_plan_support/models/30pktTCNET_256_CESNET_QUIC22_Week46_Domains.pth'
PUBLIC_SHA='dc4b3333388239ac25b8c028c922965e2333cc151dd5fad951950099e86fabc4'
DEADLINES=dict(no_new_job_utc='2026-11-04T22:30:00+00:00',training_stop_utc='2026-11-04T22:45:00+00:00',recovery_deadline_utc='2026-11-04T23:00:00+00:00')
def read(p):return json.loads(p.read_text())
def npz(p):
 with np.load(p,allow_pickle=False)as d:return{k:d[k]for k in d.files}
def copy(source,dest):
 shutil.copyfile(source,dest);assert digest(source)==digest(dest);return digest(dest)
def main():
 if(E9/'protocol.json').exists()or(E9/'bundle.zip').exists():raise FileExistsError('Preserve existing frozen E9 bundle')
 torch.set_num_threads(2);parents={n:digest(HERE/n)for n in['models.py','train_campaign.py','train_campaign_e3.py','evaluate_e3.py']}
 assert digest(PUBLIC)==PUBLIC_SHA
 inputs=E9/'inputs';inputs.mkdir(exist_ok=True)
 copy(PUBLIC,inputs/'public_pretrained.pth')
 e4=read(HERE/'frozen_update/protocol.json');source_val=HERE/e4['populations']['march_late_validation']['source'];v=npz(source_val)
 assert digest(source_val)==e4['populations']['march_late_validation']['sha256']and len(v['y'])==55089
 selected=[];class_selection=[]
 for c,name in enumerate(e4['classes']):
  candidates=np.flatnonzero(v['y']==c);count=min(40,len(candidates));expected=25 if name=='google-hangouts' else 40;assert count==expected
  ranked=sorted(candidates,key=lambda i:(hashlib.sha256(f'E9-validation-v1|{int(v["id"][i])}'.encode()).hexdigest(),int(v['id'][i])))
  keep=ranked[:count];selected.extend(keep);class_selection.append(dict(class_index=c,service=name,available=len(candidates),selected=count,ids=[int(v['id'][i])for i in keep]))
 selected=np.sort(selected);assert len(selected)==785
 val={k:v[k][selected]for k in['X','y','id','day','month']if k in v};np.savez_compressed(inputs/'validation785.npz',**val)
 dump(inputs/'validation_selection.json',dict(rule='Within each class choose lowest SHA256 UTF8(E9-validation-v1|decimal_source_id), break hash ties ascendingID; retain original fullval row order after selection',source_path=str(source_val.relative_to(ROOT)),source_sha256=digest(source_val),full_rows=55089,selection_rows=785,source_indices=selected.tolist(),classes=class_selection,selection_arrays_sha256={k:array_digest(a)for k,a in val.items()},query_labels_or_features_ranked=False))
 records={}
 for seed in[401,402]:
  support=f'e2_march_s{seed}';spec=e4['support'][support];source=HERE/spec['source'];assert digest(source)==spec['sha256'];path=inputs/f'march_s{seed}.npz';copy(source,path);d=npz(path);assert len(d['y'])==3847
  assert np.intersect1d(d['id'],val['id']).size==0
  student=make_student(20,seed);teacher=make_teacher(20,seed,inputs/'public_pretrained.pth')
  sp=inputs/f'student_initial_s{seed}.pt';torch.save(dict(model=student.state_dict(),seed=seed,initial_state_sha256=state_digest(student)),sp)
  records[str(seed)]=dict(support=support,train_path=str(path.relative_to(E9)),train_sha256=digest(path),rows=3847,class_counts=np.bincount(d['y'],minlength=20).tolist(),training_hashes={f'training_{k}_sha256':array_digest(d[name])for k,name in[('id','id'),('ppi','X'),('y','y')]},student_initial_path=str(sp.relative_to(E9)),student_initial_sha256=digest(sp),student_state_sha256=state_digest(student),teacher_initial_state_sha256=state_digest(teacher),teacher_parameters=sum(t.numel()for t in teacher.parameters()),student_parameters=sum(t.numel()for t in student.parameters()),E4_same_support_sha256=spec['sha256'])
  assert records[str(seed)]['teacher_parameters']==695593 and records[str(seed)]['student_parameters']==32956
  # Connect raw E4 readout to exactly785validation IDs without selecting on it.
  baseline=HERE/'frozen_update/predictions'/support/'march_late_validation/1nn';bm=read(baseline/'metrics.json');bp=npz(baseline/'predictions.npz')
  assert digest(baseline/'predictions.npz')==bm['predictions_sha256']and np.array_equal(bp['id'],v['id'])and np.array_equal(bp['y'],v['y'])
  np.savez_compressed(inputs/f'E4_public1nn_validation785_s{seed}.npz',id=bp['id'][selected],y=bp['y'][selected],predicted_label=bp['predicted_label'][selected])
  records[str(seed)]['E4_reference']=dict(original_prediction_sha256=bm['predictions_sha256'],support_sha256=bm['support_source_sha256'],subset='same785validation; descriptive baseline only, never teacher checkpoint selection')
 manifest=dict(created_utc=datetime.now(timezone.utc).isoformat(),classes=e4['classes'],seeds=records,validation_sha256=digest(inputs/'validation785.npz'),validation_rows=785,public_pretrained_sha256=PUBLIC_SHA,parent_sources_sha256=parents,
  label_accounting=dict(direct_fit=3847,selection=785,direct_total=4632,exclusions='Full-period label-dependent curation, prior experiment/development and public pretraining cost not included. Not a new independently isolated total annotation-budget experiment.',pipeline_selection='Teacher8candidate choices plusKD8candidate choices; same785label set reused but not equal total model-selection freedom to CE.'),
  lineage='Strict fullpublic wrapper loading after ArcFace W removal only, before stableGeM and448 pre-refinement head replacement; seed+10000constructor,seed+20000headreset. No Q1 fitted weights.',formal_optimizer_updates=0)
 dump(inputs/'manifest.json',manifest)
 for name in['models.py','train_campaign.py']:
  text=''.join(difflib.unified_diff((HERE/name).read_text().splitlines(keepends=True),(E9/name).read_text().splitlines(keepends=True),fromfile='frozen_parent/'+name,tofile='e9/'+name));(E9/(name+'.diff')).write_text(text)
 smoke=E9/'smoke'
 if smoke.exists():raise FileExistsError('Preserve prior smoke; inspect before another attempt')
 subprocess.run([sys.executable,str(E9/'smoke.py'),'--output',str(smoke)],check=True)
 checks=read(smoke/'checks.json');assert checks['passed']and checks['total_optimizer_updates']<=10
 copy(smoke/'checks.json',E9/'smoke_checks.json')
 jobs=[];points=[100,250,500,1000,2500,5000,7500,10000]
 for variant in['teacher','ce','kd']:
  for seed in[401,402]:
   r=records[str(seed)];j=dict(id=f'e9_{variant}_s{seed}',variant=variant,seed=seed,train_path=r['train_path'],validation_path='inputs/validation785.npz',max_updates=10000,warmup_updates=500,batch_size=128,lr=.0001 if variant=='teacher'else.003,weight_decay=.0001,gamma=1.,jitter=True,selection_metric='uniform_macro_f1',evaluation_updates=points,checkpoint_updates=points,eval_every=100,checkpoint_every=100,alpha=.5,temperature=1.,label_smoothing=0.,expected_initial_state_sha256=r['teacher_initial_state_sha256']if variant=='teacher'else r['student_state_sha256'])
   if variant=='teacher':j.update(pretrained_path='inputs/public_pretrained.pth',pretrained_sha256=PUBLIC_SHA)
   else:j.update(initial_checkpoint=r['student_initial_path'])
   if variant=='kd':j.update(teacher_job=f'e9_teacher_s{seed}')
   jobs.append(j)
 expected={str(p.relative_to(E9)):digest(p)for p in list(inputs.iterdir())+[E9/n for n in['models.py','train_campaign.py','smoke.py','smoke_checks.json']]if p.is_file()}
 protocol=dict(name='E9_fresh_March_teacher_CE_KD_small_validation',created_utc=datetime.now(timezone.utc).isoformat(),classes=e4['classes'],jobs=jobs,allowed_cuda_names=['T4','L4'],deadlines=DEADLINES,expected_sha256=expected,
  selection_scope='Onlyfixed785validation; nofull55089ormonthlyreadout selection; same8candidates retained for everymodel',
  label_accounting=manifest['label_accounting'],limitations=['All6fits newly trained; oldE2CEbest is historical, not matchedcontrol.','Fixedalpha.5/T1 screen does not establish a general KD failure if teacher orKD is poor.','Partial10000update jobs are incomplete and cannot replace exact-budget controls.','Public pretraining and prior curation/development remain external information.'])
 validate_protocol(protocol);dump(E9/'protocol.json',protocol)
 pj=[]
 for j in jobs:
  if j['seed']==401:pj.append(dict(j,id=j['id']+'_preflight100',teacher_job='e9_teacher_s401_preflight100'if j['variant']=='kd'else j.get('teacher_job'),max_updates=100,warmup_updates=5,evaluation_updates=[100],checkpoint_updates=[100]))
 pre=dict(protocol,name='E9_CUDA_preflight100_only',jobs=pj);validate_protocol(pre);dump(E9/'protocol_preflight.json',pre)
 for n,h in parents.items():assert digest(HERE/n)==h
 files=[p for p in inputs.iterdir()if p.is_file()]+[E9/n for n in['models.py','train_campaign.py','smoke.py','smoke_checks.json','models.py.diff','train_campaign.py.diff','protocol.json','protocol_preflight.json']]
 with zipfile.ZipFile(E9/'bundle.zip','w',zipfile.ZIP_DEFLATED)as z:
  for path in files:z.write(path,str(path.relative_to(E9)))
  z.writestr('bundle_hashes.json',json.dumps({str(p.relative_to(E9)):digest(p)for p in files},sort_keys=True))
 with zipfile.ZipFile(E9/'bundle.zip')as z:
  assert z.testzip()is None
  for p in files:assert hashlib.sha256(z.read(str(p.relative_to(E9)))).hexdigest()==digest(p)
 result=dict(bundle_sha256=digest(E9/'bundle.zip'),bytes=(E9/'bundle.zip').stat().st_size,files=len(files),public_sha256=PUBLIC_SHA,smoke_optimizer_updates=checks['total_optimizer_updates'],formal_fits_started=0,parent_sources_unchanged=True,
  cli_preflight='python train_campaign.py --protocol protocol_preflight.json --device cuda --output preflight',cli_formal='python train_campaign.py --protocol protocol.json --device cuda --output results',pip='python -m pip install cesnet-models==0.4.1')
 dump(E9/'bundle_manifest.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':main()

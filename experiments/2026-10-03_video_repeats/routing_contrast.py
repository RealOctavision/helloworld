"""Describe a hypothetical independent-temporal rescue; no policy adoption/inference."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json
HERE=Path(__file__).resolve().parent
p=HERE/'pre_gate_diagnostic.json';d=json.loads(p.read_text());rows=[];cases=[]
for seed in ['42','43','44']:
 for role in ['main_document','media_endpoint']:
  selected=[x for x in d['captures'] if x['playback_verified'] and x['role']==role]
  extra=[x for x in selected if not x['models'][seed]['original']['accepted_at_saved_gate'] and x['models'][seed]['temporal']['accepted_at_saved_gate']]
  rows.append(dict(seed=seed,role=role,connections=len(selected),additional_accepts=len(extra),
   additional_correct=sum(x['models'][seed]['temporal']['argmax_correct'] for x in extra),
   additional_wrong=sum(not x['models'][seed]['temporal']['argmax_correct'] for x in extra)))
  for x in extra:cases.append(dict(seed=seed,experiment=x['experiment'],folder=x['folder'],role=role,session_id=x['session_id'],
   original=x['models'][seed]['original'],temporal=x['models'][seed]['temporal']))
out=dict(status='diagnostic_complete',created_utc=datetime.now(timezone.utc).isoformat(),new_inference=0,new_fits=0,policy_adopted=False,
 rule='Counterfactual comparison only: for an original-rejected input, inspect the independent temporal model at its own frozen acceptance gate.',
 rows=rows,cases=cases,limitations=['This table counts added acceptance opportunities, not a complete replacement-policy evaluation.',
 'Only verified YouTube endpoints are included; unknown false acceptance remains unmeasured here. No gate or model selected.',
 'A candidate rescuing original rejections can add mistakes: seed42 main-document subset contains two added wrong accepts.'],
 source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest(),Path(__file__).name:hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
(HERE/'routing_contrast.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
print(rows)

from pathlib import Path
import tarfile,json,hashlib
root=Path('/content/target90');out=Path('/content/target90_backup.tar.gz')
files=[p for n in ['smoke.json','campaign.log','stage1_complete.json','full_selection_complete.json',
    'fresh.log','fresh_complete.json','fresh_first_done.json','flow.log','flow_complete.json','flow_smoke.json','stats.log','blend.log','blend_complete.json','tree.log','tree_complete.json','fresh_blend.log','fresh_blend_complete.json','stats_tree.log','stats_tree_complete.json','gates.log','gates_complete.json','recovery.log','recovery_complete.json','recovery_manifest.json','cache_recovery_parity.json'] if (p:=root/n).exists()]
for folder in ['runs','full_calibration','full_selection','logit_maps','stats_runs','stats_full','stats_tree_runs','gates']:
    for p in (root/folder).rglob('*'):
        if p.is_file() and (p.suffix in ['.json','.csv','.py'] or p.name=='best.pt' or (folder=='logit_maps' and p.suffix=='.pt') or (folder=='full_selection' and p.parent.name=='length_results' and p.name=='predictions.npy')):
            # Never snapshot an unfinished checkpoint while it may be overwritten.
            if folder in ['runs','stats_runs','stats_tree_runs']:
                run=p.relative_to(root/folder).parts[0]
                if not (root/folder/run/'complete.json').exists():continue
            files.append(p)
with tarfile.open(out,'w:gz',compresslevel=2) as t:
    for p in files:t.add(p,arcname=str(p.relative_to(root)))
print(json.dumps(dict(path=str(out),bytes=out.stat().st_size,files=len(files),sha256=hashlib.file_digest(out.open('rb'),'sha256').hexdigest())))

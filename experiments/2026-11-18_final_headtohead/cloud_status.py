from pathlib import Path
import shutil
h=Path("/content")
for name in ["source","build_lightgbm","restore","treefit","tree_eval"]:
    p=h/(name+".log")
    if p.exists():print(name,p.read_text(errors="replace")[-500:])
print("disk_GiB",round(shutil.disk_usage(h).free/2**30),"parts",len((h/"source_chunks.txt").read_text().split()) if (h/"source_chunks.txt").exists() else 0)

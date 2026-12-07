"""Download bounded result pieces and check the remote archive digest."""
from pathlib import Path
import argparse,subprocess,sys,re,hashlib,zipfile
H=Path(__file__).resolve().parent;ROOT=H.parents[3]
ap=argparse.ArgumentParser();ap.add_argument('count',type=int);ap.add_argument('sha256');args=ap.parse_args()
parts=H/'evaluation_download_parts';parts.mkdir(exist_ok=False)
for i in range(args.count):
    f=parts/f'part{i:03d}'
    r=subprocess.run([str(ROOT/'.tools/colab-cli/bin/colab'),'download','-s','capstone-group-distill-20261115',f'/content/group_distill_evaluation_part_{i:03d}',str(f)],capture_output=True,text=True)
    if r.returncode:
        print(re.sub(r'https?://\S+','[remote URL redacted]',r.stdout+r.stderr),flush=True);sys.exit(r.returncode)
    print('DOWNLOADED',i,f.stat().st_size,flush=True)
out=H/'colab_evaluation_results.zip'
with out.open('wb') as f:
    for part in sorted(parts.iterdir()):f.write(part.read_bytes())
with out.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==args.sha256
assert not (H/'evaluation').exists()
with zipfile.ZipFile(out) as z:z.extractall(H)
print('DOWNLOAD_VERIFIED_AND_EXTRACTED',flush=True)

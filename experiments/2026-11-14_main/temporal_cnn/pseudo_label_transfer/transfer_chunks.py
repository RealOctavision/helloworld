"""Transfer large approved archives in bounded pieces via the installed Colab CLI."""
from pathlib import Path
import argparse,subprocess,sys,re
H=Path(__file__).resolve().parent;ROOT=H.parents[3]
ap=argparse.ArgumentParser();ap.add_argument('archive');ap.add_argument('remote_prefix');args=ap.parse_args()
source=Path(args.archive);parts=source.parent/(source.stem+'_parts');parts.mkdir(exist_ok=True)
with source.open('rb') as f:
    i=0
    while block:=f.read(16*1024*1024):
        part=parts/f'part{i:03d}';part.write_bytes(block)
        r=subprocess.run([str(ROOT/'.tools/colab-cli/bin/colab'),'upload','-s','capstone-group-distill-20261115',str(part),f'/content/{args.remote_prefix}_{i:03d}'],capture_output=True,text=True)
        if r.returncode:
            print(re.sub(r'https?://\S+','[remote URL redacted]',r.stdout+r.stderr),flush=True);sys.exit(r.returncode)
        print('UPLOADED',i,len(block),flush=True);i+=1
print('UPLOAD_COMPLETE',i,flush=True)

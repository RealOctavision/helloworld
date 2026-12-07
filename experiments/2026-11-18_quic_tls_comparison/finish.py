"""Build and verify the shareable report after all requested experiments finish."""
from pathlib import Path
import subprocess,sys,time,json,csv,re,os
from html.parser import HTMLParser
import numpy as np
H=Path(__file__).resolve().parent
def wait(path):
    while not path.exists():time.sleep(5)
for p in ("quic","tls"):
    for k in ("lgb_stable_all","lgb_stable_packet","linear_probe","author_ft_811_3072","joint_811_3072"):
        wait(H/p/k/"metrics.json")
wait(H/"ucd/results.json");wait(H/"transfer.json");wait(H/"frozen_bundle_results.json")
subprocess.run([sys.executable,str(H/"rescore.py")],check=True)
for p in ("quic","tls"):
    for f in (H/p).glob("*/metrics.json"):
        r=json.loads(f.read_text())
        if r.get("seed"):assert (f.parent/"float32.json").exists(),f
        for split in ("test","val"):
            assert np.isfinite(np.load(f.parent/f"{split}_logits.npy",mmap_mode="r")).all(),f
    subprocess.run([sys.executable,str(H/"analysis.py"),p],check=True)
subprocess.run([sys.executable,str(H/"report.py")],check=True)
class Links(HTMLParser):
    def __init__(self):super().__init__();self.links=[];self.tables=0
    def handle_starttag(self,tag,attrs):
        if tag=="a":self.links.append(dict(attrs)["href"])
        if tag=="table":self.tables+=1
r=H.parents[1]/"reports/2026-11-18_quic_tls_comparison/비교결과.html"
parser=Links();parser.feed(r.read_text())
assert all((r.parent/l).exists() for l in parser.links if not l.startswith("https://"))
assert parser.tables>=10
for p in ("quic","tls"):
    data=list(csv.DictReader((H/p/"summary.csv").open()))
    avg={r["method"]:float(r["f1"]) for r in data}
    for k in ["v2","joint","position","author_ft"]:
        m=np.mean([json.loads((H/p/f"{k}_{s}/metrics.json").read_text())["F1"] for s in (811,812,813)])
        assert abs(m-avg[k])<.0001
print("Verified",r,parser.tables,"tables",len(parser.links),"links",flush=True)

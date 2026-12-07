"""Wait for the one allowed SSH session, then run this task's next stage."""
from pathlib import Path
import time,subprocess,re
H=Path(__file__).resolve().parent;root=H.parents[1];start=time.monotonic()
while 'CATEGORICAL_COMPLETE' not in (H/'categorical.log').read_text():
    if time.monotonic()-start>3600:raise TimeoutError('Categorical stage incomplete; inspect logs')
    time.sleep(15)
# The completed remote command must release its SSH lease before another starts.
time.sleep(5)
cmd=[str(root/'.tools/colab-cli/bin/colab'),'ssh','-s','capstone-weak8-20261115','-i','/private/tmp/capstone-weak8-ssh/id_ed25519','--','python3','-u','/content/weak8/remote_followup.py']
p=subprocess.Popen(cmd,cwd=root,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
for line in p.stdout:print(re.sub(r'https://\S+','[runtime URL redacted]',line),end='',flush=True)
raise SystemExit(p.wait())

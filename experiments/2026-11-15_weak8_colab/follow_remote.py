"""Read persistent Colab logs without tying remote job lifetime to SSH."""
from pathlib import Path
import time,argparse
from colab_cli.common import state
from colab_cli.auth import AuthProvider
from colab_cli.contents import ContentsClient
H=Path(__file__).resolve().parent;state.auth_provider=AuthProvider.OAUTH2
p=argparse.ArgumentParser();p.add_argument('--log',default='resumed.log');a=p.parse_args()
assert Path(a.log).name==a.log
seen=0;start=time.monotonic()
while time.monotonic()-start<21600:
    try:
        c=ContentsClient(state.get_session('capstone-weak8-20261115'));c.download('/content/weak8/'+a.log,str(H/a.log))
        lines=(H/a.log).read_text().splitlines()
        for line in lines[seen:]:print(line,flush=True)
        seen=len(lines)
        if any('FINAL_EVALUATION_COMPLETE' in line or 'DEPTH_EXPERIMENTS_COMPLETE' in line or 'UNIFORM_EXPERIMENTS_COMPLETE' in line for line in lines):break
    except Exception as e:print('LOG_RETRY',type(e).__name__,flush=True)
    time.sleep(35)

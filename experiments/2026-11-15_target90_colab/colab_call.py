"""CLI passthrough with signed runtime URLs removed from diagnostics."""
from pathlib import Path
import subprocess,sys,re
cli=Path(__file__).resolve().parents[2]/'.tools/colab-cli/bin/colab'
p=subprocess.Popen([str(cli),*sys.argv[1:]],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
for line in p.stdout:
    print(re.sub(r'https?://\S*colab-runtime-proxy-token=\S*','[signed runtime URL redacted]',line),end='',flush=True)
    if 'RuntimeError: Connection was lost.' in line:
        # The CLI's initial chdir error occurs before its cleanup finally block;
        # Jupyter client threads otherwise keep this failed local process alive.
        # Terminating this client does not terminate the separately launched jobs.
        p.terminate()
sys.exit(p.wait())

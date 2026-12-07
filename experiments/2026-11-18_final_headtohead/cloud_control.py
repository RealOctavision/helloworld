"""Execute a local experiment control file in a fresh connection to the dedicated VM."""
from pathlib import Path
import os,re,sys
from colab_cli.common import state
from colab_cli.auth import AuthProvider
from colab_cli.runtime import ColabRuntime
state.auth_provider=AuthProvider.OAUTH2
s=state.get_session("capstone-h2h-1118")
client=ColabRuntime(s.url,s.token)
try:
    out=client.execute_code(Path(sys.argv[1]).read_text(),timeout=90)
    failed=False
    for o in out:
        failed|=o.get("output_type")=="error"
        msg=o.get("text") or o.get("evalue") or ""
        print(re.sub(r"https?://\S+","[address]",str(msg)),flush=True)
    os._exit(int(failed))
except Exception as e:
    print("Connection failed:",type(e).__name__,flush=True);os._exit(1)

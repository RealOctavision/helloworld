"""Execute one scoped Colab control file and suppress signed URLs in errors."""
from pathlib import Path
import os
import re
import sys
from colab_cli.common import state
from colab_cli.auth import AuthProvider
from colab_cli.runtime import ColabRuntime

state.auth_provider=AuthProvider.OAUTH2
session=state.get_session(sys.argv[1])
client=ColabRuntime(session.url,session.token)
try:
    output=client.execute_code(Path(sys.argv[2]).read_text(),timeout=float(sys.argv[3]) if len(sys.argv)>3 else 90)
    failed=False
    for event in output:
        failed |= event.get('output_type')=='error'
        msg=event.get('text') or event.get('evalue') or ''
        print(re.sub(r'https?://\S+','[address]',str(msg)),flush=True)
    os._exit(int(failed))
except Exception as exc:
    print('Colab connection failed',type(exc).__name__,flush=True)
    os._exit(1)

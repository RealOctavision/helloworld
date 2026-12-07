from pathlib import Path
from datetime import datetime, timezone
import json, subprocess, shutil
result = {'stage': 'N0b_namespace_feasibility', 'timestamp_utc': datetime.now(timezone.utc).isoformat(), 'probes': {}, 'security_settings_changed': False, 'packets_read': 0, 'browser_launches': 0, 'installs': 0}
for label, extra in [('current_user', {}), ('unprivileged_uid65534', {'user': 65534, 'group': 65534, 'extra_groups': []})]:
    try:
        p = subprocess.run([shutil.which('unshare'), '--user', '--map-root-user', '/usr/bin/true'], cwd='/tmp', capture_output=True, text=True, timeout=5, **extra)
        result['probes'][label] = {'returncode': p.returncode, 'stdout': p.stdout, 'stderr': p.stderr}
    except (OSError, subprocess.TimeoutExpired) as error:
        result['probes'][label] = {'error': type(error).__name__, 'message': str(error)}
path = Path('/content/quic_independent_probe_20261004/namespace_feasibility.json')
with path.open('x') as stream:
    json.dump(result, stream, indent=2)
print('N0B_JSON_BEGIN')
print(json.dumps(result, indent=2))
print('N0B_JSON_END')

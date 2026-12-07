"""N0: read-only capability inventory in an authorized Colab runtime.

No installs, captures, model loads, user-profile reads or security changes.
Only task-owned JSON output is written below /content.
"""
from pathlib import Path
from datetime import datetime, timezone
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys

TOOLS = ['node', 'chromium', 'chromium-browser', 'google-chrome', 'tcpdump', 'tshark', 'curl', 'docker', 'unshare']
PACKAGES = ['playwright', 'google-colab', 'aioquic', 'curl-cffi']


def command(args):
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=5, check=False)
        return dict(returncode=result.returncode, stdout=result.stdout[:3000], stderr=result.stderr[:1500])
    except (OSError, subprocess.TimeoutExpired) as error:
        return dict(error=type(error).__name__, message=str(error))


def main():
    now = datetime.now(timezone.utc)
    result = dict(stage='N0_environment_inventory', timestamp_utc=now.isoformat(),
        platform=platform.platform(), system=platform.system(), architecture=platform.machine(),
        python=sys.version, uid=os.getuid(), euid=os.geteuid(), tools={}, packages={},
        new_captures=0, model_forwards=0, model_fits=0, calibrations=0,
        installs=0, security_settings_changed=False, personal_profiles_accessed=False)
    assert result['system'] == 'Linux' and Path('/content').is_dir(), 'Expected Colab cloud Linux runtime'
    for name in TOOLS:
        executable = shutil.which(name)
        result['tools'][name] = dict(path=executable)
        if executable:
            result['tools'][name]['version'] = command([executable, '--version'])
    for name in PACKAGES:
        try:
            result['packages'][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result['packages'][name] = None
    status = dict(line.split(':', 1) for line in Path('/proc/self/status').read_text().splitlines() if ':' in line)
    caps = int(status['CapEff'].strip(), 16)
    result['capabilities'] = dict(effective_net_raw=bool(caps & (1 << 13)), effective_sys_admin=bool(caps & (1 << 21)),
        seccomp_mode=status.get('Seccomp', '').strip(), no_new_privileges=status.get('NoNewPrivs', '').strip())
    result['user_namespace_settings'] = {}
    for name in ['unprivileged_userns_clone', 'unprivileged_userns_apparmor_policy']:
        path = Path('/proc/sys/kernel') / name
        result['user_namespace_settings'][name] = path.read_text().strip() if path.is_file() else None
    if result['tools']['docker']['path']:
        result['docker_daemon'] = command([result['tools']['docker']['path'], 'info', '--format', '{{json .ServerVersion}}'])
    result['capture_or_browser_launch_attempted'] = False
    folder = Path('/content/quic_independent_probe_20261004')
    folder.mkdir(exist_ok=True)
    path = folder / ('environment_' + now.strftime('%Y%m%dT%H%M%SZ') + '.json')
    with path.open('x') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    print('N0_ENVIRONMENT_JSON_BEGIN')
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print('N0_ENVIRONMENT_JSON_END')
    print('N0_SAVED', str(path))


if __name__ == '__main__':
    main()

"""Install task-local official Chrome and Ubuntu tcpdump, then unprivileged blank smoke.

Run only in the fresh authorized Colab runtime. Does not change kernel settings,
disable browser sandboxing, capture packets, or navigate to a public page.
"""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import os
import shutil
import subprocess
import urllib.request
import zipfile

ROOT = Path('/content/quic_independent_probe_20261004')
VERSION = '154.0.8037.92'
URL = f'https://storage.googleapis.com/chrome-for-testing-public/{VERSION}/linux64/chrome-linux64.zip'
OUT = ROOT / 'tool_setup'
assert os.geteuid() == 0 and Path('/content').is_dir()
OUT.mkdir(exist_ok=False)
receipt = dict(stage='N0c_official_tools_and_sandbox_smoke',
    timestamp_utc=datetime.now(timezone.utc).isoformat(), chrome_url=URL,
    source_page='https://googlechromelabs.github.io/chrome-for-testing/',
    new_captures=0, model_forwards=0, public_page_navigations=0,
    security_settings_changed=False, sandbox_disabling_flags=[], commands={})

def save():
    (OUT / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')

def command(label, argv, timeout=60, **kwargs):
    try:
        result = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, **kwargs)
        (OUT / (label + '.stdout')).write_text(result.stdout)
        (OUT / (label + '.stderr')).write_text(result.stderr)
        item = dict(argv=argv, returncode=result.returncode,
            stdout_sha256=hashlib.sha256(result.stdout.encode()).hexdigest(),
            stderr_sha256=hashlib.sha256(result.stderr.encode()).hexdigest(),
            stdout_tail=result.stdout[-3000:], stderr_tail=result.stderr[-5000:])
    except subprocess.TimeoutExpired as error:
        stdout, stderr = error.stdout or b'', error.stderr or b''
        if isinstance(stdout, str): stdout = stdout.encode()
        if isinstance(stderr, str): stderr = stderr.encode()
        (OUT / (label + '.stdout')).write_bytes(stdout)
        (OUT / (label + '.stderr')).write_bytes(stderr)
        item = dict(argv=argv, error='TimeoutExpired', timeout_seconds=timeout,
            stdout_tail=stdout.decode(errors='replace')[-3000:],
            stderr_tail=stderr.decode(errors='replace')[-5000:])
    receipt['commands'][label] = item
    save()
    print(label, json.dumps(item), flush=True)
    return item

try:
    print('Downloading official Chrome for Testing', VERSION, flush=True)
    archive = OUT / 'chrome-linux64.zip'
    with urllib.request.urlopen(URL, timeout=60) as response, archive.open('xb') as output:
        shutil.copyfileobj(response, output)
    receipt['archive_sha256'] = hashlib.sha256(archive.read_bytes()).hexdigest()
    with zipfile.ZipFile(archive) as bundle:
        for item in bundle.infolist():
            target = (OUT / item.filename).resolve()
            assert target.is_relative_to(OUT.resolve()), 'Unsafe archive path'
            assert (item.external_attr >> 16) & 0o170000 != 0o120000, 'Unexpected symlink'
        bundle.extractall(OUT)
        for item in bundle.infolist():
            target = OUT / item.filename
            if not item.is_dir():
                target.chmod(0o755 if (item.external_attr >> 16) & 0o111 else 0o644)
    chrome = OUT / 'chrome-linux64/chrome'
    receipt['chrome_executable_sha256'] = hashlib.sha256(chrome.read_bytes()).hexdigest()
    save()
    deps = command('chrome_ldd', ['ldd', str(chrome)])
    assert deps.get('returncode') == 0 and 'not found' not in (OUT / 'chrome_ldd.stdout').read_text(), 'Chrome shared library missing; preserve setup and inspect'
    command('chrome_version', [str(chrome), '--version'])
    command('apt_tcpdump_policy_before', ['apt-cache', 'policy', 'tcpdump'])
    update = command('apt_update', ['apt-get', 'update'], timeout=180)
    assert update.get('returncode') == 0, 'Package index update failed'
    install = command('apt_install_tcpdump', ['apt-get', 'install', '-y', '--no-install-recommends', 'tcpdump'], timeout=180, env={**os.environ, 'DEBIAN_FRONTEND': 'noninteractive'})
    assert install.get('returncode') == 0, 'tcpdump installation failed'
    command('tcpdump_version', ['tcpdump', '--version'])
    smoke = OUT / 'sandbox_smoke'
    smoke.mkdir()
    os.chown(smoke, 65534, 65534)
    smoke.chmod(0o700)
    argv = [str(chrome), '--headless', '--no-first-run', '--no-default-browser-check',
        '--disable-background-networking', '--disable-sync', '--disable-extensions',
        '--disable-component-update', '--no-proxy-server',
        '--user-data-dir=' + str(smoke / 'profile'), '--dump-dom', 'about:blank']
    receipt['smoke_identity'] = dict(uid=65534, gid=65534, extra_groups=[])
    result = command('sandbox_blank_smoke', argv, timeout=30, user=65534, group=65534,
        extra_groups=[], cwd=str(smoke), env={'PATH': os.environ['PATH'], 'LANG': 'C.UTF-8',
        'XDG_CONFIG_HOME': str(smoke / 'config'), 'XDG_CACHE_HOME': str(smoke / 'cache')})
    receipt['sandbox_blank_smoke_passed'] = result.get('returncode') == 0 and '<html>' in result.get('stdout_tail', '')
    receipt['status'] = 'tools_ready_blank_smoke_passed' if receipt['sandbox_blank_smoke_passed'] else 'tools_ready_blank_smoke_failed'
except Exception as error:
    receipt['status'] = 'setup_stopped_preserving_failure'
    receipt['error'] = dict(type=type(error).__name__, message=str(error))
finally:
    receipt['completed_utc'] = datetime.now(timezone.utc).isoformat()
    save()
    print('N0C_RECEIPT_BEGIN', flush=True)
    print(json.dumps(receipt, indent=2), flush=True)
    print('N0C_RECEIPT_END', flush=True)

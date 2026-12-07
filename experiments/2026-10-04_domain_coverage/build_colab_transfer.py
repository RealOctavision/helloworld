#!/usr/bin/env python3
"""Build an auditable, hash-checked AE Colab transfer cell; never collect locally."""
import argparse
import base64
import hashlib
import html
import json
from pathlib import Path
import zlib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def build(plan_path):
    plan = json.loads(plan_path.read_text()); split=plan['split']
    assert plan['status'] == f'registered_before_AE_{split}_capture' and plan['registered_utc']
    design_path=ROOT/plan['design_path']
    assert sha(design_path)==plan['design_sha256']
    output=HERE/split
    design = json.loads(design_path.read_text())
    assert design['status'].startswith('registered_')
    assert design['registered_utc']
    runner = HERE / 'run_cloud_sessions.py'
    for path in [runner, Path(__file__)]:
        assert plan['sources_sha256'][str(path.relative_to(ROOT))] == sha(path)
    payload = {'design.json': design_path.read_text(), 'capture_plan.json': plan_path.read_text(), 'run_cloud_sessions.py': runner.read_text()}
    raw = json.dumps(payload, separators=(',', ':'), ensure_ascii=False).encode()
    digest = hashlib.sha256(raw).hexdigest()
    encoded = base64.b64encode(zlib.compress(raw, 9)).decode()
    # Scope contains no browser profiles or user credentials. Prior sandbox evidence is read-only.
    prior = {
        'O_development/run_cloud_development.py': '2b836242947e69ead5745c90188012f2f6f3324d229c00ae2cc6d3f30761a6b1',
        'O_development/controller_deadline.cjs': '38be3941bd933f457eac3e794e93c21e593e6c196791c7906ac69a50112eec5b',
        'preflight_capture/plan.json': '8f9aba3b0061ab7205e89c8a69980aed2ffb12f5c470f630881793c930b49227',
        'run_cloud_preflight.py': '2c1c31ee479ba991922240f384ecf7241c29097b40eae5a4d0c037fc46c5e7b4',
        'sandbox_cdp_smoke_v2.cjs': 'daa3d48e5effd23585c5e5ce75fa55aaf74fdfeaad3b5c7fb7600359e577bf5f',
    }
    cell = f'''# AE source transfer only: no installation, public navigation, capture, or model execution.
from pathlib import Path
import base64, hashlib, json, os, zlib
root = Path('/content/quic_independent_probe_20261004')
scope = root / 'AE_domain_coverage' / {split!r}
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert os.geteuid() == 0
prior = {prior!r}
for name, expected in prior.items():
    assert sha(root / name) == expected, 'Missing or changed retained dependency: ' + name
nplan = json.loads((root / 'preflight_capture/plan.json').read_text())
assert sha(root / 'sandbox_authorization.json') == nplan['authorization_sha256']
for name, tool in nplan['tools'].items():
    assert sha(tool['path']) == tool['sha256'], 'Changed retained binary: ' + name
payload = zlib.decompress(base64.b64decode({encoded!r}))
assert hashlib.sha256(payload).hexdigest() == {digest!r}
sources = json.loads(payload)
assert set(sources) == {{'design.json', 'capture_plan.json', 'run_cloud_sessions.py'}}
assert not scope.exists(), 'Refusing to overwrite an existing AE scope'
scope.mkdir(parents=True)
for name, content in sources.items():
    with (scope / name).open('x') as stream: stream.write(content)
    print(name, sha(scope / name))
print('AE_INPUTS_VERIFIED — collection not started; next cell performs the registered one-time batch.')
print({('import subprocess, sys\nsubprocess.run([sys.executable, "/content/quic_independent_probe_20261004/AE_domain_coverage/' + split + '/run_cloud_sessions.py", "--plan-sha", "' + sha(plan_path) + '", "--split", "' + split + '"], check=True)')!r})
'''
    (output / 'colab_cell.py').write_text(cell)
    page = f'''<!doctype html><html lang="ko"><meta charset="utf-8"><title>AE Colab source transfer</title>
<style>body{{font:16px system-ui;max-width:1000px;margin:35px auto;padding:15px}}textarea{{width:100%;height:65vh;font:12px monospace}}button{{padding:12px;margin:12px 0}}</style>
<h1>AE 수집 코드 전송</h1><p>이 셀은 등록된 파일과 기존 도구 해시를 검증하고 AE 파일만 복원합니다. 수집은 출력되는 다음 셀에서 시작합니다.</p>
<p>등록 설계 SHA256: <code>{sha(design_path)}</code></p>
<button id="copy">전송 셀 복사</button><span id="status"></span>
<textarea id="cell" readonly>{html.escape(cell)}</textarea>
<script>document.getElementById('copy').onclick=async()=>{{const t=document.getElementById('cell');t.focus();t.select();try{{await navigator.clipboard.writeText(t.value);document.getElementById('status').textContent='복사 완료';}}catch(e){{document.getElementById('status').textContent='텍스트가 선택되었습니다. 복사 단축키를 사용하세요.';}}}};</script></html>'''
    (output / 'colab_transfer.html').write_text(page)
    receipt = {'status': 'source_transfer_prepared_not_executed', 'design_sha256': sha(design_path), 'capture_plan_sha256':sha(plan_path), 'split':split,
               'runner_sha256': sha(runner), 'builder_sha256': sha(__file__),
               'payload_sha256': digest, 'payload_bytes': len(raw),
               'compressed_bytes': len(zlib.compress(raw, 9)), 'colab_cell_sha256': sha(output / 'colab_cell.py'),
               'colab_transfer_html_sha256': sha(output / 'colab_transfer.html'),
               'existing_remote_dependency_sha256': prior, 'new_capture_attempts': 0, 'model_forwards': 0}
    (output / 'collector_transfer_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    build(parser.parse_args().plan.resolve())

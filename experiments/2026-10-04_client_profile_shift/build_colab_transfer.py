#!/usr/bin/env python3
"""Build an auditable, hash-checked AC Colab transfer cell; never collect locally."""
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


def build(design_path, preflight=False):
    design = json.loads(design_path.read_text())
    assert design['status'] == ('draft_before_any_AC_capture_or_score' if preflight else 'registered_before_any_AC_capture_or_score')
    if not preflight: assert design['registered_utc']
    scope_name = 'AC_profile_preflight' if preflight else 'AC_development'
    prefix = 'colab_profile_preflight' if preflight else 'colab'
    purpose = '내부 빈 페이지에서 프로필만 확인합니다. 공개 사이트 탐색과 수집은 없습니다.' if preflight else '등록된 24개 세션을 한 번씩 수집합니다.'
    runner = HERE / 'run_cloud_development.py'
    controller = HERE / 'controller_client_profile.cjs'
    for path in [runner, controller, Path(__file__)]:
        assert design['sources_sha256'][str(path.relative_to(ROOT))] == sha(path)
    payload = {'design.json': design_path.read_text(), 'run_cloud_development.py': runner.read_text(), 'controller_client_profile.cjs': controller.read_text()}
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
    command = ['python3', '/content/quic_independent_probe_20261004/' + scope_name + '/run_cloud_development.py', '--design-sha', sha(design_path)]
    if preflight: command += ['--profile-preflight-only', '--scope-name', scope_name]
    launch = 'import subprocess\nsubprocess.run(' + repr(command) + ', check=True)'
    cell = f'''# AC source transfer only: no installation, public navigation, capture, or model execution.
from pathlib import Path
import base64, hashlib, json, os, zlib
root = Path('/content/quic_independent_probe_20261004')
scope = root / {scope_name!r}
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
assert set(sources) == {{'design.json', 'run_cloud_development.py', 'controller_client_profile.cjs'}}
assert not scope.exists(), 'Refusing to overwrite an existing AC scope'
scope.mkdir()
for name, content in sources.items():
    with (scope / name).open('x') as stream: stream.write(content)
    print(name, sha(scope / name))
print('AC_INPUTS_VERIFIED — transfer only; next cell: ' + {purpose!r})
print({launch!r})
'''
    (HERE / (prefix + '_cell.py')).write_text(cell)
    page = f'''<!doctype html><html lang="ko"><meta charset="utf-8"><title>AC Colab source transfer</title>
<style>body{{font:16px system-ui;max-width:1000px;margin:35px auto;padding:15px}}textarea{{width:100%;height:65vh;font:12px monospace}}button{{padding:12px;margin:12px 0}}</style>
<h1>AC 코드 전송</h1><p>이 셀은 파일과 기존 도구 해시를 검증하고 별도 AC 경로에 복원합니다. 출력되는 다음 셀은 {purpose}</p>
<p>설계 SHA256: <code>{sha(design_path)}</code></p>
<button id="copy">전송 셀 복사</button><span id="status"></span>
<textarea id="cell" readonly>{html.escape(cell)}</textarea>
<script>document.getElementById('copy').onclick=async()=>{{const t=document.getElementById('cell');t.focus();t.select();try{{await navigator.clipboard.writeText(t.value);document.getElementById('status').textContent='복사 완료';}}catch(e){{document.getElementById('status').textContent='텍스트가 선택되었습니다. 복사 단축키를 사용하세요.';}}}};</script></html>'''
    (HERE / (prefix + '_transfer.html')).write_text(page)
    receipt = {'status': 'source_transfer_prepared_not_executed', 'design_sha256': sha(design_path),
               'runner_sha256': sha(runner), 'controller_sha256': sha(controller), 'preflight_only_bundle': preflight, 'builder_sha256': sha(__file__),
               'payload_sha256': digest, 'payload_bytes': len(raw),
               'compressed_bytes': len(zlib.compress(raw, 9)), 'colab_cell_sha256': sha(HERE / (prefix + '_cell.py')),
               'colab_transfer_html_sha256': sha(HERE / (prefix + '_transfer.html')),
               'existing_remote_dependency_sha256': prior, 'new_capture_attempts': 0, 'model_forwards': 0}
    (HERE / (prefix + '_transfer_receipt.json')).write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--design', type=Path)
    parser.add_argument('--profile-preflight', action='store_true')
    args=parser.parse_args()
    design_path=args.design or HERE / ('design.draft.json' if args.profile_preflight else 'design.json')
    build(design_path.resolve(), args.profile_preflight)

"""Loopback-only teaching console with real inference and an auditable review queue."""
import argparse
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import time
import uuid

import numpy as np
from detector import Detector, HERE, sha

DECISIONS = {'pending': '미검토', 'investigating': '확인 중',
             'normal_new': '정상 신규 서비스', 'normal_known': '정상 등록 서비스',
             'follow_up': '추가 조사 필요'}


class ReviewReplay:
    def __init__(self, audit_path=None):
        self.policy = json.loads((HERE/'policy.json').read_text())
        self.results = json.loads((HERE/'results.json').read_text())
        if sha(HERE/'policy.json') != self.results['policy_sha256']:
            raise ValueError('Evaluation/policy mismatch')
        self.detector = Detector(self.policy)
        with np.load(HERE/'evaluation.npz') as z:
            self.x, self.y, self.ids = z['X'], z['y'], z['ids']
        self.labels = json.loads((HERE/'labels.json').read_text())
        self.cases = json.loads((HERE/'demo_cases.json').read_text())['cases']
        self.audit_path = audit_path or HERE/'review_actions.jsonl'
        self.lock = threading.Lock()
        self.reset()

    def reset(self):
        self.run_id = uuid.uuid4().hex
        self.states = []
        for i, case in enumerate(self.cases):
            x = self.x[case['index']]
            length = int(np.count_nonzero(x[1]))
            if length == 0 or np.any(x[1, :length] == 0) or np.any(x[:, length:] != 0):
                raise ValueError('Non-contiguous packet padding')
            self.states.append(dict(id=i, length=length, count=0, stage='collecting', packets=[],
                prediction=None, truth=None, decision='pending', note='', compute_ms=None))
        return self.snapshot()

    def snapshot(self):
        return dict(run_id=self.run_id, flows=self.states)

    def metadata(self):
        return dict(classes=self.detector.classes, results=self.results, decisions=DECISIONS,
            source='CESNET-QUICEXT-25 · 2025년 5월 S',
            mode='저장 메타데이터 재생 · 실제 20종 학생 모델 + 거리 판별',
            selection='발견·누락·오경보를 설명하기 위해 결과 확인 후 각 유형에서 최대 6건을 고른 24개 사례입니다. 실제 발생 비율과 다릅니다.')

    def _state(self, event):
        if event.get('run_id') != self.run_id:
            raise ValueError('재생이 초기화됐습니다. 화면을 새로고침하세요.')
        i = event.get('id')
        if type(i) is not int or not 0 <= i < len(self.states):
            raise ValueError('Invalid flow')
        return self.states[i]

    def step(self, event):
        st = self._state(event)
        if st['stage'] == 'finished':
            raise ValueError('Already finished')
        if type(event.get('seq')) is not int or event['seq'] != st['count']:
            raise ValueError('Packet sequence mismatch')
        index = self.cases[st['id']]['index']
        x = self.x[index]
        if st['count'] < st['length']:
            end = min(st['count']+5, st['length'])
            st['packets'].extend(x[:, st['count']:end].T.tolist())
            st['count'] = end
            if end == 30:
                self._predict(st)
        else:
            if st['prediction'] is None:
                self._predict(st)
            st['stage'] = 'finished'
            name = self.labels[int(self.y[index])]
            st['truth'] = dict(service=name, registered=name in self.detector.classes)
        return st

    def _predict(self, st):
        # Only observed packets are passed. Labels/case selection never enter Detector.
        x = np.zeros((1, 3, 30), dtype='float32')
        x[0, :, :st['count']] = np.array(st['packets'], dtype='float32').T
        start = time.perf_counter_ns()
        prediction = self.detector.predict(x)[0]
        st.update(prediction=prediction, stage='scored', compute_ms=(time.perf_counter_ns()-start)/1e6)

    def decide(self, event):
        st = self._state(event)
        if not st['prediction'] or not st['prediction']['review']:
            raise ValueError('검토 대상으로 표시된 연결만 처리할 수 있습니다.')
        decision, note = event.get('decision'), event.get('note', '')
        if decision not in DECISIONS or not isinstance(note, str) or len(note) > 500:
            raise ValueError('Invalid review decision')
        record = dict(time=datetime.now(timezone.utc).isoformat(), run_id=self.run_id,
            flow_id=st['id'], source_id=int(self.ids[self.cases[st['id']]['index']]),
            decision=decision, note=note, distance=st['prediction']['distance'],
            threshold=st['prediction']['threshold'], policy_sha256=self.results['policy_sha256'])
        with self.audit_path.open('a') as f:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')
        st.update(decision=decision, note=note)
        return st


def handler(replay):
    class Handler(BaseHTTPRequestHandler):
        def send(self, obj, status=200):
            data=json.dumps(obj, ensure_ascii=False, allow_nan=False).encode()
            self.send_bytes(data, 'application/json; charset=utf-8', status)

        def send_bytes(self, data, content_type, status=200):
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Content-Security-Policy', "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'")
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def local(self, mutate=False):
            host=f'127.0.0.1:{self.server.server_port}'
            if self.headers.get('Host') != host:
                self.send({'error':'Local host required'}, 403);return False
            if mutate and (self.headers.get('Origin') not in (None, 'http://'+host)
                           or self.headers.get('Content-Type') != 'application/json'):
                self.send({'error':'Local JSON request required'},403);return False
            return True

        def do_GET(self):
            if not self.local():return
            static={'/':'index.html','/app.js':'app.js','/style.css':'style.css'}
            if self.path in static:
                name=static[self.path]
                mime={'html':'text/html','js':'text/javascript','css':'text/css'}[name.split('.')[-1]]
                self.send_bytes((HERE/name).read_bytes(), mime+'; charset=utf-8')
            else:
                with replay.lock:
                    if self.path=='/api/meta':self.send(replay.metadata())
                    elif self.path=='/api/state':self.send(replay.snapshot())
                    else:self.send({'error':'Not found'},404)

        def do_POST(self):
            if not self.local(mutate=True):return
            try:
                n=int(self.headers.get('Content-Length','0'))
                if not 0<n<4096:raise ValueError('Invalid body size')
                event=json.loads(self.rfile.read(n))
                if not isinstance(event,dict):raise ValueError('JSON object required')
                with replay.lock:
                    if self.path=='/api/reset':result=replay.reset()
                    elif self.path=='/api/step':result=replay.step(event)
                    elif self.path=='/api/review':result=replay.decide(event)
                    else:self.send({'error':'Not found'},404);return
                    self.send(result)
            except (ValueError,TypeError,KeyError) as e:
                self.send({'error':str(e)},400)

        def log_message(self,*args):pass
    return Handler


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--port',type=int,default=8766)
    args=parser.parse_args()
    replay=ReviewReplay()
    server=ThreadingHTTPServer(('127.0.0.1',args.port),handler(replay))
    print(f'REVIEW_READY http://127.0.0.1:{args.port}',flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()

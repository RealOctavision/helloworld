"""Focused checks: archived predictions, streaming inputs, truth boundary and review writes."""
import json
from pathlib import Path
import tempfile
import threading
from urllib.request import Request, urlopen
from urllib.error import HTTPError
from http.server import ThreadingHTTPServer

import numpy as np
from detector import HERE, STRESS, sha, write_json
from server import ReviewReplay, handler


def rejected(fn):
    try:fn()
    except ValueError:return
    raise AssertionError('Invalid action accepted')


def run():
    with tempfile.TemporaryDirectory() as tmp:
        replay=ReviewReplay(Path(tmp)/'audit.jsonl')
        with np.load(HERE/'evaluation.npz') as z:
            ix=z['source_index'];pred=z['pred'];msp=z['msp'];dist=z['knn']
        with np.load(STRESS/'predictions.npz') as original:
            assert np.array_equal(original['I_KD_50_s201_pred'][ix],pred)
            np.testing.assert_allclose(original['I_KD_50_s201_msp'][ix],msp,rtol=2e-5,atol=2e-6)
        policy=replay.policy
        assert sha(HERE/'detector.py')==policy['detector_sha256']
        assert sha(HERE/'evaluate.py')==policy['evaluator_sha256']
        assert sha(HERE/'PROTOCOL.md')==policy['protocol_sha256']
        assert all(f['truth'] is None and f['prediction'] is None for f in replay.snapshot()['flows'])
        run_id=replay.run_id
        rejected(lambda:replay.step({'run_id':run_id,'id':0,'seq':1}))
        rejected(lambda:replay.step({'run_id':run_id,'id':True,'seq':0}))
        flagged=[]
        for st in replay.states:
            while st['stage']!='finished':
                assert st['truth'] is None
                previous=st['count']
                replay.step(dict(run_id=run_id,id=st['id'],seq=st['count']))
                if st['stage']!='finished':
                    assert st['truth'] is None
                    if st['count']<30:assert st['prediction'] is None
                if previous<st['count']:
                    rejected(lambda:replay.step(dict(run_id=run_id,id=st['id'],seq=previous)))
            index=replay.cases[st['id']]['index']
            assert st['prediction']['service']==replay.detector.classes[int(pred[index])]
            np.testing.assert_allclose(st['prediction']['distance'],dist[index],atol=2e-6)
            assert st['prediction']['review']==bool(dist[index]>policy['thresholds']['knn'])
            if st['prediction']['review']:flagged.append(st['id'])
        assert len(flagged)==12
        f=flagged[0]
        replay.decide(dict(run_id=run_id,id=f,decision='investigating',note='브라우저 확인 전 테스트'))
        record=json.loads(replay.audit_path.read_text().splitlines()[0])
        assert record['decision']=='investigating' and record['flow_id']==f
        rejected(lambda:replay.decide(dict(run_id=run_id,id=f,decision='malicious')))
        rejected(lambda:replay.decide(dict(run_id=run_id,id=f,decision='pending',note='x'*501)))
        accepted=next(st['id'] for st in replay.states if not st['prediction']['review'])
        rejected(lambda:replay.decide(dict(run_id=run_id,id=accepted,decision='normal_new')))
        replay.reset()
        rejected(lambda:replay.step(dict(run_id=run_id,id=0,seq=0)))
        assert replay.audit_path.read_text().count('\n')==1
        server=ThreadingHTTPServer(('127.0.0.1',0),handler(replay))
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        base=f'http://127.0.0.1:{server.server_port}'
        try:
            with urlopen(base+'/api/state') as response:
                assert json.load(response)['run_id']==replay.run_id
            for body,headers,expected in [({}, {'Origin':'https://example.com','Content-Type':'application/json'},403),
                                           ([],{'Content-Type':'application/json'},400)]:
                try:urlopen(Request(base+'/api/reset',data=json.dumps(body).encode(),headers=headers))
                except HTTPError as e:assert e.code==expected
                else:raise AssertionError('HTTP boundary failed')
            try:urlopen(Request(base+'/api/state',headers={'Host':'example.com'}))
            except HTTPError as e:assert e.code==403
            else:raise AssertionError('Host boundary failed')
        finally:server.shutdown();server.server_close();thread.join()
    write_json(HERE/'verification.json',dict(status='passed',archived_prediction_rows=len(ix),
        streamed_flows=len(replay.cases),stream_and_batch_match=True,truth_hidden_until_end=True,
        stale_and_out_of_order_rejected=True,review_audit_persisted=True,local_http_boundaries=True,
        policy_sha256=sha(HERE/'policy.json')))
    print('PASS: archived predictions, 24 streaming flows, review audit, reset/order and local HTTP boundaries')


if __name__=='__main__':run()

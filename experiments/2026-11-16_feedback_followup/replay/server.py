"""Local metadata replay. Each prediction calls the frozen model on received data."""
from pathlib import Path
import argparse,json,sys,time,threading
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
import numpy as np
import torch
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
OLD=ROOT/'experiments/2026-11-15_weak8_colab';BUNDLE=OLD/'model_bundle'
sys.path.insert(0,str(BUNDLE))
from inference_api import Predictor
torch.set_num_threads(2)
torch.backends.nnpack.set_flags(False)

class Replay:
    def __init__(self):
        self.early=Predictor('first30_no_ipt',version='new')
        self.final=Predictor('whole_flow_with_ipt',version='new')
        self.classes=self.early.classes
        with np.load(OLD/'confirmation_input_sample.npz') as z:
            self.x=np.array(z['X'][:64]);self.s=np.array(z['s'][:64]);self.ids=np.array(z['id'][:64])
        self.y=np.array(np.load(OLD/'data/confirmation/y.npy',mmap_mode='r')[:64])
        assert np.array_equal(self.ids,np.load(OLD/'data/confirmation/id.npy',mmap_mode='r')[:64])
        self.states={};self.lock=threading.Lock()
    def source(self):
        return dict(classes=self.classes,flows=[dict(id=i,packets=self.x[i,:,self.x[i,1]!=0].tolist(),
            duration_ms=float(self.s[i,20])*1000,stats=self.s[i].tolist()) for i in range(len(self.x))],
            note='저장된 첫 최대 30패킷과 종료 통계의 재생입니다. 흐름 시작 간격은 모의 배치합니다. 첫30 이후 패킷은 자료에 없습니다.')
    def process(self,event):
        k=event.get('id');kind=event.get('kind')
        if type(k) is not int or not 0<=k<len(self.x):raise ValueError('Unknown flow')
        st=self.states.setdefault(k,dict(x=np.zeros((1,3,30),'f4'),count=0,early=None,final=None))
        if st['final'] is not None:raise ValueError('Flow is already complete')
        result=dict(id=k,count=st['count'],stage='collecting')
        if kind=='packet':
            if event.get('seq')!=st['count'] or st['count']>=30:raise ValueError('Packet order mismatch')
            p=np.asarray(event.get('packet'),dtype='f4')
            if p.shape!=(3,) or not np.isfinite(p).all() or p[1] not in [-1,1] or not 0<=p[0]<=65000 or not 1<=p[2]<=1500 or p[2]!=int(p[2]):raise ValueError('Invalid canonical packet')
            st['x'][0,:,st['count']]=p;st['count']+=1;result['count']=st['count']
            if st['count']==30:self.classify(st,result,False)
        elif kind=='end':
            if st['count']==0:raise ValueError('No received packets')
            stats=np.asarray(event.get('stats'),dtype='f4')
            if stats.shape!=(37,) or not np.isfinite(stats).all() or (stats<0).any():raise ValueError('Invalid full-flow metadata')
            if st['early'] is None:self.classify(st,result,False)
            self.classify(st,result,True,stats)
            result.update(truth=self.classes[int(self.y[k])],early_correct=st['early']==int(self.y[k]),final_correct=st['final']==int(self.y[k]))
        else:raise ValueError('Unknown event')
        return result
    def classify(self,st,result,final,stats=None):
        t=time.perf_counter_ns();model=self.final if final else self.early
        p=int(model.predict(st['x'],stats[None] if final else None)[0]);ms=(time.perf_counter_ns()-t)/1e6
        key='final' if final else 'early';st[key]=p
        result.update(stage=key,**{key:self.classes[p],key+'_compute_ms':ms})

def handler(replay):
    class Handler(BaseHTTPRequestHandler):
        def send(self,obj,status=200):
            b=json.dumps(obj,ensure_ascii=False).encode();self.send_response(status);self.send_header('Content-Type','application/json; charset=utf-8');self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(b)));self.end_headers();self.wfile.write(b)
        def do_GET(self):
            if self.path=='/api/source':self.send(replay.source())
            elif self.path=='/':
                b=(HERE/'index.html').read_bytes();self.send_response(200);self.send_header('Content-Type','text/html; charset=utf-8');self.send_header('Content-Length',str(len(b)));self.end_headers();self.wfile.write(b)
            else:self.send({'error':'Not found'},404)
        def do_POST(self):
            expected=f'127.0.0.1:{self.server.server_port}'
            if self.headers.get('Host')!=expected or self.headers.get('Origin') not in [None,'http://'+expected]:self.send({'error':'Local origin required'},403);return
            try:
                n=int(self.headers.get('Content-Length','0'))
                if not 0<n<16384:raise ValueError('Invalid body size')
                event=json.loads(self.rfile.read(n))
                with replay.lock:
                    if self.path=='/api/reset':replay.states.clear();result={'reset':True}
                    elif self.path=='/api/event':result=replay.process(event)
                    else:self.send({'error':'Not found'},404);return
                self.send(result)
            except (ValueError,TypeError,KeyError) as e:self.send({'error':str(e)},400)
        def log_message(self,*args):pass
    return Handler

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=8765);args=p.parse_args()
    replay=Replay();server=ThreadingHTTPServer(('127.0.0.1',args.port),handler(replay))
    print(f'REPLAY_READY http://127.0.0.1:{args.port}',flush=True);server.serve_forever()

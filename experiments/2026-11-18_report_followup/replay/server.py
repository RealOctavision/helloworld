"""Reuse the existing event validation and local HTTP server for fixed-policy replay."""
from pathlib import Path
import importlib.util,json,sys,time,argparse
import numpy as np
HERE=Path(__file__).resolve().parent;H=HERE.parent;ROOT=H.parents[1]
spec=importlib.util.spec_from_file_location('original_replay',ROOT/'experiments/2026-11-16_feedback_followup/replay/server.py');original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)
original.HERE=HERE
import torch,xgboost as xgb
from context_model import forward_neural
from features import stats69

class Replay(original.Replay):
    def __init__(self):
        super().__init__()
        with np.load(HERE/'examples.npz') as z:self.x=z['X'];self.s=z['s'];self.y=z['y'];self.ids=z['id']
        self.policy=json.loads((H/'update_frozen.json').read_text())
    def source(self):
        r=super().source();r['note']='설명용으로 고른 16건입니다. 이 화면의 정답 비율은 전체 성능이 아닙니다.';return r
    @torch.inference_mode()
    def classify(self,st,result,final,stats=None):
        start=time.perf_counter_ns();m=self.final if final else self.early;x=st['x'];tx=torch.as_tensor(x);length=(x[:,1]!=0).sum(1)
        if final:
            s=stats[None];n=forward_neural(m.cnn,tx,s).numpy();t=m.tree.predict(xgb.DMatrix(stats69(s,'with_ipt'),nthread=2),output_margin=True);z=.75*n+.25*t
        else:z=m.cnn(tx).numpy()
        z=z+m.bias[np.searchsorted(m.bounds,length)];p=int(z.argmax(1)[0]);v=np.partition(z[0],-2)[-2:];margin=float(v[-1]-v[-2]);key='final' if final else 'early';st[key]=p;st[key+'_margin']=margin
        result.update(stage=key,**{key:self.classes[p]})
        if final:
            rule=self.policy['selected'];em=st['early_margin']/self.policy['temperature_initial'];fm=margin/self.policy['temperature_final'];choose=rule['kind']=='always' or (fm-em>=rule['delta'] and fm>=rule['min_final_margin']);g=p if choose else st['early'];st['selected']=g
            result.update(selected=self.classes[g],decision='전체 통계 반영' if choose else '초기 판정 유지',bytes=float(stats[0])+float(stats[1]),duration_s=float(stats[20]))
        result[key+'_compute_ms']=(time.perf_counter_ns()-start)/1e6
    def process(self,event):
        result=super().process(event)
        if result['stage']=='final':result['selected_correct']=self.states[event['id']]['selected']==int(self.y[event['id']])
        return result

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--port',type=int,default=8767);a=parser.parse_args();r=Replay();s=original.ThreadingHTTPServer(('127.0.0.1',a.port),original.handler(r));print(f'REPLAY_READY http://127.0.0.1:{a.port}',flush=True);s.serve_forever()

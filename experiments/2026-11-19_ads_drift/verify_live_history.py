"""Verify a real daily snapshot and benchmark warm raw compact inference on that snapshot."""
from shared import *
from history_rows import D
from server_history import history,facts
from deployment import R
from history_runtime import correction
from history_tiny_runtime import packet_inputs,adjusted
from bounded_history import PackedHistory
from daily_history import save,load
from slim import AppClassifier,package_for
from itertools import chain
import tempfile,zipfile,subprocess,time,resource,platform,hashlib,os
def run():
    k='compact';c=json.loads((D/'compact_guard_lock.json').read_text());v=json.loads((D/'packed_lock.json').read_text())['picks']['under180k'];c['bounded']=v
    m=json.loads((P/'final_lock.json').read_text())['compact'];net=AppClassifier(package_for(m[5:])).net
    mode=json.loads((D/'compact_head_lock.json').read_text())['winner']['mode']
    with np.load(D/('compact_head_'+mode+'.npz')) as f:state={n:f[n].astype('f4') for n in f}
    h=history('blind','test');ids0=read(P/'cache/blind','id');ids1=read(folder('test'),'id');h['pred']=np.concatenate([read(P/'cache/blind',m+'_pred'),read(P/'cache/test',m+'_pred')[~np.isin(ids1,ids0)]])
    q=facts('fresh4');days=(q['start']//86400).astype('i8');day=int(np.unique(days)[len(np.unique(days))//2]);ix=np.flatnonzero(days==day)
    clock=(np.ceil(h['end']+3600)//86400).astype('i8');order=np.argsort(clock,kind='stable');t=clock[order];table=PackedHistory(v['width'],v['half_life'],v['precision']);daily_times=[];last=None
    for i in range(int(t.min()),day+1):
        a,b=np.searchsorted(t,[i-1,i]);rr=order[a:b];records={n:h[n][rr] for n in ('end','host','group','pred')};beg=time.perf_counter()
        if i==day:last=records;break
        table.advance(i,records);daily_times.append(time.perf_counter()-beg)
    zipfile_path=R/'53종_소형_이력분류기.zip'
    with tempfile.TemporaryDirectory() as td:
        root=Path(td)
        with zipfile.ZipFile(zipfile_path) as z:z.extractall(root)
        save(root/'state.npz',table,c);np.savez(root/'completed.npz',**last,model=np.array('compact'))
        proc=subprocess.run([sys.executable,'-B','daily_history.py','advance','state.npz','--records','completed.npz'],cwd=root,capture_output=True,text=True);assert proc.returncode==0,proc.stderr
        table=load(root/'state.npz',c);sample={n:read(D,'fresh4_'+n)[ix] for n in ('X','s','host','group','start','end')};np.savez(root/'query.npz',**sample)
        proc=subprocess.run([sys.executable,'-B','history_predict.py','predict','query.npz','out.npy','--weights','.','--model','compact','--mode','bounded','--history-state','state.npz'],cwd=root,capture_output=True,text=True)
        assert proc.returncode==0,proc.stderr;
        expected=read(D,'fresh4_packed_under180k_pred')[ix];out=np.load(root/'out.npy');assert np.array_equal(out,expected)
        def one(rows):
            xx=sample['X'][rows].astype('f4');ss=sample['s'][rows].astype('f4')
            with torch.inference_mode():z=net(torch.from_numpy(xx),torch.from_numpy(ss)).numpy()
            top=np.argsort(-z,axis=1,kind='stable')[:,:4];raw=np.take_along_axis(z,top,1);raw-=raw[:,:1].copy()
            now={n:sample[n][rows] for n in ('host','group','start')};now['top']=top
            begin=time.perf_counter_ns();delta=table.offsets(now,c['prior'],c['alpha']);inter=time.perf_counter_ns()
            geom=packet_inputs(xx,ss).astype('f2').astype('f4');final=adjusted(top,raw,raw+v['weight']*delta,geom,state)
            prediction=top[np.arange(len(top)),final.argmax(1)];return prediction,(inter-begin)/1.e6
        rr=np.random.default_rng(52893);lat={}
        for n,trials in [(1,100),(128,35)]:
            z=[];cost=[];ids=np.arange(len(ix))
            for rep in range(trials+5):
                chosen=rr.choice(ids,n,False);begin=time.perf_counter_ns();pred,base=one(chosen);elapsed=(time.perf_counter_ns()-begin)/1.e6
                assert np.array_equal(pred,expected[chosen])
                if rep>=5:z.append(elapsed);cost.append(base)
            lat[n]=dict(median_ms=float(np.median(z)),p95_ms=float(np.quantile(z,.95)),counter_query_ms=float(np.median(cost)),rounds=trials)
        dump(D/'live_verified.json',dict(date=str(np.datetime64(day,'D')),actual_raw_flows=len(ix),state_bytes=table.numeric_bytes,snapshot_bytes=(root/'state.npz').stat().st_size,median_day_update_ms=1000*float(np.median(daily_times)),latency=lat,threads=2,hardware=platform.machine(),zip_sha256=hashlib.sha256(zipfile_path.read_bytes()).hexdigest()))
if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):run()

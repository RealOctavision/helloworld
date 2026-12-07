"""Advance the compact model's fixed-size counter state one completed UTC day at a time."""
from pathlib import Path
import argparse,datetime,json,os,tempfile
import numpy as np
from bounded_history import PackedHistory,History
def new(config):
    c=config['bounded'];return History(c['width'],c['half_life']) if c['precision']=='f32' else PackedHistory(c['width'],c['half_life'],c['precision'])
def load(path,config):
    table=new(config)
    with np.load(path,allow_pickle=False) as f:
        if str(f['signature'])!=json.dumps(config['bounded'],sort_keys=True):raise ValueError('Counter state was created with other settings')
        table.day=int(f['day'])
        for k in ('world','host','group'):
            v=f[k];buf=getattr(table,k)
            if buf.shape!=v.shape or buf.dtype!=v.dtype:raise ValueError('Invalid counter array')
            buf[:]=v
        if hasattr(table,'scales'):
            for k in ('host','group'):table.scales[k][:]=f[k+'_scale']
    return table
def save(path,table,config):
    d=dict(day=np.int64(table.day),world=table.world,host=table.host,group=table.group,signature=np.array(json.dumps(config['bounded'],sort_keys=True)))
    if hasattr(table,'scales'):d.update({k+'_scale':v for k,v in table.scales.items()})
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as tmp:np.savez_compressed(tmp,**d);name=tmp.name
    os.replace(name,path)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['init','advance']);p.add_argument('state',type=Path);p.add_argument('--day');p.add_argument('--records',type=Path);p.add_argument('--config',type=Path,default=Path(__file__).resolve().parent/'compact.json');args=p.parse_args()
    cfg=json.loads(args.config.read_text())
    if args.action=='init':
        if args.state.exists():p.error('State already exists')
        if not args.day:p.error('Set the UTC day as YYYY-MM-DD')
        table=new(cfg);table.day=(datetime.date.fromisoformat(args.day)-datetime.date(1970,1,1)).days
    else:
        table=load(args.state,cfg)
        if not args.records:p.error('Supply the preceding day of records with --records')
        with np.load(args.records,allow_pickle=False) as z:
            if 'model' in z and str(z['model'])!='compact':raise ValueError('Use this compact model’s own past predictions')
            rec={k:z[k] for k in ('end','host','group','pred')}
        table.advance(table.day+1,rec)
    save(args.state,table,cfg)
if __name__=='__main__':main()

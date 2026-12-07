"""Describe raw packet-arrival span; inference latency excludes this acquisition time."""
import json
from pathlib import Path
import numpy as np
import runner
from run_frozen_rejector import read_npz
from run_teacher_outlier_exposure import MONTH_HASHES


def summarize(raw):
    valid=raw[:,1]!=0
    assert np.isin(raw[:,1],[-1,0,1]).all() and (raw[:,0]>=0).all()
    elapsed=np.cumsum(raw[:,0],axis=1,dtype=np.int64)
    span=np.where(valid,elapsed,0).max(1)
    full=valid.sum(1)
    return dict(rows=len(raw),stored_packet_count_quantiles=np.quantile(full,[.5,.9,.95,.99]).tolist(),
        stored_prefix_span_ms_quantiles=np.quantile(span,[.5,.9,.95,.99]).tolist(),
        deadlines={str(ms):dict(rows_losing_stored_packets=float((valid & (elapsed>ms)).any(1).mean()),
            mean_packets_available=float((valid & (elapsed<=ms)).sum(1).mean())) for ms in [100,500,1000,5000]},
        thirty_packet_rows=int((full==30).sum()))


def main():
    toy=np.zeros((2,3,30),dtype=np.int32);toy[:,1,:3]=[1,-1,1];toy[:,2,:3]=100
    toy[0,0,:3]=[0,500,600];toy[1,0,:3]=[0,10,20]
    check=summarize(toy)
    assert check['deadlines']['1000']['rows_losing_stored_packets']==.5
    assert check['deadlines']['1000']['mean_packets_available']==2.5
    root=Path(__file__).parent;rows={}
    for month,sha in MONTH_HASHES.items():
        path=root/'evaluation'/f'open_set_{month}.npz';assert runner.legacy.digest(path)==sha
        raw=read_npz(path);background=np.isin(raw['app'],[0,51,52])&(raw['y']<0)
        groups={'known':raw['y']>=0,'background':background,'named_outside':(raw['y']<0)&~background}
        rows[month]={name:summarize(raw['X'][mask]) for name,mask in groups.items()}
    result=dict(rows=rows,data_sha256=MONTH_HASHES,source_sha256=runner.legacy.digest(__file__),
        interpretation='Raw IPT milliseconds from first packet, before clipping. Descriptive only; no cropped-input model evaluation yet.',
        limitations=['Not end-to-end deployment latency: packet exporter/flow termination timeout, capture and application overhead excluded.',
            'Fewerthan30recordedpackets doesnot prove online flow completion at lastrecordedpacket.',
            'Stored-input span, not fullflow duration. Cohorts intentionally50/50known/outside.'])
    runner.atomic_json(root/'current_runtime_results/observation_span.json',result)
    for month,groups in rows.items():print(month,json.dumps({k:v['deadlines']['1000'] for k,v in groups.items()}))


if __name__=='__main__':main()

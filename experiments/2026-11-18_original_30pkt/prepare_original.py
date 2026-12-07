"""Pack the complete W46 split into day files. SNI is only used to choose the label."""
import argparse
import ctypes
import json
import hashlib
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pyarrow as pa
from pyarrow import csv
from sklearn.model_selection import train_test_split
from domains import map_sni, domains

HERE=Path(__file__).resolve().parent
OUT=HERE/"full"
ROWS=1_000_000
SAMPLE_SEED=1646

def process(path,parser):
    day=path.name[6:14]
    dst=OUT/day
    dst.mkdir(exist_ok=True)
    if (dst/"done.json").is_file():return
    opts=csv.ConvertOptions(include_columns=["ID","QUIC_SNI","PPI"],column_types={"ID":pa.uint64(),"QUIC_SNI":pa.binary(),"PPI":pa.binary()})
    rd=csv.open_csv(path,read_options=csv.ReadOptions(block_size=8*1024**2),convert_options=opts)
    total, kept, verified=0,0,0
    with ExitStack() as stack:
        xf,yf,idf=[stack.enter_context((dst/k).open("wb")) for k in ("x.bin","y.bin","ids.bin")]
        for batch in rd:
            raw_names=batch.column(1).dictionary_encode()
            lookup=np.array([map_sni(raw or b"") for raw in raw_names.dictionary.to_pylist()],dtype="int16")
            labels=lookup[raw_names.indices.to_numpy()]
            rows=np.flatnonzero(labels>=0).astype("int32")
            buf=batch.column(2)
            assert buf.offset==0 and buf.null_count==0
            _, offsets, data=buf.buffers()
            x=np.zeros((len(rows),3,30),"uint16")
            err=parser(data.address,offsets.address,rows.ctypes.data,len(rows),x.ctypes.data)
            if err:raise ValueError(f"Invalid PPI on {day}, row {total+rows[err-1]}")
            if len(rows):
                i=len(rows)//2
                raw=np.asarray(json.loads(buf[int(rows[i])].as_py()),dtype="int64")
                raw[0]=np.clip(raw[0],0,65000);raw[2]=np.clip(raw[2],1,1500)
                assert np.array_equal(x[i,:,:raw.shape[1]],raw.astype("uint16")) and not np.any(x[i,:,raw.shape[1]:])
                verified+=1
            x.tofile(xf);labels[rows].tofile(yf);batch.column(0).to_numpy()[rows].tofile(idf)
            total+=len(batch);kept+=len(rows)
    print(day,total,kept,flush=True)
    (dst/"done.json").write_text(json.dumps(dict(rows=total,kept=kept,cross_checked_batches=verified)))

def sample():
    ys=np.concatenate([np.fromfile(d/"y.bin","i2") for d in sorted(OUT.glob("2022*"))])
    summary={"source_rows":sum(json.loads(p.read_text())["rows"] for p in OUT.glob("*/done.json")),
             "mapped_rows":len(ys),"counts":np.bincount(ys,minlength=2000).tolist(),"seed":SAMPLE_SEED,"splits":{}}
    assert len(summary["counts"])==2000
    for phase,lo in (("val",1000),("test",1500)):
        pool=np.flatnonzero((ys>=lo)&(ys<lo+500)).astype("i4")
        counts=np.bincount(ys[pool],minlength=2000)
        assert len(pool)>=2*ROWS and min(counts[lo:lo+500])>=2
        remaining,q=train_test_split(pool,test_size=ROWS,random_state=SAMPLE_SEED,stratify=ys[pool])
        p=counts[ys[remaining]].astype("f8")**-.5
        db=np.random.default_rng(SAMPLE_SEED+lo).choice(remaining,size=ROWS,replace=False,p=p/p.sum())
        assert not np.intersect1d(db,q).size and len(np.unique(ys[q]))==len(np.unique(ys[db]))==500
        for k,idx in (("db",db),("q",q)):
            np.save(OUT/f"{phase}_{k}.npy",idx)
            summary["splits"][phase+"_"+k]=dict(n=len(idx),sha256=hashlib.sha256(idx.tobytes()).hexdigest())
    (OUT/"split.json").write_text(json.dumps(summary,indent=2))
    print("Full split ready",summary["source_rows"],summary["mapped_rows"],flush=True)

def main(so):
    OUT.mkdir(exist_ok=True)
    parser=ctypes.CDLL(str(so)).parse_ppi
    parser.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p]
    parser.restype=ctypes.c_int
    while True:
        for receipt in sorted((HERE/"raw").glob("*.receipt.json")):
            path=receipt.with_name(receipt.name.replace(".receipt.json",".gz"))
            process(path,parser)
        if len(list(OUT.glob("*/done.json")))==7:break
        time.sleep(8)
    sample()

if __name__=="__main__":
    arg=argparse.ArgumentParser();arg.add_argument("parser_library",type=Path);main(arg.parse_args().parser_library)

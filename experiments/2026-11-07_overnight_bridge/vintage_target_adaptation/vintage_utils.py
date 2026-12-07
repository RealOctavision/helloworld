from pathlib import Path
import sys, json, hashlib
import numpy as np
C=Path(__file__).resolve().parent
D=C.parent; ROOT=D.parents[1]; W=D/'earlier_release_only'
sys.path.insert(0,str(W))
from w47_utils import MIX,SOURCE,VINTAGE,OLD,sha,load,save,dump,table,canonical,keys,contains,names
DAT={'purchase':('W44','20221106',1024,20221106001),'test':('W45','20221113',100000,20221113001)}
SPEC='8d4eae8f5d63607669d43a93670eab1f898f2b41fa1d6b70668d9de94ec21470'
def check():
    assert sha(C/'PROTOCOL.md')==(C/'protocol.sha256').read_text().split()[0]
    assert sha(C/'score_spec.md')==SPEC
def ckpt(role,seed):
    return (D/f'teacher/extended/deployment/champion_{seed}.zip' if role=='champion' else MIX/f'student_{seed}.pt')
def mix64(ids,salt):
    z=np.asarray(ids,dtype=np.uint64)^np.uint64(salt)
    z=z+np.uint64(0x9e3779b97f4a7c15)
    z=(z^(z>>np.uint64(30)))*np.uint64(0xbf58476d1ce4e5b9)
    z=(z^(z>>np.uint64(27)))*np.uint64(0x94d049bb133111eb)
    return z^(z>>np.uint64(31))

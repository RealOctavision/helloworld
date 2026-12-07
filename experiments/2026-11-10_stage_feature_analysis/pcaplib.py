import struct,sys,collections
def pkts(path):
    b=open(path,'rb').read()
    m=b[:4]
    if m in (b'\xd4\xc3\xb2\xa1',b'\x4d\x3c\xb2\xa1'):
        e='<'; lt=struct.unpack('<I',b[20:24])[0]; o=24
        while o+16<=len(b):
            ts,tu,cl,ol=struct.unpack(e+'IIII',b[o:o+16]); yield lt,ts+tu/1e6,b[o+16:o+16+cl]; o+=16+cl
    elif m==b'\x0a\x0d\x0d\x0a':
        o=0; lts=[]
        while o+12<=len(b):
            bt,bl=struct.unpack('<II',b[o:o+8])
            if bt==1: lts.append(struct.unpack('<H',b[o+8:o+10])[0])
            elif bt==6:
                iid,th,tl,cl,ol=struct.unpack('<IIIII',b[o+8:o+28]); yield lts[iid],((th<<32)|tl)/1e6,b[o+28:o+28+cl]
            o+=bl
    else: raise SystemExit('unknown '+m.hex())
def udp(lt,d):
    if lt==1: et=struct.unpack('>H',d[12:14])[0]; d=d[14:]
    elif lt==113: et=struct.unpack('>H',d[14:16])[0]; d=d[16:]
    elif lt==276: et=struct.unpack('>H',d[0:2])[0]; d=d[20:]
    elif lt in (101,228,229): et=0x800 if d[0]>>4==4 else 0x86dd
    else: return None
    if et==0x800:
        ihl=(d[0]&15)*4
        if d[9]!=17: return None
        s,dd=d[12:16],d[16:20]; u=d[ihl:]
    elif et==0x86dd:
        if d[6]!=17: return None
        s,dd=d[8:24],d[24:40]; u=d[40:]
    else: return None
    sp,dp,l=struct.unpack('>HHH',u[:6]); return s,sp,dd,dp,u[8:]

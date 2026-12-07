from pathlib import Path
import sys,time,signal,subprocess,os
h=Path("/content")
marker=h/"fast_transfer.pid"
if not marker.exists() and not (h/"ORIG.h5").exists():
    old=int((h/"source.pid").read_text())
    proc=Path(f"/proc/{old}")
    if proc.exists():
        args=(proc/"cmdline").read_bytes().split(b"\0")
        assert b"source.py" in args
        os.kill(old,signal.SIGTERM)
        for _ in range(30):
            if not proc.exists() or (proc/"stat").read_text().split()[2]=="Z":break
            time.sleep(.1)
    p=subprocess.Popen([sys.executable,"-u","source.py"],cwd=h,stdout=(h/"source.log").open("ab",buffering=0),
                       stderr=subprocess.STDOUT,start_new_session=True)
    marker.write_text(str(p.pid))
print("fast download",marker.exists())
for name in ["gpu_check","build_verbose"]:
    p=h/(name+".log")
    if p.exists():
        lines=p.read_text(errors="replace").splitlines()
        print(name,[s[:300] for s in lines if any(t in s.lower() for t in ["fatal","cmake error","unsupported gpu","no opencl","tested","cuda tree","not found"])][-6:])

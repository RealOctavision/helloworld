"""Wait for the inputs of a local evaluation before starting its process."""
from pathlib import Path
import subprocess,sys,time
P=Path(__file__).resolve().parent
required,script,*args=sys.argv[1:]
while not all((P/k).is_file() for k in required.split(',')):
    time.sleep(8)
subprocess.run([sys.executable,'-B',str(P/script),*args],check=True)

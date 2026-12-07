from pathlib import Path
import time,subprocess,sys
here=Path(__file__).resolve().parent
while not (here/"public_data/CESNET-TLS-Year22-XS.h5").exists():time.sleep(3)
subprocess.run([sys.executable,"-u",str(here/"prepare.py"),"tls"],check=True)
wrapper=here.parent/"2026-11-15_weak8_colab/model_bundle/macos_python.py"
for script,args in [("frozen_bundle.py",[]),("trees.py",["tls"])]:
    subprocess.run([sys.executable,str(wrapper),"-u",str(here/script),*args],check=True)

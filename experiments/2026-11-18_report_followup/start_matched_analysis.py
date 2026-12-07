from pathlib import Path
import subprocess,sys
h=Path('/content/revision53');p=subprocess.Popen([sys.executable,'-u',str(h/'analyze_matched.py')],stdout=(h/'matched_analysis.log').open('a'),stderr=subprocess.STDOUT,start_new_session=True);print('MATCHED_ANALYSIS_QUEUED',p.pid)

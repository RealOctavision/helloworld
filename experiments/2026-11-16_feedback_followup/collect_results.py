from pathlib import Path
import tarfile
from colab_cli.common import state
from colab_cli.auth import AuthProvider
from colab_cli.contents import ContentsClient
state.auth_provider=AuthProvider.OAUTH2
c=ContentsClient(state.get_session('capstone-feedback-20261116'));h=Path(__file__).resolve().parent
c.download('/content/review53/followup_results.tar.gz',str(h/'followup_results.tar.gz'))
(h/'results').mkdir(exist_ok=True)
with tarfile.open(h/'followup_results.tar.gz') as t:t.extractall(h/'results',filter='data')
for name in ['campaign.log','recovered_analysis.log']:
 try:c.download('/content/review53/'+name,str(h/name));print(name,(h/name).read_text(errors='replace')[-2000:])
 except FileNotFoundError:pass
try:c.download('/content/review53/temporal/ready.json',str(h/'results/temporal_ready.json'))
except FileNotFoundError:pass
print('RESULT_JSONS',len(list((h/'results').rglob('*.json'))),flush=True)

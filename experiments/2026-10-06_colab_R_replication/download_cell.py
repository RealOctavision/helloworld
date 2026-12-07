from pathlib import Path
from google.colab import files
p = Path('/content/service20_R_replication_results.zip')
assert p.exists(), 'Results archive is not ready yet'
files.download(str(p))

from pathlib import Path
p=Path('/content/frozen_assets.tar.gz');print({'received_bytes':p.stat().st_size if p.exists() else None,'expected_bytes':129007843})

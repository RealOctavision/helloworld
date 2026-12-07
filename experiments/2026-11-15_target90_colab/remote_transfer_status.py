from pathlib import Path
p=Path('/content/calibration_recovery.tar.gz');print({'received_bytes':p.stat().st_size if p.exists() else None,'expected_bytes':294074290})

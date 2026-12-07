"""Versioned native hostname evidence: explicit services precede backgrounds.

This project rule follows the QUIC22 paper's background definition and the
QUICEXT25 CSV's explicit service rows. It does not claim to reproduce unpublished
QUICEXT25 labeling code. Host evidence alone never admits a captured connection.
The original domain_candidates function and all historical outcomes stay intact.
"""
import csv
import fnmatch
from pathlib import Path
import re

VERSION = 'Q_explicit_service_before_background_v1'
BACKGROUND = frozenset({'default-background','google-background','facebook-background'})
SERVICE_MAP = Path(__file__).resolve().parents[2] / 'research/2026-09-22_plan_support/data/servicemap.csv'


def resolve(host):
    host=host.lower().rstrip('.')
    if not re.fullmatch(r'[a-z0-9.-]+',host):
        return dict(version=VERSION,host=host,status='invalid_host',resolved_tag=None)
    with SERVICE_MAP.open() as stream:
        matches=[dict(tag=row['Tag'],category=row['Service Category'],pattern=pattern.strip())
            for row in csv.DictReader(stream) for pattern in row['Domains'].split(',')
            if fnmatch.fnmatchcase(host,pattern.strip().lower())]
    tags=sorted({x['tag'] for x in matches})
    services=sorted(set(tags)-BACKGROUND)
    backgrounds=sorted(set(tags)&BACKGROUND)
    remaining=services or backgrounds
    resolved=remaining[0] if len(remaining)==1 else None
    return dict(version=VERSION,host=host,raw_candidates=tags,matches=matches,
        service_candidates=services,background_candidates=backgrounds,
        resolved_tag=resolved,status='unique_explicit_service' if len(services)==1
        else 'ambiguous_explicit_services' if len(services)>1
        else 'background_only' if len(backgrounds)==1
        else 'ambiguous_backgrounds' if len(backgrounds)>1 else 'unmapped')
